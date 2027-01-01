use crate::lp::LpProblem;
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::search::symmetry_ir::VerifiedPerm;
use crate::search::symmetry_model::{SymmetryModel, VerifiedInvolution};
use crate::search::symmetry_remap::LexPairConstraint;
use std::collections::{BTreeSet, VecDeque};

const MAX_CHAIN_STEPS: usize = 16;
const MAX_STAB_GENS: usize = 24;
const MAX_SCHREIER_CHECKS: usize = 1_024;
const MAX_LEX_CONSTRAINTS: usize = 48;
const MAX_CONFLICT_ROW_LEN: usize = 256;
const MAX_MIXED_CONFLICT_ROW_LEN: usize = 64;
const MAX_ORBIT_IMPL_CLAUSES: usize = 256;

pub(super) struct OrbitFixOutput {
    pub(super) fixed_count: usize,
    pub(super) lex_pairs: Vec<LexPairConstraint>,
}

struct ComponentPlan {
    comp_cols: Vec<u32>,
    zero_fixings: Vec<u32>,
    orbit_impls: Vec<(usize, usize)>,
    lex_pairs: Vec<LexPairConstraint>,
}

pub(super) fn apply_packing_stabilizer_orbit_fixing(
    model: &SymmetryModel,
    sources: (&[VerifiedPerm], &[VerifiedInvolution]),
    used_cols: &mut [bool],
    lp: &mut LpProblem,
    paranoia: (&PresolveMap, Option<&DebugSolution>),
    init_conflicts: &mut Vec<(usize, bool, usize, bool)>,
) -> Result<OrbitFixOutput, ()> {
    let (ir_perms, invs) = sources;
    let (map, debug_sol) = paranoia;
    let mut all_perms: Vec<Vec<(u32, u32)>> =
        ir_perms.iter().map(|p| p.col_moves().to_vec()).collect();
    all_perms.extend(
        invs.iter()
            .map(|inv| VerifiedPerm::from_involution(inv).col_moves().to_vec()),
    );
    let active_perms: Vec<Vec<(u32, u32)>> = all_perms
        .into_iter()
        .filter(|moves| {
            !moves.is_empty()
                && moves
                    .iter()
                    .all(|&(u, v)| !used_cols[u as usize] && !used_cols[v as usize])
                && moves.iter().any(|&(u, v)| {
                    model.is_free_binary(u as usize) && model.is_free_binary(v as usize)
                })
        })
        .collect();

    if active_perms.is_empty() {
        return Ok(OrbitFixOutput {
            fixed_count: 0,
            lex_pairs: Vec::new(),
        });
    }

    let components = split_disjoint_components(model.num_cols, &active_perms);
    let all_moved: BTreeSet<u32> = active_perms
        .iter()
        .flat_map(|g| g.iter().map(|&(u, _)| u))
        .collect();
    let mut ops = 0u64;
    let conflicts = PackingConflictTable::build(model, &all_moved, &mut ops);

    let mut total_fixed = 0usize;
    let mut all_lex_pairs: Vec<LexPairConstraint> = Vec::new();
    let mut impls_emitted = 0usize;

    for comp_indices in components {
        let comp_perms: Vec<Vec<(u32, u32)>> = comp_indices
            .into_iter()
            .map(|idx| active_perms[idx].clone())
            .collect();
        let Some(plan) = build_packing_component_plan(model, &comp_perms, &conflicts, &mut ops)
        else {
            continue;
        };

        if let Some(dbg) = debug_sol
            && component_cuts_debug_sol(&plan, map, dbg)
        {
            continue;
        }

        for &c in &plan.comp_cols {
            used_cols[c as usize] = true;
        }
        for &w in &plan.zero_fixings {
            let ci = w as usize;
            if lp.col_lb[ci] > 0.5 {
                crate::work::add(ops.max(1));
                return Err(());
            }
            if lp.col_ub[ci] > 0.5 {
                lp.col_ub[ci] = 0.0;
                total_fixed += 1;
            }
        }
        for (piv, w) in plan.orbit_impls {
            if impls_emitted >= MAX_ORBIT_IMPL_CLAUSES {
                break;
            }
            if lp.col_ub[w] > 0.5 && lp.col_lb[piv] < 0.5 {
                init_conflicts.push((piv, false, w, true));
                impls_emitted += 1;
            }
        }
        for lp_c in plan.lex_pairs {
            if all_lex_pairs.len() >= MAX_LEX_CONSTRAINTS {
                break;
            }
            all_lex_pairs.push(lp_c);
        }
    }

    crate::work::add(ops.max(1));
    Ok(OrbitFixOutput {
        fixed_count: total_fixed,
        lex_pairs: all_lex_pairs,
    })
}

fn split_disjoint_components(num_cols: usize, perms: &[Vec<(u32, u32)>]) -> Vec<Vec<usize>> {
    let m = perms.len();
    let mut parent: Vec<usize> = (0..m).collect();
    let find = |p: &mut [usize], mut x: usize| {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    };
    let mut col_owner = vec![usize::MAX; num_cols];
    for (idx, g) in perms.iter().enumerate() {
        for &(u, _) in g {
            let prev = col_owner[u as usize];
            if prev == usize::MAX {
                col_owner[u as usize] = idx;
            } else {
                let (ra, rb) = (find(&mut parent, prev), find(&mut parent, idx));
                if ra != rb {
                    parent[ra.max(rb)] = ra.min(rb);
                }
            }
        }
    }
    let (mut groups, mut root_slot): (Vec<(u32, Vec<usize>)>, Vec<usize>) =
        (Vec::new(), vec![usize::MAX; m]);
    for (idx, perm) in perms.iter().enumerate() {
        let (r, min_c) = (find(&mut parent, idx), perm[0].0);
        if root_slot[r] == usize::MAX {
            root_slot[r] = groups.len();
            groups.push((min_c, vec![idx]));
        } else {
            let slot = root_slot[r];
            groups[slot].0 = groups[slot].0.min(min_c);
            groups[slot].1.push(idx);
        }
    }
    groups.sort_unstable_by_key(|&(min_c, _)| min_c);
    groups.into_iter().map(|(_, v)| v).collect()
}

fn build_packing_component_plan(
    model: &SymmetryModel,
    comp_perms: &[Vec<(u32, u32)>],
    conflicts: &PackingConflictTable,
    ops: &mut u64,
) -> Option<ComponentPlan> {
    let comp_cols: Vec<u32> = comp_perms
        .iter()
        .flat_map(|g| g.iter().map(|&(u, _)| u))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut cur_gens: Vec<Vec<(u32, u32)>> = comp_perms.to_vec();
    let (mut fixed_zero, mut is_pivot, mut in_prefix) = (
        vec![false; model.num_cols],
        vec![false; model.num_cols],
        vec![false; model.num_cols],
    );
    let (mut lex_prefix, mut zero_fixings, mut orbit_impls) = (Vec::new(), Vec::new(), Vec::new());
    let (mut chain_gens, mut seen_chain_gen) = (Vec::new(), BTreeSet::new());
    let mut push_chain_gens = |gs: &[Vec<(u32, u32)>]| {
        for g in gs {
            if chain_gens.len() < MAX_LEX_CONSTRAINTS && seen_chain_gen.insert(g.clone()) {
                chain_gens.push(g.clone());
            }
        }
    };
    push_chain_gens(&cur_gens);

    for _step in 0..MAX_CHAIN_STEPS {
        if cur_gens.is_empty() {
            break;
        }
        let Some(choice) =
            pick_best_conflict_pivot(model, &cur_gens, conflicts, &fixed_zero, &is_pivot, ops)
        else {
            break;
        };
        let (pivot, orbit, cosets) = (choice.pivot, choice.orbit, choice.cosets);
        is_pivot[pivot as usize] = true;
        if !in_prefix[pivot as usize] {
            in_prefix[pivot as usize] = true;
            lex_prefix.push(pivot);
        }
        let stabilizer_gens = compute_schreier_stabilizer(pivot, &orbit, &cosets, &cur_gens, ops);
        let pivot_conflicts = conflicts.sorted_conflicts_of(pivot, ops);
        let newly_zero = close_pivot_conflicts_under_stabilizer(
            pivot,
            &orbit,
            &pivot_conflicts,
            &fixed_zero,
            &stabilizer_gens,
        );
        for &w in &newly_zero {
            fixed_zero[w as usize] = true;
            zero_fixings.push(w);
            if !in_prefix[w as usize] {
                in_prefix[w as usize] = true;
                lex_prefix.push(w);
            }
        }
        for &w in &orbit {
            if w != pivot && !fixed_zero[w as usize] && orbit_impls.len() < MAX_ORBIT_IMPL_CLAUSES {
                orbit_impls.push((pivot as usize, w as usize));
            }
        }
        push_chain_gens(&stabilizer_gens);
        cur_gens = stabilizer_gens;
    }

    if zero_fixings.is_empty() {
        return None;
    }
    for &c in &comp_cols {
        if model.is_free_binary(c as usize) && !in_prefix[c as usize] {
            in_prefix[c as usize] = true;
            lex_prefix.push(c);
        }
    }

    let (mut lex_pairs, mut seen_pairs) = (Vec::new(), BTreeSet::new());
    for g in &chain_gens {
        for cand_g in [g.clone(), VerifiedPerm::invert_cols(g)] {
            if lex_pairs.len() >= MAX_LEX_CONSTRAINTS {
                break;
            }
            let (mut leader, mut follower) = (Vec::new(), Vec::new());
            for &c in &lex_prefix {
                let img = perm_img(&cand_g, c);
                if img != c && model.is_free_binary(img as usize) {
                    leader.push(c);
                    follower.push(img);
                }
            }
            if !leader.is_empty() && seen_pairs.insert((leader.clone(), follower.clone())) {
                lex_pairs.push(LexPairConstraint { leader, follower });
            }
        }
    }

    Some(ComponentPlan {
        comp_cols,
        zero_fixings,
        orbit_impls,
        lex_pairs,
    })
}

fn close_pivot_conflicts_under_stabilizer(
    pivot: u32,
    orbit: &[u32],
    pivot_conflicts: &[u32],
    fixed_zero: &[bool],
    stabilizer_gens: &[Vec<(u32, u32)>],
) -> Vec<u32> {
    let orbit_set: BTreeSet<u32> = orbit.iter().copied().collect();
    let mut z_set = BTreeSet::new();
    let mut q = VecDeque::new();
    for &w in orbit {
        if w != pivot
            && !fixed_zero[w as usize]
            && pivot_conflicts.binary_search(&w).is_ok()
            && z_set.insert(w)
        {
            q.push_back(w);
        }
    }
    while let Some(u) = q.pop_front() {
        for h in stabilizer_gens {
            let v = perm_img(h, u);
            if v != pivot && !fixed_zero[v as usize] && orbit_set.contains(&v) && z_set.insert(v) {
                q.push_back(v);
            }
        }
    }
    z_set.into_iter().collect()
}

fn component_cuts_debug_sol(plan: &ComponentPlan, map: &PresolveMap, dbg: &DebugSolution) -> bool {
    let val = |c: usize| -> f64 {
        let orig = map.reduced_to_orig[c];
        dbg.values.get(orig).copied().unwrap_or(0.0)
    };
    if plan.zero_fixings.iter().any(|&w| val(w as usize) > 0.5) {
        return true;
    }
    if plan
        .orbit_impls
        .iter()
        .any(|&(piv, w)| val(piv) < 0.5 && val(w) > 0.5)
    {
        return true;
    }
    plan.lex_pairs
        .iter()
        .any(|p| lex_pair_cuts_debug_sol(p, map, dbg))
}

fn lex_pair_cuts_debug_sol(p: &LexPairConstraint, map: &PresolveMap, dbg: &DebugSolution) -> bool {
    let val = |c: u32| -> bool {
        let orig = map.reduced_to_orig[c as usize];
        dbg.values.get(orig).copied().unwrap_or(0.0) > 0.5
    };
    for (&cl, &cr) in p.leader.iter().zip(p.follower.iter()) {
        let (vl, vr) = (val(cl), val(cr));
        if vl != vr {
            return !vl && vr;
        }
    }
    false
}

#[inline]
fn perm_img(g: &[(u32, u32)], x: u32) -> u32 {
    g.binary_search_by_key(&x, |&(k, _)| k)
        .map_or(x, |idx| g[idx].1)
}

struct PackingConflictTable {
    cliques: Vec<Vec<u32>>,
    col_cliques: Vec<Vec<u32>>,
    col_pairs: Vec<Vec<u32>>,
}

impl PackingConflictTable {
    fn build(model: &SymmetryModel, moved_cols: &BTreeSet<u32>, ops: &mut u64) -> Self {
        let mut tbl = Self {
            cliques: Vec::new(),
            col_cliques: vec![Vec::new(); model.num_cols],
            col_pairs: vec![Vec::new(); model.num_cols],
        };
        let mut pos_bins: Vec<(f64, u32)> = Vec::new();
        for r in 0..model.num_rows {
            let (s, e) = (model.row_starts[r], model.row_starts[r + 1]);
            if e - s < 2 || e - s > MAX_CONFLICT_ROW_LEN {
                continue;
            }
            *ops += (e - s) as u64;
            if model.row_rhs[r].is_finite() {
                tbl.extract_row(model, r, true, moved_cols, &mut pos_bins);
            }
            if model.row_lhs[r].is_finite() && (model.row_lhs[r] - model.row_rhs[r]).abs() > 1e-9 {
                tbl.extract_row(model, r, false, moved_cols, &mut pos_bins);
            }
        }
        tbl
    }

    fn extract_row(
        &mut self,
        model: &SymmetryModel,
        row: usize,
        use_rhs: bool,
        moved_cols: &BTreeSet<u32>,
        pos_bins: &mut Vec<(f64, u32)>,
    ) {
        let (start, end) = (model.row_starts[row], model.row_starts[row + 1]);
        let (sign, rhs) = if use_rhs {
            (1.0, model.row_rhs[row])
        } else {
            (-1.0, -model.row_lhs[row])
        };
        if !rhs.is_finite() {
            return;
        }
        let (mut min_act, mut min_pos, mut max_pos) = (0.0_f64, f64::INFINITY, 0.0_f64);
        pos_bins.clear();
        for pos in start..end {
            let col = model.row_cols[pos];
            let coeff = sign * model.row_vals[pos];
            let bnd = f64::from_bits(if coeff >= 0.0 {
                model.col_lb_bits[col as usize]
            } else {
                model.col_ub_bits[col as usize]
            });
            let t_min = coeff * bnd;
            if !t_min.is_finite() {
                return;
            }
            min_act += t_min;
            if coeff > 1e-12 && model.is_free_binary(col as usize) && moved_cols.contains(&col) {
                pos_bins.push((coeff, col));
                min_pos = min_pos.min(coeff);
                max_pos = max_pos.max(coeff);
            }
        }
        if pos_bins.len() < 2 {
            return;
        }
        let tol = 1e-6 * (1.0 + rhs.abs() + min_act.abs() + max_pos.abs());
        if min_act + 2.0 * min_pos > rhs + tol {
            let cid = self.cliques.len() as u32;
            let members: Vec<u32> = pos_bins.iter().map(|&(_, c)| c).collect();
            for &c in &members {
                self.col_cliques[c as usize].push(cid);
            }
            self.cliques.push(members);
        } else if pos_bins.len() <= MAX_MIXED_CONFLICT_ROW_LEN
            && min_act + 2.0 * max_pos > rhs + tol
        {
            pos_bins.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for i in 0..pos_bins.len() {
                let (au, u) = pos_bins[i];
                if min_act + 2.0 * au <= rhs + tol {
                    break;
                }
                for &(av, v) in &pos_bins[(i + 1)..] {
                    if min_act + au + av <= rhs + tol {
                        break;
                    }
                    self.col_pairs[u as usize].push(v);
                    self.col_pairs[v as usize].push(u);
                }
            }
        }
    }

    fn sorted_conflicts_of(&self, col: u32, ops: &mut u64) -> Vec<u32> {
        let ci = col as usize;
        let mut out = self.col_pairs[ci].clone();
        for &cid in &self.col_cliques[ci] {
            let clq = &self.cliques[cid as usize];
            *ops += clq.len() as u64;
            out.extend(clq.iter().copied().filter(|&v| v != col));
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

struct PivotChoice {
    pivot: u32,
    orbit: Vec<u32>,
    cosets: Vec<(u32, Vec<(u32, u32)>)>,
}

fn pick_best_conflict_pivot(
    model: &SymmetryModel,
    gens: &[Vec<(u32, u32)>],
    conflicts: &PackingConflictTable,
    fixed_zero: &[bool],
    is_pivot: &[bool],
    ops: &mut u64,
) -> Option<PivotChoice> {
    let mut visited = vec![false; model.num_cols];
    let mut best_conflict: Option<(usize, usize, u32)> = None;
    let mut moved: Vec<u32> = gens
        .iter()
        .flat_map(|g| g.iter().map(|&(u, _)| u))
        .filter(|&u| {
            model.is_free_binary(u as usize) && !fixed_zero[u as usize] && !is_pivot[u as usize]
        })
        .collect();
    moved.sort_unstable();
    moved.dedup();

    for &start in &moved {
        if visited[start as usize] {
            continue;
        }
        let (mut orb, mut q) = (vec![start], VecDeque::from([start]));
        visited[start as usize] = true;
        while let Some(u) = q.pop_front() {
            for g in gens {
                *ops += 1;
                let w = perm_img(g, u);
                if !visited[w as usize]
                    && model.is_free_binary(w as usize)
                    && !fixed_zero[w as usize]
                {
                    visited[w as usize] = true;
                    orb.push(w);
                    q.push_back(w);
                }
            }
        }
        if orb.len() < 2 {
            continue;
        }
        orb.sort_unstable();
        let rep = orb[0];
        let rep_conf = conflicts.sorted_conflicts_of(rep, ops);
        let conf_gain = orb
            .iter()
            .filter(|&&w| w != rep && rep_conf.binary_search(&w).is_ok())
            .count();
        if conf_gain > 0 && best_conflict.is_none_or(|b| (conf_gain, orb.len()) > (b.0, b.1)) {
            best_conflict = Some((conf_gain, orb.len(), rep));
        }
    }

    let pivot = best_conflict?.2;
    let mut coset_map: Vec<Option<Vec<(u32, u32)>>> = vec![None; model.num_cols];
    let (mut orbit, mut q) = (vec![pivot], VecDeque::from([pivot]));
    coset_map[pivot as usize] = Some(Vec::new());
    while let Some(u) = q.pop_front() {
        let u_perm = coset_map[u as usize].clone().unwrap_or_default();
        for g in gens {
            *ops += 1;
            let w = perm_img(g, u);
            if coset_map[w as usize].is_none() {
                let w_perm = VerifiedPerm::compose_cols(g, &u_perm);
                *ops += w_perm.len() as u64;
                coset_map[w as usize] = Some(w_perm);
                orbit.push(w);
                q.push_back(w);
            }
        }
    }
    let cosets = orbit
        .iter()
        .filter_map(|&w| coset_map[w as usize].take().map(|p| (w, p)))
        .collect();
    Some(PivotChoice {
        pivot,
        orbit,
        cosets,
    })
}

fn compute_schreier_stabilizer(
    pivot: u32,
    orbit: &[u32],
    cosets: &[(u32, Vec<(u32, u32)>)],
    gens: &[Vec<(u32, u32)>],
    ops: &mut u64,
) -> Vec<Vec<(u32, u32)>> {
    let (mut out, mut seen) = (Vec::new(), BTreeSet::new());
    for g in gens {
        if perm_img(g, pivot) == pivot && !g.is_empty() && seen.insert(g.clone()) {
            out.push(g.clone());
            if out.len() >= MAX_STAB_GENS {
                return out;
            }
        }
    }
    let mut coset_sorted: Vec<(u32, &[(u32, u32)])> =
        cosets.iter().map(|(w, p)| (*w, p.as_slice())).collect();
    coset_sorted.sort_unstable_by_key(|&(w, _)| w);
    let get_coset = |w: u32| {
        coset_sorted
            .binary_search_by_key(&w, |&(k, _)| k)
            .ok()
            .map(|idx| coset_sorted[idx].1)
    };
    let mut checks = 0usize;
    for &w in orbit {
        let Some(u_w) = get_coset(w) else {
            continue;
        };
        for g in gens {
            checks += 1;
            if checks > MAX_SCHREIER_CHECKS || out.len() >= MAX_STAB_GENS {
                return out;
            }
            let Some(u_gw) = get_coset(perm_img(g, w)) else {
                continue;
            };
            let g_uw = VerifiedPerm::compose_cols(g, u_w);
            let h = VerifiedPerm::compose_cols(&VerifiedPerm::invert_cols(u_gw), &g_uw);
            *ops += (g_uw.len() + h.len()).max(1) as u64;
            if !h.is_empty() && perm_img(&h, pivot) == pivot && seen.insert(h.clone()) {
                out.push(h);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::search::symmetry_detect::detect_structural_symmetries;
    use crate::search::symmetry_ir::detect_ir_generators;
    use crate::search::symmetry_model::{build_symmetry_model, run_wl_refinement};
    use crate::solve::{SolveConfig, solve_mip};
    use crate::stats::SolveStatus;
    use crate::toggles::{Component, SolverToggles};

    fn identity_map(n: usize) -> PresolveMap {
        PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: vec![None; n],
            postsolve_ops: Vec::new(),
        }
    }

    fn make_hamming_packing(dim: usize) -> MipProblem {
        let n = 1usize << dim;
        let vars: Vec<Variable> = (0..n)
            .map(|v| Variable {
                name: format!("x{v}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -1.0,
            })
            .collect();
        let mut rows = Vec::with_capacity(n);
        for u in 0..n {
            let mut cols = Vec::with_capacity(dim + 1);
            cols.push(u as u32);
            for b in 0..dim {
                cols.push((u ^ (1 << b)) as u32);
            }
            cols.sort_unstable();
            rows.push(ConstraintRow {
                name: format!("ball_{u}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: cols.into_iter().map(ColIdx).collect(),
                vals: vec![1.0; dim + 1],
            });
        }
        MipProblem::new(
            format!("hamming_pack_{dim}"),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    fn make_non_packing_symmetric_mip(dim: usize) -> MipProblem {
        let n = 1usize << dim;
        let vars: Vec<Variable> = (0..n)
            .map(|v| Variable {
                name: format!("x{v}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -1.0,
            })
            .collect();
        let mut rows = Vec::with_capacity(n);
        for u in 0..n {
            let mut cols = Vec::with_capacity(dim + 1);
            cols.push(u as u32);
            for b in 0..dim {
                cols.push((u ^ (1 << b)) as u32);
            }
            cols.sort_unstable();
            rows.push(ConstraintRow {
                name: format!("cap_{u}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 3.0,
                cols: cols.into_iter().map(ColIdx).collect(),
                vals: vec![1.0; dim + 1],
            });
        }
        MipProblem::new(
            format!("non_packing_sym_{dim}"),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    fn make_directed_cyclic_packing(n: usize) -> MipProblem {
        let vars: Vec<Variable> = (0..n)
            .map(|i| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -1.0,
            })
            .collect();
        let rows: Vec<ConstraintRow> = (0..n)
            .map(|i| {
                let mut pairs = [
                    (ColIdx(i as u32), 3.0),
                    (ColIdx(((i + 1) % n) as u32), 2.0),
                    (ColIdx(((i + 2) % n) as u32), 1.0),
                ];
                pairs.sort_unstable_by_key(|p| p.0);
                ConstraintRow {
                    name: format!("cyc_{i}"),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 4.0,
                    cols: pairs.iter().map(|p| p.0).collect(),
                    vals: pairs.iter().map(|p| p.1).collect(),
                }
            })
            .collect();
        MipProblem::new(
            format!("dir_cyc_pack_{n}"),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    fn assert_sym_and_paranoia_match_opt(
        prob: &MipProblem,
        canon_vals: Vec<f64>,
        noncanon_vals: Vec<f64>,
        expected_opt: f64,
    ) {
        let cfg_sym = SolveConfig {
            time_limit_s: 10.0,
            seed: 42,
            ..SolveConfig::default()
        };
        let mut no_sym_toggles = SolverToggles::default();
        no_sym_toggles.disable(Component::Symmetry);
        let cfg_nosym = SolveConfig {
            time_limit_s: 10.0,
            seed: 42,
            toggles: no_sym_toggles,
            ..SolveConfig::default()
        };
        let res_sym = solve_mip(prob, &cfg_sym);
        let res_nosym = solve_mip(prob, &cfg_nosym);
        assert_eq!(res_sym.stats.status, SolveStatus::Optimal);
        assert_eq!(res_nosym.stats.status, SolveStatus::Optimal);
        let opt_sym = res_sym.stats.primal_bound.unwrap_or(f64::NAN);
        let opt_nosym = res_nosym.stats.primal_bound.unwrap_or(f64::NAN);
        assert!((opt_sym - opt_nosym).abs() <= 1e-9);
        assert!((opt_sym - expected_opt).abs() <= 1e-9);

        for dbg_vals in [canon_vals, noncanon_vals] {
            let res_dbg = solve_mip(
                prob,
                &SolveConfig {
                    debug_solution: Some(DebugSolution::new(dbg_vals, 1e-6)),
                    ..cfg_sym.clone()
                },
            );
            assert_eq!(res_dbg.stats.status, SolveStatus::Optimal);
            assert!((res_dbg.stats.primal_bound.unwrap_or(0.0) - expected_opt).abs() <= 1e-9);
        }
    }

    #[test]
    fn orbit_clique_fixing_preserves_exact_optimum_and_passes_paranoia() {
        let prob = make_hamming_packing(4);
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let model = build_symmetry_model(&prob, &lp.col_lb, &lp.col_ub);
        assert!(model.is_some());
        let Some(model) = model else { return };
        let mut ops = 0u64;
        let wl = run_wl_refinement(&model, &mut ops, 500_000);
        assert!(wl.is_some());
        let Some((cc, rc)) = wl else { return };
        let ir_perms = detect_ir_generators(&model, &cc, &rc, &mut ops);
        assert_ne!(ir_perms.len(), 0);

        let map = identity_map(prob.num_vars());
        let mut used = vec![false; model.num_cols];
        let mut init_conflicts = Vec::new();
        let out = apply_packing_stabilizer_orbit_fixing(
            &model,
            (&ir_perms, &[]),
            &mut used,
            &mut lp,
            (&map, None),
            &mut init_conflicts,
        );
        assert!(out.is_ok());
        let Ok(out) = out else { return };
        assert!(out.fixed_count >= 10);
        assert_ne!(out.lex_pairs.len(), 0);

        assert_sym_and_paranoia_match_opt(
            &prob,
            vec![
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            vec![
                0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
            ],
            -2.0,
        );
    }

    #[test]
    fn directed_cyclic_packing_uses_ir_orbit_fixing_and_passes_paranoia() {
        let cyc = make_directed_cyclic_packing(7);
        let mut cyc_lp = LpProblem::from_mip(&cyc, None, None);
        let Some(cyc_model) = build_symmetry_model(&cyc, &cyc_lp.col_lb, &cyc_lp.col_ub) else {
            return;
        };
        let cyc_sym = detect_structural_symmetries(&cyc_model, &[false; 7]);
        assert_eq!(cyc_sym.block_families.len(), 0);
        assert_eq!(cyc_sym.involutions.len(), 0);
        assert_ne!(cyc_sym.ir_perms.len(), 0);
        let cyc_map = identity_map(7);
        let mut cyc_used = vec![false; 7];
        let mut cyc_cl = Vec::new();
        let cyc_out = apply_packing_stabilizer_orbit_fixing(
            &cyc_model,
            (&cyc_sym.ir_perms, &[]),
            &mut cyc_used,
            &mut cyc_lp,
            (&cyc_map, None),
            &mut cyc_cl,
        );
        assert_eq!(cyc_out.map(|o| o.fixed_count), Ok(2));

        assert_sym_and_paranoia_match_opt(
            &cyc,
            vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            -3.0,
        );
    }

    #[test]
    fn non_packing_symmetry_does_not_inject_static_lex() {
        let prob = make_non_packing_symmetric_mip(4);
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let model = build_symmetry_model(&prob, &lp.col_lb, &lp.col_ub);
        assert!(model.is_some());
        let Some(model) = model else { return };
        let mut ops = 0u64;
        let wl = run_wl_refinement(&model, &mut ops, 500_000);
        assert!(wl.is_some());
        let Some((cc, rc)) = wl else { return };
        let ir_perms = detect_ir_generators(&model, &cc, &rc, &mut ops);
        assert_ne!(ir_perms.len(), 0);

        let map = identity_map(prob.num_vars());
        let mut used = vec![false; model.num_cols];
        let mut init_conflicts = Vec::new();
        let out = apply_packing_stabilizer_orbit_fixing(
            &model,
            (&ir_perms, &[]),
            &mut used,
            &mut lp,
            (&map, None),
            &mut init_conflicts,
        );
        assert!(out.is_ok());
        let Ok(out) = out else { return };
        assert_eq!(out.fixed_count, 0);
        assert_eq!(out.lex_pairs.len(), 0);
        assert_eq!(init_conflicts.len(), 0);
        assert!(used.iter().all(|&u| !u));
    }

    #[test]
    fn orbit_clique_fixing_is_bit_exact_repeatable_on_512_vertex_hamming_graph() {
        let prob = make_hamming_packing(9);
        let run_once = || {
            let mut lp = LpProblem::from_mip(&prob, None, None);
            let model = build_symmetry_model(&prob, &lp.col_lb, &lp.col_ub)?;
            let structural = detect_structural_symmetries(&model, &vec![false; model.num_cols]);
            if structural.ir_perms.is_empty() {
                return None;
            }
            let map = identity_map(prob.num_vars());
            let mut used = vec![false; model.num_cols];
            let mut init_conflicts = Vec::new();
            let out = apply_packing_stabilizer_orbit_fixing(
                &model,
                (&structural.ir_perms, &structural.involutions),
                &mut used,
                &mut lp,
                (&map, None),
                &mut init_conflicts,
            )
            .ok()?;
            Some((out.fixed_count, out.lex_pairs, lp.col_ub, init_conflicts))
        };
        let (r1, r2) = (run_once(), run_once());
        assert!(r1.is_some() && r2.is_some());
        let (Some(r1), Some(r2)) = (r1, r2) else {
            return;
        };
        assert!(r1.0 >= 45, "expected >= 45 fixings on F_2^9, got {}", r1.0);
        assert_eq!(r1.0, r2.0);
        assert_eq!(r1.1, r2.1);
        assert_eq!(r1.2, r2.2);
        assert_eq!(r1.3, r2.3);
    }
}

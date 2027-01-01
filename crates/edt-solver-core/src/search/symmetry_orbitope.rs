//! Orbitope packing-row ordering, Kaibel-Pfetsch root fixing, binary-SCC / pivot-probing cascade,
//! and root symmetry represolve with lex-constraint remapping.

use crate::index::NodeId;
use crate::lp::LpProblem;
use crate::paranoia::DebugSolution;
use crate::presolve::{PostsolveOp, PresolveMap, PresolveStatus, presolve_mip_with_options};
use crate::problem::{MipProblem, VarType};
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::BOUND_TOL;
use crate::search::fbbt::FbbtWork;
use crate::search::root::{RootEnv, RootState};
use crate::search::root_lp::finish_root_infeasible;
use crate::search::root_rc::apply_root_restart_model;
use crate::search::symmetry::{
    LexConstraint, SymEntry, SymmetryData, SymmetryModel, canon_f64_bits,
    detect_and_apply_root_symmetry, propagate_orbitope_packing,
};
use crate::search::symmetry_detect::BlockFamily;
use crate::search::types::SearchOutput;
use std::collections::{BTreeMap, BTreeSet};

const MAX_CASCADE_ROUNDS: usize = 12;
const MAX_SCC_ROWS: usize = 100_000;
const MAX_IMPL_EDGES: usize = 250_000;
const REL_FEAS_EPS: f64 = 1e-6;

pub(super) fn order_block_binary_rows(
    model: &SymmetryModel,
    full_blocks: &[Vec<u32>],
    bin_pos: &[usize],
) -> (Vec<usize>, usize) {
    let (mut packing, mut non_packing) = (Vec::new(), Vec::new());
    for &t in bin_pos {
        let cols_t: Vec<u32> = full_blocks.iter().map(|b| b[t]).collect();
        let is_eq = model
            .cols
            .slice(cols_t[0] as usize)
            .0
            .iter()
            .find_map(|&r| {
                let ri = r as usize;
                let (lhs, rhs) = (
                    f64::from_bits(model.row_bounds[ri].0),
                    f64::from_bits(model.row_bounds[ri].1),
                );
                (cols_t.len() >= 2 && row_is_packing_on_cols(model, ri, &cols_t))
                    .then_some((lhs - rhs).abs() <= 1e-9)
            });
        if let Some(eq) = is_eq {
            packing.push((t, eq, model.cols.deg(cols_t[0] as usize)));
        } else {
            non_packing.push(t);
        }
    }
    let num_packing = packing.len();
    let mut chosen = if num_packing >= 2 && full_blocks.len() >= 2 {
        let prefix = pick_clique_packing_prefix(model, full_blocks, &packing, full_blocks.len());
        packing.sort_unstable_by(|a, b| (b.1, b.2, a.0).cmp(&(a.1, a.2, b.0)));
        prefix
    } else {
        Vec::new()
    };
    let in_chosen: BTreeSet<usize> = chosen.iter().copied().collect();
    chosen.extend(
        packing
            .into_iter()
            .map(|(t, _, _)| t)
            .filter(|t| !in_chosen.contains(t)),
    );
    chosen.extend(non_packing);
    (chosen, num_packing)
}

fn pick_clique_packing_prefix(
    model: &SymmetryModel,
    full_blocks: &[Vec<u32>],
    packing: &[(usize, bool, usize)],
    m: usize,
) -> Vec<usize> {
    let mut row_hits: BTreeMap<usize, Vec<(usize, u32)>> = BTreeMap::new();
    for &(t, _, _) in packing {
        let c0 = full_blocks[0][t];
        for &ru in model.cols.slice(c0 as usize).0 {
            let r = ru as usize;
            if model.rows.deg(r) <= 64 {
                let e = row_hits.entry(r).or_default();
                if e.len() < m {
                    e.push((t, c0));
                }
            }
        }
    }
    row_hits
        .into_iter()
        .filter(|&(r, ref h)| {
            let cols: Vec<u32> = h.iter().map(|&(_, c)| c).collect();
            h.len() >= 2 && row_is_packing_on_cols(model, r, &cols)
        })
        .max_by(|a, b| a.1.len().cmp(&b.1.len()).then(b.0.cmp(&a.0)))
        .map_or_default(|(_, h)| h.into_iter().map(|(t, _)| t).collect())
}

fn row_is_packing_on_cols(model: &SymmetryModel, r: usize, cols: &[u32]) -> bool {
    let (rc, rv) = model.rows.slice(r);
    let Ok(off) = rc.binary_search(&cols[0]) else {
        return false;
    };
    let a0 = f64::from_bits(rv[off]);
    let a0_bits = canon_f64_bits(a0);
    if a0.abs() <= 1e-12
        || !cols[1..]
            .iter()
            .all(|&c| model.rows.has_entry(r, c, a0_bits))
    {
        return false;
    }
    let (lhs, rhs) = (
        f64::from_bits(model.row_bounds[r].0),
        f64::from_bits(model.row_bounds[r].1),
    );
    let want_min = if a0 > 0.0 && rhs.is_finite() {
        true
    } else if a0 < 0.0 && lhs.is_finite() {
        false
    } else {
        return false;
    };
    let mut other = 0.0_f64;
    for (&cj, &vb) in rc.iter().zip(rv) {
        if cols.contains(&cj) {
            continue;
        }
        let (aj, cm) = (f64::from_bits(vb), model.col_meta[cj as usize]);
        let term = aj * f64::from_bits(if (aj > 0.0) == want_min { cm.lb } else { cm.ub });
        if !term.is_finite() {
            return false;
        }
        other += term;
    }
    if want_min {
        2.0 * a0 + other > rhs + 1e-6
    } else {
        2.0 * a0 + other < lhs - 1e-6
    }
}

pub(super) fn apply_root_orbitope_fixings(
    families: &[BlockFamily],
    lp: &mut LpProblem,
    map: &PresolveMap,
    debug_sol: Option<&DebugSolution>,
) -> Result<(bool, BTreeSet<usize>), ()> {
    let (mut used, mut fixed_any, mut lex_idx) = (vec![false; lp.num_cols], false, BTreeSet::new());
    let mut order: Vec<usize> = (0..families.len()).collect();
    let key = |f: &BlockFamily| {
        (
            f.num_packing_rows.min(f.blocks.len().saturating_sub(1)),
            f.blocks.len(),
            f.all_block_cols.len(),
        )
    };
    order.sort_unstable_by(|&a, &b| key(&families[b]).cmp(&key(&families[a])).then(a.cmp(&b)));
    for fi in order {
        let fam = &families[fi];
        let p = fam.num_packing_rows.min(fam.blocks.len().saturating_sub(1));
        if p == 0 || fam.all_block_cols.iter().any(|&c| used[c as usize]) {
            continue;
        }
        for &c in &fam.all_block_cols {
            used[c as usize] = true;
        }
        lex_idx.insert(fi);
        let orb = LexConstraint::from_block_family(fam);
        if debug_sol.is_some_and(|d| orb.cuts_debug_sol(map, d)) {
            continue;
        }
        if let LexConstraint::Orbitope {
            ref blocks,
            num_packing_rows: np,
        } = orb
            && !propagate_orbitope_packing(
                blocks,
                np,
                &mut lp.col_lb,
                &mut lp.col_ub,
                None,
                &mut fixed_any,
            )
        {
            return Err(());
        }
    }
    Ok((fixed_any, lex_idx))
}

pub(super) fn try_root_symmetry_represolve(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lp: &mut LpProblem,
    orig_sym: SymmetryData,
) -> Result<SymmetryData, Box<SearchOutput>> {
    if env.budget.remaining_secs() <= 0.25 || env.budget.is_work_exceeded() {
        return Ok(orig_sym);
    }
    let rp_mark = ProfileMark::start();
    let mut tightened = st.reduced.clone();
    for (v, (&lb, &ub)) in tightened
        .vars
        .iter_mut()
        .zip(lp.col_lb.iter().zip(&lp.col_ub))
    {
        (v.lb, v.ub) = (lb, ub);
    }
    let sub_dbg = st.debug_sol.as_ref().map(|d| {
        d.check_lp_feasible(&st.map.reduced_to_orig, lp, "root_sym_represolve");
        d.project(&st.map.reduced_to_orig)
    });
    let re_pre = presolve_mip_with_options(
        &tightened,
        sub_dbg.as_ref(),
        env.budget,
        &env.config.toggles.primal_exact_presolve(),
    );
    st.metrics
        .profiler
        .record(ProfileComponent::RootRestartPresolve, rp_mark);
    match re_pre.status {
        PresolveStatus::Infeasible => Err(finish_root_infeasible(st, 0)),
        PresolveStatus::Solved => {
            if let Some(sub_sol) = re_pre.fixed_solution {
                let vals = st.map.unmap_solution(&sub_sol);
                st.inc.try_accept(
                    env.orig_problem,
                    vals,
                    NodeId(0),
                    "root_sym_represolve:fixed",
                    env.budget,
                    st.trace,
                );
            }
            Err(st.finish_root_bound_closed(lp, env.budget, true))
        }
        PresolveStatus::Reduced
            if re_pre.reduced.num_vars() < st.reduced.num_vars()
                || re_pre.reduced.num_rows() < st.reduced.num_rows() =>
        {
            let rem =
                remap_lex_constraints(&orig_sym.lex_constraints, &re_pre.map, &re_pre.reduced);
            apply_root_restart_model(env, st, re_pre);
            st.metrics.telemetry.search.root_restarts += 1;
            *lp = LpProblem::from_mip(&st.reduced, None, None);
            let mut new_sym = if rem.is_empty() {
                let m = ProfileMark::start();
                let res = detect_and_apply_root_symmetry(
                    &st.reduced,
                    lp,
                    &st.map,
                    st.debug_sol.as_ref(),
                    &mut st.init_conflicts,
                );
                st.metrics
                    .profiler
                    .record(ProfileComponent::SymmetryProp, m);
                res.map(|(s, _)| s)
                    .map_err(|()| finish_root_infeasible(st, 0))?
            } else {
                SymmetryData::default()
            };
            new_sym.lex_constraints.extend(rem);
            Ok(new_sym)
        }
        PresolveStatus::Reduced => Ok(orig_sym),
    }
}

fn remap_lex_constraints(
    cs: &[LexConstraint],
    re_map: &PresolveMap,
    re_red: &MipProblem,
) -> Vec<LexConstraint> {
    if !cs.iter().any(|c| !matches!(c, LexConstraint::Chain(_))) {
        return Vec::new();
    }
    let cmap = build_entry_map(re_map, re_red);
    cs.iter()
        .filter_map(|c| match c {
            LexConstraint::Chain(_) => None,
            LexConstraint::Pair { leader, follower } => {
                let (mut nl, mut nf, mut has_var) = (Vec::new(), Vec::new(), false);
                for (&el, &ef) in leader.iter().zip(follower) {
                    let (Some(ml), Some(mf)) = (el.remap(&cmap), ef.remap(&cmap)) else {
                        break;
                    };
                    if ml != mf {
                        has_var |= ml.is_var() || mf.is_var();
                        nl.push(ml);
                        nf.push(mf);
                    }
                }
                (has_var && !nl.is_empty()).then_some(LexConstraint::Pair {
                    leader: nl,
                    follower: nf,
                })
            }
            LexConstraint::Orbitope {
                blocks,
                num_packing_rows,
            } => remap_orbitope(blocks, *num_packing_rows, &cmap),
        })
        .collect()
}

fn remap_orbitope(
    blocks: &[Vec<SymEntry>],
    np_orig: usize,
    cmap: &[Option<SymEntry>],
) -> Option<LexConstraint> {
    if blocks.len() < 2 || blocks[0].is_empty() {
        return None;
    }
    let valid = (0..blocks[0].len())
        .take_while(|&t| blocks.iter().all(|b| b[t].remap(cmap).is_some()))
        .count();
    let kept: Vec<usize> = (0..valid)
        .filter(|&t| {
            let f = blocks[0][t].remap(cmap);
            !(matches!(f, Some(SymEntry::ConstZero | SymEntry::ConstOne))
                && blocks.iter().all(|b| b[t].remap(cmap) == f))
        })
        .collect();
    if kept.is_empty() {
        return None;
    }
    let np = kept.iter().take_while(|&&t| t < np_orig).count();
    let mut nb: Vec<Vec<SymEntry>> = blocks
        .iter()
        .map(|b| kept.iter().filter_map(|&t| b[t].remap(cmap)).collect())
        .collect();
    if nb.iter().any(|b| b.len() != kept.len()) {
        return None;
    }
    let has_var = nb.iter().flatten().any(|e| e.is_var());
    let last_nz = nb
        .iter()
        .rposition(|b| b.iter().any(|&e| e != SymEntry::ConstZero))
        .map_or(0, |i| i + 1);
    nb.truncate(last_nz);
    (has_var && nb.len() >= 2).then_some(LexConstraint::Orbitope {
        blocks: nb,
        num_packing_rows: np,
    })
}

fn const_bin_entry(v: f64) -> Option<SymEntry> {
    (v.abs() <= 1e-9)
        .then_some(SymEntry::ConstZero)
        .or_else(|| ((v - 1.0).abs() <= 1e-9).then_some(SymEntry::ConstOne))
}

fn build_entry_map(re_map: &PresolveMap, re_red: &MipProblem) -> Vec<Option<SymEntry>> {
    let mut mapped = vec![None; re_map.orig_num_vars];
    for (nj, &oc) in re_map.reduced_to_orig.iter().enumerate() {
        if oc < mapped.len()
            && re_red.vars.get(nj).is_some_and(|v| {
                v.var_type == VarType::Binary && v.lb >= -1e-9 && v.ub <= 1.0 + 1e-9
            })
        {
            mapped[oc] = Some(SymEntry::Var(nj as u32));
        }
    }
    for (oc, fv) in re_map.fixed_values.iter().enumerate().take(mapped.len()) {
        mapped[oc] = fv.and_then(const_bin_entry).or(mapped[oc]);
    }
    for op in re_map.postsolve_ops.iter().rev() {
        let PostsolveOp::Linear(sub) = op else {
            continue;
        };
        if sub.elim_orig >= mapped.len() {
            continue;
        }
        let next = match sub.terms.as_slice() {
            [] => const_bin_entry(sub.offset),
            &[(dep, coeff)] => mapped.get(dep).copied().flatten().and_then(|e| {
                (sub.offset.abs() <= 1e-9 && (coeff - 1.0).abs() <= 1e-9)
                    .then_some(e)
                    .or_else(|| {
                        ((sub.offset - 1.0).abs() <= 1e-9 && (coeff + 1.0).abs() <= 1e-9)
                            .then_some(e.negate())
                    })
            }),
            _ => None,
        };
        mapped[sub.elim_orig] = next.or(mapped[sub.elim_orig]);
    }
    mapped
}

pub(super) fn run_root_orbitope_cascade(
    reduced: &MipProblem,
    lp: &mut LpProblem,
    lex_orbitopes: &[LexConstraint],
) -> Result<(), ()> {
    let (mut fbbt, mut lb, mut ub) = (
        FbbtWork::new(lp.num_rows),
        lp.col_lb.clone(),
        lp.col_ub.clone(),
    );
    for _ in 0..MAX_CASCADE_ROUNDS {
        if !fbbt.propagate_all(reduced, lp, &mut lb, &mut ub) {
            return Err(());
        }
        let scc_fixed = propagate_binary_scc_on_lp(reduced, lp, &mut lb, &mut ub)?;
        let mut orb_fixed = false;
        for c in lex_orbitopes {
            if let LexConstraint::Orbitope {
                blocks,
                num_packing_rows: np,
            } = c
                && !propagate_orbitope_packing(blocks, *np, &mut lb, &mut ub, None, &mut orb_fixed)
            {
                return Err(());
            }
        }
        if scc_fixed == 0
            && !orb_fixed
            && probe_orbitope_pivots(reduced, lp, lex_orbitopes, &mut fbbt, &mut lb, &mut ub)? == 0
        {
            break;
        }
    }
    (lp.col_lb, lp.col_ub) = (lb, ub);
    Ok(())
}

fn probe_orbitope_pivots(
    reduced: &MipProblem,
    lp: &LpProblem,
    lex_orbitopes: &[LexConstraint],
    fbbt: &mut FbbtWork,
    lb: &mut [f64],
    ub: &mut [f64],
) -> Result<usize, ()> {
    const MAX_PIVOT_PROBES: usize = 64;
    if lp.num_cols > 15_000 || lp.num_rows > 40_000 {
        return Ok(0);
    }
    let (mut fixed, mut probes, n, mut dummy) = (0usize, 0usize, lb.len(), false);
    let (mut lb0, mut ub0, mut lb1, mut ub1) =
        (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for c in lex_orbitopes {
        let LexConstraint::Orbitope {
            blocks,
            num_packing_rows: p,
        } = c
        else {
            continue;
        };
        if *p == 0 || blocks.len() < 3 {
            continue;
        }
        for blk in blocks {
            if probes >= MAX_PIVOT_PROBES {
                return Ok(fixed);
            }
            let Some(piv) = blk[..*p]
                .iter()
                .filter_map(|e| e.var_col())
                .find(|&c| lb[c] < 0.5 && ub[c] > 0.5)
            else {
                continue;
            };
            probes += 1;
            let mut run = |one: bool, bl: &mut [f64], bu: &mut [f64]| {
                bl.copy_from_slice(lb);
                bu.copy_from_slice(ub);
                *(if one { &mut bl[piv] } else { &mut bu[piv] }) = f64::from(u8::from(one));
                for _ in 0..3 {
                    let mut of = false;
                    if !fbbt.propagate_all(reduced, lp, bl, bu)
                        || !propagate_orbitope_packing(blocks, *p, bl, bu, None, &mut of)
                    {
                        return false;
                    }
                    if !of {
                        break;
                    }
                }
                true
            };
            match (
                run(false, &mut lb0, &mut ub0),
                run(true, &mut lb1, &mut ub1),
            ) {
                (false, false) => return Err(()),
                (false, true) => {
                    lb.copy_from_slice(&lb1);
                    ub.copy_from_slice(&ub1);
                    fixed += 1;
                }
                (true, false) => {
                    lb.copy_from_slice(&lb0);
                    ub.copy_from_slice(&ub0);
                    fixed += 1;
                }
                (true, true) => {
                    for j in 0..n {
                        let (cl, cu) = (lb0[j].min(lb1[j]), ub0[j].max(ub1[j]));
                        if cl > lb[j] + BOUND_TOL {
                            lb[j] = cl;
                            fixed += 1;
                        }
                        if cu < ub[j] - BOUND_TOL {
                            ub[j] = cu;
                            fixed += 1;
                        }
                        if lb[j] > ub[j] + BOUND_TOL {
                            return Err(());
                        }
                    }
                }
            }
            if fixed > 0 && !propagate_orbitope_packing(blocks, *p, lb, ub, None, &mut dummy) {
                return Err(());
            }
        }
    }
    Ok(fixed)
}

#[inline]
fn is_unfixed_bin(reduced: &MipProblem, lb: &[f64], ub: &[f64], col: usize) -> bool {
    reduced.vars[col].var_type == VarType::Binary && lb[col] < 0.5 && ub[col] > 0.5
}

struct SmallImplGraph {
    adj: Vec<Vec<u32>>,
    direct_fix: Vec<usize>,
    edges_left: usize,
}

impl SmallImplGraph {
    fn new(n: usize) -> Self {
        Self {
            adj: vec![Vec::new(); 2 * n],
            direct_fix: Vec::new(),
            edges_left: MAX_IMPL_EDGES,
        }
    }

    fn add_impl(&mut self, u: usize, v: usize) {
        if self.edges_left == 0 || u == v {
            return;
        }
        if (u ^ 1) == v {
            self.direct_fix.push(u ^ 1);
            return;
        }
        for (a, b) in [(u, v), (v ^ 1, u ^ 1)] {
            if self.edges_left > 0 && self.adj[a].len() < 128 {
                self.adj[a].push(b as u32);
                self.edges_left -= 1;
            }
        }
    }
}

fn emit_small_bin_row(
    active: &[(usize, f64)],
    lhs_rem: f64,
    rhs_rem: f64,
    fixed_scale: f64,
    g: &mut SmallImplGraph,
) -> Result<(), ()> {
    let sa: f64 = active.iter().map(|&(_, a)| a.abs()).sum();
    let tr = REL_FEAS_EPS * (1.0 + fixed_scale + sa + rhs_rem.abs());
    let tl = REL_FEAS_EPS * (1.0 + fixed_scale + sa + lhs_rem.abs());
    let feas = |act: f64| {
        (!rhs_rem.is_finite() || act <= rhs_rem + tr)
            && (!lhs_rem.is_finite() || act >= lhs_rem - tl)
    };
    match active {
        [] => {
            if !feas(0.0) {
                return Err(());
            }
        }
        &[(c0, a0)] => match (feas(0.0), feas(a0)) {
            (false, false) => return Err(()),
            (false, true) => g.direct_fix.push(2 * c0),
            (true, false) => g.direct_fix.push(2 * c0 + 1),
            (true, true) => {}
        },
        &[(c0, a0), (c1, a1)] => {
            for (l0, v0) in [(2 * c0 + 1, 0.0), (2 * c0, a0)] {
                match (feas(v0), feas(v0 + a1)) {
                    (false, false) => g.direct_fix.push(l0 ^ 1),
                    (true, false) => g.add_impl(l0, 2 * c1 + 1),
                    (false, true) => g.add_impl(l0, 2 * c1),
                    (true, true) => {}
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn extract_bin_implications(
    reduced: &MipProblem,
    lp: &LpProblem,
    lb: &[f64],
    ub: &[f64],
    rep: Option<&[(usize, bool)]>,
    g: &mut SmallImplGraph,
) -> Result<(), ()> {
    let target_k = 2 + usize::from(rep.is_some());
    for r in 0..lp.num_rows {
        let (mut terms, mut cnt) = ([(0usize, 0.0_f64); 3], 0usize);
        let (mut s_min, mut s_max, mut f_scale, mut ok) = (0.0_f64, 0.0_f64, 0.0_f64, true);
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            let (c, a) = (lp.row_cols[pos], lp.row_vals[pos]);
            if a.abs() <= 1e-12 {
                continue;
            }
            if ub[c] - lb[c] <= BOUND_TOL {
                let (lo, hi) = if a >= 0.0 {
                    (a * lb[c], a * ub[c])
                } else {
                    (a * ub[c], a * lb[c])
                };
                if !lo.is_finite() || !hi.is_finite() {
                    ok = false;
                    break;
                }
                (s_min, s_max, f_scale) = (
                    s_min + lo,
                    s_max + hi,
                    f_scale + lo.abs().max(hi.abs()) + a.abs(),
                );
            } else if is_unfixed_bin(reduced, lb, ub, c) && cnt < target_k {
                terms[cnt] = (c, a);
                cnt += 1;
            } else {
                ok = false;
                break;
            }
        }
        if !ok || cnt != target_k {
            continue;
        }
        let Some(reps) = rep else {
            emit_small_bin_row(
                &terms[..2],
                lp.row_lhs[r] - s_max,
                lp.row_rhs[r] - s_min,
                f_scale,
                g,
            )?;
            continue;
        };
        let (mut buf, mut dist) = ([(usize::MAX, 0.0); 3], 0usize);
        for &(c, a) in &terms[..3] {
            let (rc, neg) = reps[c];
            let (ea, sh) = if neg { (-a, a) } else { (a, 0.0) };
            (s_min, s_max, f_scale) = (s_min + sh, s_max + sh, f_scale + sh.abs());
            if let Some(slot) = buf[..dist].iter_mut().find(|x| x.0 == rc) {
                slot.1 += ea;
            } else {
                buf[dist] = (rc, ea);
                dist += 1;
            }
        }
        if dist <= 2 {
            let active: Vec<_> = buf[..dist]
                .iter()
                .copied()
                .filter(|&(_, a)| a.abs() > 1e-12)
                .collect();
            emit_small_bin_row(
                &active,
                lp.row_lhs[r] - s_max,
                lp.row_rhs[r] - s_min,
                f_scale,
                g,
            )?;
        }
    }
    Ok(())
}

fn tarjan_scc(adj: &[Vec<u32>]) -> (Vec<u32>, u32) {
    let n = adj.len();
    let (mut idx, mut low, mut comp) = (vec![u32::MAX; n], vec![0u32; n], vec![u32::MAX; n]);
    let (mut on_st, mut st, mut dfs) = (vec![false; n], Vec::new(), Vec::new());
    let (mut next, mut sccs) = (0u32, 0u32);
    for start in 0..n {
        if idx[start] != u32::MAX {
            continue;
        }
        if adj[start].is_empty() {
            comp[start] = sccs;
            sccs += 1;
            continue;
        }
        (idx[start], low[start], on_st[start]) = (next, next, true);
        next += 1;
        st.push(start);
        dfs.push((start, 0usize));
        while let Some((v, ei)) = dfs.last_mut() {
            let cur = *v;
            if *ei < adj[cur].len() {
                let w = adj[cur][*ei] as usize;
                *ei += 1;
                if idx[w] == u32::MAX {
                    (idx[w], low[w], on_st[w]) = (next, next, true);
                    next += 1;
                    st.push(w);
                    dfs.push((w, 0));
                } else if on_st[w] {
                    low[cur] = low[cur].min(idx[w]);
                }
            } else {
                if low[cur] == idx[cur] {
                    while let Some(w) = st.pop() {
                        (on_st[w], comp[w]) = (false, sccs);
                        if w == cur {
                            break;
                        }
                    }
                    sccs += 1;
                }
                dfs.pop();
                if let Some(&(p, _)) = dfs.last() {
                    low[p] = low[p].min(low[cur]);
                }
            }
        }
    }
    (comp, sccs)
}

fn propagate_binary_scc_on_lp(
    reduced: &MipProblem,
    lp: &LpProblem,
    lb: &mut [f64],
    ub: &mut [f64],
) -> Result<usize, ()> {
    if lp.num_rows > MAX_SCC_ROWS {
        return Ok(0);
    }
    let n = reduced.num_vars();
    let mut g = SmallImplGraph::new(n);
    extract_bin_implications(reduced, lp, lb, ub, None, &mut g)?;
    let (comp, num_sccs) = tarjan_scc(&g.adj);

    let mut scc_min = vec![usize::MAX; num_sccs as usize];
    for j in (0..n).filter(|&j| is_unfixed_bin(reduced, lb, ub, j)) {
        let (lc, nc) = (comp[2 * j] as usize, comp[2 * j + 1] as usize);
        if lc == nc {
            return Err(());
        }
        (scc_min[lc], scc_min[nc]) = (scc_min[lc].min(2 * j), scc_min[nc].min(2 * j + 1));
    }
    let rep: Vec<_> = (0..n)
        .map(|j| {
            let best = if is_unfixed_bin(reduced, lb, ub, j) {
                scc_min[comp[2 * j] as usize]
            } else {
                2 * j
            };
            (best / 2, (best & 1) == 1)
        })
        .collect();

    let before = g.edges_left;
    extract_bin_implications(reduced, lp, lb, ub, Some(&rep), &mut g)?;
    let (fc, ns) = if g.edges_left < before {
        tarjan_scc(&g.adj)
    } else {
        (comp, num_sccs)
    };

    for (u, nbrs) in g.adj.iter().enumerate() {
        let contra = nbrs.len() >= 2
            && is_unfixed_bin(reduced, lb, ub, u / 2)
            && nbrs.iter().enumerate().any(|(i, &v)| {
                let vi = v as usize;
                fc[vi] == fc[u ^ 1] || nbrs[i + 1..].iter().any(|&w| fc[w as usize] == fc[vi ^ 1])
            });
        if contra {
            g.direct_fix.push(u ^ 1);
        }
    }
    if (0..n).any(|j| is_unfixed_bin(reduced, lb, ub, j) && fc[2 * j] == fc[2 * j + 1]) {
        return Err(());
    }

    let (mut fixed, mut forced) = (0usize, vec![false; ns as usize]);
    let mut fix = |lit: usize, lb: &mut [f64], ub: &mut [f64]| -> Result<(), ()> {
        let (col, val) = (lit / 2, f64::from(u8::from((lit & 1) == 0)));
        if (val > 0.5 && ub[col] < 0.5) || (val < 0.5 && lb[col] > 0.5) {
            return Err(());
        }
        if ub[col] - lb[col] > BOUND_TOL {
            (lb[col], ub[col]) = (val, val);
            fixed += 1;
        }
        Ok(())
    };
    for lit in g.direct_fix {
        fix(lit, lb, ub)?;
        forced[fc[lit] as usize] = true;
    }
    for j in 0..n {
        if is_unfixed_bin(reduced, lb, ub, j) {
            match (forced[fc[2 * j] as usize], forced[fc[2 * j + 1] as usize]) {
                (true, true) => return Err(()),
                (true, false) => fix(2 * j, lb, ub)?,
                (false, true) => fix(2 * j + 1, lb, ub)?,
                (false, false) => {}
            }
        }
    }
    crate::work::add((lp.num_rows + n).max(1) as u64);
    Ok(fixed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, Variable};

    #[test]
    fn near_fixed_large_coeff_emits_no_unsound_implication() {
        let vars = vec![
            Variable {
                name: "x0".into(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            },
            Variable {
                name: "x1".into(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            },
            Variable {
                name: "z".into(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 5e-10,
                obj: 0.0,
            },
        ];
        let rows = vec![ConstraintRow {
            name: "r0".into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 1.9999,
            cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
            vals: vec![1.0, 1.0, -1e6],
        }];
        let mip = MipProblem::new(
            "scaled_near_fixed".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let (mut lb, mut ub) = (lp.col_lb.clone(), lp.col_ub.clone());
        let mut g = SmallImplGraph::new(3);
        assert_eq!(
            extract_bin_implications(&mip, &lp, &lb, &ub, None, &mut g),
            Ok(())
        );
        assert_eq!(g.direct_fix, Vec::<usize>::new());
        assert!(g.adj.iter().all(Vec::is_empty));
        assert_eq!(
            propagate_binary_scc_on_lp(&mip, &lp, &mut lb, &mut ub),
            Ok(0)
        );
    }
}

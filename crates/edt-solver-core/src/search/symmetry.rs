//! Verified exact symmetry detection, root orbitope fixing, interchangeable-orbit lex
//! propagation, and stabilizer-orbit orbital branching.

use crate::lp::LpProblem;
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, VarType};
use crate::search::BOUND_TOL;
use crate::search::conflict::ConflictPool;
use crate::search::fbbt::FbbtWork;
use crate::search::symmetry_cascade::run_root_orbitope_cascade;
use crate::search::symmetry_detect::detect_structural_symmetries;
use crate::search::symmetry_model::{
    BlockFamily, VerifiedInvolution, build_symmetry_model, propagate_lex_pair,
};
use crate::search::symmetry_orbit_fix::apply_packing_stabilizer_orbit_fixing;
use crate::search::symmetry_orbitope::{
    apply_root_orbitope_fixings, orbitopal_fixing_pass, orbitope_cuts_debug_sol,
};
use crate::search::symmetry_remap::{
    LexPairConstraint, RemappedLexPair, RemappedOrbitope, propagate_lex_constraints,
};
use crate::search::symmetry_verify::{
    DetectedSymmetries, detect_interchangeable_orbits, verify_debug_sol_under_symmetries,
};
use crate::search::types::BoundChange;
use std::collections::BTreeSet;

const MAX_SYM_INIT_CLAUSES: usize = 256;

/// Verified symmetry information carried from root into B&B search.
#[derive(Debug, Default)]
pub(super) struct SymmetryData {
    interchangeable_orbits: Vec<Vec<u32>>,
    /// Disjoint `S_m` block families enforced by static lex-leader `B_p >=_lex B_q` (`p < q`).
    pub(super) lex_block_families: Vec<BlockFamily>,
    pub(super) remapped_orbitopes: Vec<RemappedOrbitope>,
    pub(super) lex_pairs: Vec<LexPairConstraint>,
    pub(super) remapped_lex_pairs: Vec<RemappedLexPair>,
    /// Remaining disjoint block families enforced by dynamic stabilizer orbital branching.
    block_families: Vec<BlockFamily>,
    /// General verified involutions enforced by dynamic stabilizer orbital branching.
    orbital_involutions: Vec<VerifiedInvolution>,
    active_orbital_col: Vec<bool>,
}

impl SymmetryData {
    #[must_use]
    pub(super) fn has_node_lex_symmetry(&self) -> bool {
        !self.interchangeable_orbits.is_empty()
            || !self.lex_block_families.is_empty()
            || !self.remapped_orbitopes.is_empty()
            || !self.lex_pairs.is_empty()
            || !self.remapped_lex_pairs.is_empty()
    }

    /// Propagates static interchangeable-orbit & block-family lexicographic constraints
    /// coupled with FBBT fixpoint on newly fixed binary variables.
    ///
    /// Returns `false` if the node is proven infeasible; respects `debug_sol` when present.
    pub(super) fn propagate_node(
        &self,
        reduced: &MipProblem,
        lp: &LpProblem,
        fbbt: &mut FbbtWork,
        conflicts: &mut ConflictPool,
        bounds: (&mut [f64], &mut [f64]),
        paranoia: (bool, Option<&DebugSolution>, &[usize]),
    ) -> bool {
        if !self.has_node_lex_symmetry() {
            return true;
        }
        let (node_lb, node_ub) = bounds;
        let (dbg_in_node, debug_sol, reduced_to_orig) = paranoia;

        let snapshot = if dbg_in_node && debug_sol.is_some() {
            Some((node_lb.to_vec(), node_ub.to_vec()))
        } else {
            None
        };

        let mut newly_fixed: Vec<BoundChange> = Vec::new();
        let pass_work = (self.interchangeable_orbits.len()
            + self.lex_block_families.len()
            + self.remapped_orbitopes.len()
            + self.lex_pairs.len()
            + self.remapped_lex_pairs.len())
        .max(1) as u64;
        for _ in 0..8 {
            crate::work::add(pass_work);
            newly_fixed.clear();
            if !self.propagate_interchangeable_pass(node_lb, node_ub, &mut newly_fixed)
                || !self.propagate_lex_blocks_pass(node_lb, node_ub, &mut newly_fixed)
            {
                return restore_if_paranoia(snapshot, node_lb, node_ub);
            }
            if newly_fixed.is_empty() {
                break;
            }
            if let Some(dbg) = debug_sol
                && dbg_in_node
                && !dbg.in_reduced_box(reduced_to_orig, node_lb, node_ub)
            {
                return restore_if_paranoia(snapshot, node_lb, node_ub);
            }
            if !fbbt.propagate_from_changes(reduced, lp, node_lb, node_ub, &newly_fixed, conflicts)
            {
                return restore_if_paranoia(snapshot, node_lb, node_ub);
            }
        }
        true
    }

    fn propagate_lex_blocks_pass(
        &self,
        node_lb: &mut [f64],
        node_ub: &mut [f64],
        newly_fixed: &mut Vec<BoundChange>,
    ) -> bool {
        let mut dummy = false;
        for fam in &self.lex_block_families {
            if !orbitopal_fixing_pass(fam, node_lb, node_ub, Some(newly_fixed), &mut dummy) {
                return false;
            }
            let m = fam.blocks.len();
            for p in 0..m {
                for q in (p + 1)..m {
                    if !propagate_lex_pair(
                        &fam.blocks[p],
                        &fam.blocks[q],
                        node_lb,
                        node_ub,
                        newly_fixed,
                    ) {
                        return false;
                    }
                }
            }
        }
        for orb in &self.remapped_orbitopes {
            if !orb.propagate(node_lb, node_ub, newly_fixed) {
                return false;
            }
        }
        propagate_lex_constraints(&self.lex_pairs, node_lb, node_ub, newly_fixed)
            && self
                .remapped_lex_pairs
                .iter()
                .all(|rlp| rlp.propagate(node_lb, node_ub, newly_fixed))
    }

    fn propagate_interchangeable_pass(
        &self,
        node_lb: &mut [f64],
        node_ub: &mut [f64],
        newly_fixed: &mut Vec<BoundChange>,
    ) -> bool {
        for orbit in &self.interchangeable_orbits {
            let mut seen_zero = false;
            for &col_u32 in orbit {
                let c = col_u32 as usize;
                if seen_zero {
                    if node_lb[c] > 0.5 {
                        return false;
                    }
                    if node_ub[c] > 0.5 {
                        node_ub[c] = 0.0;
                        newly_fixed.push(BoundChange {
                            col: col_u32,
                            is_lower: false,
                            bound: 0.0,
                            from_rc_fix: false,
                        });
                    }
                } else if node_ub[c] < 0.5 {
                    seen_zero = true;
                }
            }
            let mut seen_one = false;
            for &col_u32 in orbit.iter().rev() {
                let c = col_u32 as usize;
                if seen_one {
                    if node_ub[c] < 0.5 {
                        return false;
                    }
                    if node_lb[c] < 0.5 {
                        node_lb[c] = 1.0;
                        newly_fixed.push(BoundChange {
                            col: col_u32,
                            is_lower: true,
                            bound: 1.0,
                            from_rc_fix: false,
                        });
                    }
                } else if node_lb[c] > 0.5 {
                    seen_one = true;
                }
            }
        }
        true
    }

    /// Computes sound orbital-branching zero-fixings for the `bvar <= 0` child of a node.
    pub(super) fn orbital_fixings_for_zero_branch(
        &self,
        reduced: &MipProblem,
        bvar: usize,
        node_lb: &[f64],
        node_ub: &[f64],
        paranoia: (Option<&DebugSolution>, &[usize]),
    ) -> Vec<BoundChange> {
        if bvar >= self.active_orbital_col.len()
            || !self.active_orbital_col[bvar]
            || reduced.vars[bvar].var_type != VarType::Binary
            || node_lb[bvar] > 0.5
            || node_ub[bvar] < 0.5
        {
            return Vec::new();
        }
        crate::work::add(self.orbital_involutions.len().max(1) as u64);

        let active_invs: Vec<usize> = self
            .orbital_involutions
            .iter()
            .enumerate()
            .filter_map(|(idx, inv)| inv.stabilizes_bounds(node_lb, node_ub).then_some(idx))
            .collect();
        let active_block_groups = self.active_stabilizer_block_groups(node_lb, node_ub);
        if active_invs.is_empty() && active_block_groups.is_empty() {
            return Vec::new();
        }

        let orbit = self.compute_stabilizer_orbit(bvar as u32, &active_invs, &active_block_groups);
        let (debug_sol, reduced_to_orig) = paranoia;
        let dbg_in_zero_child = debug_sol.is_some_and(|dbg| {
            let b_val = dbg
                .values
                .get(reduced_to_orig[bvar])
                .copied()
                .unwrap_or(0.0);
            b_val < 0.5 && dbg.in_reduced_box(reduced_to_orig, node_lb, node_ub)
        });

        let mut out = Vec::new();
        for c_u32 in orbit {
            let c = c_u32 as usize;
            if c == bvar
                || reduced.vars[c].var_type != VarType::Binary
                || node_ub[c] < 0.5
                || node_lb[c] > 0.5
            {
                continue;
            }
            if dbg_in_zero_child
                && let Some(dbg) = debug_sol
                && dbg.values.get(reduced_to_orig[c]).copied().unwrap_or(0.0) > 0.5
            {
                continue;
            }
            out.push(BoundChange {
                col: c_u32,
                is_lower: false,
                bound: 0.0,
                from_rc_fix: false,
            });
        }
        out
    }

    fn compute_stabilizer_orbit(
        &self,
        start: u32,
        active_invs: &[usize],
        active_block_groups: &[(usize, Vec<usize>)],
    ) -> BTreeSet<u32> {
        let mut orbit = BTreeSet::new();
        let mut queue = Vec::new();
        orbit.insert(start);
        queue.push(start);
        let mut head = 0usize;

        while head < queue.len() && orbit.len() < 2_048 {
            let cur = queue[head];
            head += 1;
            for &inv_idx in active_invs {
                if let Some(img) = apply_involution_col(&self.orbital_involutions[inv_idx], cur)
                    && orbit.insert(img)
                {
                    queue.push(img);
                }
            }
            for &(fam_idx, ref group) in active_block_groups {
                let fam = &self.block_families[fam_idx];
                if let Some(pos) = find_col_in_block_group(fam, group, cur) {
                    for &blk_idx in group {
                        let img = fam.blocks[blk_idx][pos];
                        if orbit.insert(img) {
                            queue.push(img);
                        }
                    }
                }
            }
        }
        orbit
    }

    fn active_stabilizer_block_groups(
        &self,
        node_lb: &[f64],
        node_ub: &[f64],
    ) -> Vec<(usize, Vec<usize>)> {
        let mut groups = Vec::new();
        for (fam_idx, fam) in self.block_families.iter().enumerate() {
            let m = fam.full_blocks.len();
            if m < 2 {
                continue;
            }
            let mut visited = vec![false; m];
            for i in 0..m {
                if visited[i] {
                    continue;
                }
                let mut grp = vec![i];
                visited[i] = true;
                for j in (i + 1)..m {
                    if !visited[j]
                        && blocks_have_equal_bounds(
                            &fam.full_blocks[i],
                            &fam.full_blocks[j],
                            node_lb,
                            node_ub,
                        )
                    {
                        visited[j] = true;
                        grp.push(j);
                    }
                }
                if grp.len() >= 2 {
                    groups.push((fam_idx, grp));
                }
            }
        }
        groups
    }
}

fn restore_if_paranoia(
    snapshot: Option<(Vec<f64>, Vec<f64>)>,
    node_lb: &mut [f64],
    node_ub: &mut [f64],
) -> bool {
    if let Some((orig_lb, orig_ub)) = snapshot {
        node_lb.copy_from_slice(&orig_lb);
        node_ub.copy_from_slice(&orig_ub);
        true
    } else {
        false
    }
}

/// Detects exact verified symmetries on `(reduced, lp.col_lb, lp.col_ub)`, runs paranoia
/// invariance checks on `debug_sol`, applies root upper-triangle orbitope fixings, and seeds
/// interchangeable-orbit binary clauses.
///
/// Returns `Ok((symmetry_data, newly_fixed_cols))` or `Err(())` if sound root symmetry fixing +
/// FBBT proves the problem infeasible.
pub(super) fn detect_and_apply_root_symmetry(
    reduced: &MipProblem,
    lp: &mut LpProblem,
    map: &PresolveMap,
    debug_sol: Option<&DebugSolution>,
    init_conflicts: &mut Vec<(usize, bool, usize, bool)>,
) -> Result<(SymmetryData, usize), ()> {
    let Some(model) = build_symmetry_model(reduced, &lp.col_lb, &lp.col_ub) else {
        return Ok((SymmetryData::default(), 0));
    };
    crate::work::add((model.num_cols + model.num_rows).max(1) as u64);

    let raw_orbits = detect_interchangeable_orbits(&model);
    let mut interchangeable_col = vec![false; model.num_cols];
    for orb in &raw_orbits {
        for &c in orb {
            interchangeable_col[c as usize] = true;
        }
    }

    let structural = detect_structural_symmetries(&model, &interchangeable_col);

    if let Some(dbg) = debug_sol {
        verify_debug_sol_under_symmetries(
            reduced,
            &lp.col_lb,
            &lp.col_ub,
            map,
            dbg,
            DetectedSymmetries {
                orbits: &raw_orbits,
                families: &structural.block_families,
                invs: &structural.involutions,
                ir_perms: &structural.ir_perms,
            },
        );
    }

    let fixed_before = (0..lp.num_cols)
        .filter(|&j| lp.col_ub[j] - lp.col_lb[j] <= BOUND_TOL)
        .count();
    let (fixed_any, lex_fam_indices) =
        apply_root_orbitope_fixings(&structural.block_families, lp, map, debug_sol)?;
    let mut used_cols = vec![false; model.num_cols];
    for &idx in &lex_fam_indices {
        for &c in &structural.block_families[idx].all_block_cols {
            used_cols[c as usize] = true;
        }
    }
    let orbit_out = apply_packing_stabilizer_orbit_fixing(
        &model,
        (&structural.ir_perms, &structural.involutions),
        &mut used_cols,
        lp,
        (map, debug_sol),
        init_conflicts,
    )?;
    let newly_fixed = if fixed_any || orbit_out.fixed_count > 0 {
        let active_lex: Vec<&BlockFamily> = lex_fam_indices
            .iter()
            .filter_map(|&idx| {
                let fam = &structural.block_families[idx];
                let ok_dbg = debug_sol.is_none_or(|dbg| !orbitope_cuts_debug_sol(fam, map, dbg));
                (fam.num_packing_rows > 0 && ok_dbg).then_some(fam)
            })
            .collect();
        run_root_orbitope_cascade(reduced, lp, &active_lex)?;
        (0..lp.num_cols)
            .filter(|&j| lp.col_ub[j] - lp.col_lb[j] <= BOUND_TOL)
            .count()
            .saturating_sub(fixed_before)
    } else {
        0
    };

    let mut sym_data = finalize_symmetry_data(
        model.num_cols,
        raw_orbits,
        structural.block_families,
        &lex_fam_indices,
        structural.involutions,
        &used_cols,
        RootSymCtx {
            lp,
            map,
            debug_sol,
            init_conflicts,
        },
    );
    sym_data.lex_pairs = orbit_out.lex_pairs;
    Ok((sym_data, newly_fixed))
}

struct RootSymCtx<'a> {
    lp: &'a LpProblem,
    map: &'a PresolveMap,
    debug_sol: Option<&'a DebugSolution>,
    init_conflicts: &'a mut Vec<(usize, bool, usize, bool)>,
}

fn finalize_symmetry_data(
    num_cols: usize,
    raw_orbits: Vec<Vec<u32>>,
    block_families: Vec<BlockFamily>,
    lex_fam_indices: &BTreeSet<usize>,
    involutions: Vec<VerifiedInvolution>,
    pre_used_cols: &[bool],
    root_ctx: RootSymCtx<'_>,
) -> SymmetryData {
    let RootSymCtx {
        lp,
        map,
        debug_sol,
        init_conflicts,
    } = root_ctx;
    let mut lex_block_families: Vec<BlockFamily> = Vec::new();
    let mut used_by_lex = pre_used_cols.to_vec();
    let mut active_block_families: Vec<BlockFamily> = Vec::new();

    for (idx, fam) in block_families.into_iter().enumerate() {
        if lex_fam_indices.contains(&idx) {
            for &c in &fam.all_block_cols {
                used_by_lex[c as usize] = true;
            }
            lex_block_families.push(fam);
        } else if fam.full_blocks.len() >= 2
            && !fam.all_block_cols.iter().any(|&c| used_by_lex[c as usize])
            && has_stabilized_block_pair(&fam, &lp.col_lb, &lp.col_ub)
        {
            active_block_families.push(fam);
        }
    }

    let mut orbital_involutions: Vec<VerifiedInvolution> = involutions
        .into_iter()
        .filter(|inv| {
            !inv.col_pairs
                .iter()
                .any(|&(u, v)| used_by_lex[u as usize] || used_by_lex[v as usize])
                && inv.stabilizes_bounds(&lp.col_lb, &lp.col_ub)
        })
        .collect();

    let mut interchangeable_orbits: Vec<Vec<u32>> = Vec::new();
    for orb in raw_orbits {
        let free_orb: Vec<u32> = orb
            .into_iter()
            .filter(|&c| {
                !used_by_lex[c as usize]
                    && lp.col_lb[c as usize] < 0.5
                    && lp.col_ub[c as usize] > 0.5
            })
            .collect();
        if free_orb.len() < 2 {
            continue;
        }
        let touched = free_orb
            .iter()
            .any(|&c| col_moved_by_orbital(c, &active_block_families, &orbital_involutions));
        if touched {
            for win in free_orb.windows(2) {
                orbital_involutions.push(VerifiedInvolution {
                    col_pairs: vec![(win[0], win[1])],
                    row_pairs: Vec::new(),
                });
            }
        } else {
            interchangeable_orbits.push(free_orb);
        }
    }

    seed_interchangeable_clauses(&interchangeable_orbits, map, debug_sol, init_conflicts);

    let mut active_orbital_col = vec![false; num_cols];
    for fam in &active_block_families {
        for blk in &fam.blocks {
            for &c in blk {
                active_orbital_col[c as usize] = true;
            }
        }
    }
    for inv in &orbital_involutions {
        for &(u, v) in &inv.col_pairs {
            active_orbital_col[u as usize] = true;
            active_orbital_col[v as usize] = true;
        }
    }

    SymmetryData {
        interchangeable_orbits,
        lex_block_families,
        remapped_orbitopes: Vec::new(),
        lex_pairs: Vec::new(),
        remapped_lex_pairs: Vec::new(),
        block_families: active_block_families,
        orbital_involutions,
        active_orbital_col,
    }
}

fn seed_interchangeable_clauses(
    orbits: &[Vec<u32>],
    map: &PresolveMap,
    debug_sol: Option<&DebugSolution>,
    init_conflicts: &mut Vec<(usize, bool, usize, bool)>,
) {
    let mut added = 0usize;
    for orb in orbits {
        for win in orb.windows(2) {
            if added >= MAX_SYM_INIT_CLAUSES {
                return;
            }
            let (u, v) = (win[0] as usize, win[1] as usize);
            if let Some(dbg) = debug_sol {
                let xu = dbg
                    .values
                    .get(map.reduced_to_orig[u])
                    .copied()
                    .unwrap_or(0.0);
                let xv = dbg
                    .values
                    .get(map.reduced_to_orig[v])
                    .copied()
                    .unwrap_or(0.0);
                if xu + dbg.tol < xv {
                    continue;
                }
            }
            init_conflicts.push((u, false, v, true));
            added += 1;
        }
    }
}

#[inline]
fn blocks_have_equal_bounds(b1: &[u32], b2: &[u32], lb: &[f64], ub: &[f64]) -> bool {
    b1.iter().zip(b2.iter()).all(|(&c1, &c2)| {
        let (i1, i2) = (c1 as usize, c2 as usize);
        (lb[i1] - lb[i2]).abs() <= BOUND_TOL && (ub[i1] - ub[i2]).abs() <= BOUND_TOL
    })
}

fn has_stabilized_block_pair(fam: &BlockFamily, lb: &[f64], ub: &[f64]) -> bool {
    let m = fam.full_blocks.len();
    for i in 0..m {
        for j in (i + 1)..m {
            if blocks_have_equal_bounds(&fam.full_blocks[i], &fam.full_blocks[j], lb, ub) {
                return true;
            }
        }
    }
    false
}

fn col_moved_by_orbital(c: u32, families: &[BlockFamily], invs: &[VerifiedInvolution]) -> bool {
    families.iter().any(|fam| fam.all_block_cols.contains(&c))
        || invs
            .iter()
            .any(|inv| inv.col_pairs.iter().any(|&(u, v)| u == c || v == c))
}

fn apply_involution_col(inv: &VerifiedInvolution, col: u32) -> Option<u32> {
    inv.col_pairs
        .iter()
        .find_map(|&(u, v)| (u == col).then_some(v).or_else(|| (v == col).then_some(u)))
}

fn find_col_in_block_group(fam: &BlockFamily, group: &[usize], col: u32) -> Option<usize> {
    group
        .iter()
        .find_map(|&blk_idx| fam.blocks[blk_idx].iter().position(|&c| c == col))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::index::ColIdx;
    use crate::presolve::{PresolveMap, PresolveStatus, presolve_mip_with_options};
    use crate::problem::{ConstraintRow, ObjSense, RowSense, Variable};
    use crate::search::symmetry_verify::verify_involution;
    #[cfg(feature = "paranoia")]
    use crate::search::symmetry_verify::{ParanoiaSymCtx, verify_single_generator_on_debug_sol};
    use crate::search::{SearchConfig, SearchProblem, run_branch_and_bound};
    use crate::stats::SolveStatus;
    use crate::toggles::SolverToggles;

    fn identity_map(n: usize) -> PresolveMap {
        PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        }
    }

    fn make_interchangeable_knapsack() -> MipProblem {
        let mut vars = Vec::new();
        for i in 0..4 {
            vars.push(Variable {
                name: format!("a{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -5.0,
            });
        }
        for i in 0..4 {
            vars.push(Variable {
                name: format!("b{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -3.0,
            });
        }
        let rows = vec![
            ConstraintRow {
                name: "cap".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 11.0,
                cols: (0..8).map(|i| ColIdx(i as u32)).collect(),
                vals: vec![4.0, 4.0, 4.0, 4.0, 3.0, 3.0, 3.0, 3.0],
            },
            ConstraintRow {
                name: "card".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 3.0,
                cols: (0..8).map(|i| ColIdx(i as u32)).collect(),
                vals: vec![1.0; 8],
            },
        ];
        MipProblem::new(
            "interchangeable_knap".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    fn make_symmetric_infeasible_binpack(
        num_items: usize,
        num_bins: usize,
        cap: f64,
        weights: &[f64],
    ) -> MipProblem {
        let mut vars = Vec::new();
        for b in 0..num_bins {
            for i in 0..num_items {
                vars.push(Variable {
                    name: format!("x_{i}_{b}"),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 0.0,
                });
            }
        }
        let mut rows = Vec::new();
        for i in 0..num_items {
            rows.push(ConstraintRow {
                name: format!("assign_{i}"),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: (0..num_bins)
                    .map(|b| ColIdx((b * num_items + i) as u32))
                    .collect(),
                vals: vec![1.0; num_bins],
            });
        }
        for b in 0..num_bins {
            rows.push(ConstraintRow {
                name: format!("cap_{b}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: cap,
                cols: (0..num_items)
                    .map(|i| ColIdx((b * num_items + i) as u32))
                    .collect(),
                vals: weights.to_vec(),
            });
        }
        MipProblem::new(
            "sym_binpack".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn interchangeable_orbit_detection_and_exhaustive_optimum_match() {
        let prob = make_interchangeable_knapsack();
        let lb: Vec<f64> = prob.vars.iter().map(|v| v.lb).collect();
        let ub: Vec<f64> = prob.vars.iter().map(|v| v.ub).collect();
        let model = build_symmetry_model(&prob, &lb, &ub);
        assert!(model.is_some());
        let Some(model) = model else { return };
        let orbits = detect_interchangeable_orbits(&model);
        assert_eq!(orbits, vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]);

        let mut brute_best = f64::INFINITY;
        for mask in 0u32..(1 << 8) {
            let x: Vec<f64> = (0..8).map(|j| f64::from((mask >> j) & 1)).collect();
            let cap: f64 =
                (0..4).map(|j| 4.0 * x[j]).sum::<f64>() + (4..8).map(|j| 3.0 * x[j]).sum::<f64>();
            let card: f64 = x.iter().sum();
            if cap <= 11.0 + 1e-9 && card <= 3.0 + 1e-9 {
                brute_best = brute_best.min(prob.eval_obj(&x));
            }
        }

        let map = identity_map(8);
        let cfg = SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads: 1,
            verbose: false,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            allow_submip: false,
            toggles: SolverToggles::default(),
            lp_method: crate::lp::LpMethod::Auto,
            shadow_cut_pool: false,
            initial_primal_cutoff: None,
        };
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
            block_proj_cert: None,
        };
        let out = run_branch_and_bound(&sp, &cfg, None, Budget::unbounded(), Vec::new(), None);
        assert_eq!(out.status, SolveStatus::Optimal);
        assert!((out.primal_bound.unwrap_or(0.0) - brute_best).abs() < 1e-6);
    }

    #[test]
    fn symmetric_infeasible_binpack_detected_and_solved_fast() {
        let weights = [6.0, 6.0, 6.0, 6.0, 5.0, 5.0, 5.0];
        let prob = make_symmetric_infeasible_binpack(7, 4, 10.0, &weights);
        let lb: Vec<f64> = prob.vars.iter().map(|v| v.lb).collect();
        let ub: Vec<f64> = prob.vars.iter().map(|v| v.ub).collect();
        let model = build_symmetry_model(&prob, &lb, &ub);
        assert!(model.is_some());
        let Some(model) = model else { return };
        let structural = detect_structural_symmetries(&model, &vec![false; model.num_cols]);
        assert!(!structural.block_families.is_empty());
        assert_eq!(structural.block_families[0].blocks.len(), 4);
        assert!(structural.block_families[0].num_packing_rows >= 4);

        let map = identity_map(prob.num_vars());
        let cfg = SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads: 1,
            verbose: false,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            allow_submip: false,
            toggles: SolverToggles::default(),
            lp_method: crate::lp::LpMethod::Auto,
            shadow_cut_pool: false,
            initial_primal_cutoff: None,
        };
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
            block_proj_cert: None,
        };
        let out = run_branch_and_bound(&sp, &cfg, None, Budget::unbounded(), Vec::new(), None);
        assert_eq!(out.status, SolveStatus::Infeasible);
        assert!(
            out.nodes <= 25,
            "symmetric infeasible binpack should take <= 25 nodes, got {}",
            out.nodes
        );
    }

    #[test]
    fn tiny_perturbation_rejects_false_symmetries() {
        let mut prob = make_interchangeable_knapsack();
        prob.vars[0].obj += 1e-9;
        let lb: Vec<f64> = prob.vars.iter().map(|v| v.lb).collect();
        let ub: Vec<f64> = prob.vars.iter().map(|v| v.ub).collect();
        let model = build_symmetry_model(&prob, &lb, &ub);
        assert!(model.is_some());
        let Some(model) = model else { return };
        assert!(!verify_involution(&model, &[(0, 1)], &[]));
        assert_eq!(
            detect_interchangeable_orbits(&model),
            vec![vec![1, 2, 3], vec![4, 5, 6, 7]]
        );

        let weights = [6.0, 6.0, 5.0, 5.0];
        let mut bp = make_symmetric_infeasible_binpack(4, 3, 10.0, &weights);
        bp.rows[4].vals[0] += 1e-9;
        let lb2: Vec<f64> = bp.vars.iter().map(|v| v.lb).collect();
        let ub2: Vec<f64> = bp.vars.iter().map(|v| v.ub).collect();
        let model2 = build_symmetry_model(&bp, &lb2, &ub2);
        assert!(model2.is_some());
        let Some(model2) = model2 else { return };
        let bad_col_pairs: Vec<(u32, u32)> = (0..4).map(|i| (i, 4 + i)).collect();
        assert!(!verify_involution(&model2, &bad_col_pairs, &[(4, 5)]));
        let good_col_pairs: Vec<(u32, u32)> = (0..4).map(|i| (4 + i, 8 + i)).collect();
        assert!(verify_involution(&model2, &good_col_pairs, &[(5, 6)]));
    }

    #[test]
    fn non_canonical_debug_sol_passes_paranoia_and_preserves_optimum() {
        let prob = make_interchangeable_knapsack();
        let dbg = DebugSolution::new(vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0], 1e-6);
        let pre = presolve_mip_with_options(
            &prob,
            Some(&dbg),
            Budget::unbounded(),
            &SolverToggles::default(),
        );
        assert_eq!(pre.status, PresolveStatus::Reduced);
        let cfg = SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads: 1,
            verbose: false,
            enable_strong_branching: true,
            enable_heuristics: false,
            max_nodes: None,
            allow_submip: false,
            toggles: SolverToggles::default(),
            lp_method: crate::lp::LpMethod::Auto,
            shadow_cut_pool: false,
            initial_primal_cutoff: None,
        };
        let sp = SearchProblem {
            orig: &prob,
            reduced: &pre.reduced,
            map: &pre.map,
            initial_conflicts: &pre.binary_conflicts,
            block_proj_cert: None,
        };
        let out = run_branch_and_bound(
            &sp,
            &cfg,
            pre.debug_sol.as_ref().or(Some(&dbg)),
            Budget::unbounded(),
            Vec::new(),
            None,
        );
        assert_eq!(out.status, SolveStatus::Optimal);
        assert!((out.primal_bound.unwrap_or(0.0) - (-13.0)).abs() < 1e-6);
    }

    #[test]
    fn gac_lex_lookahead_and_conjugate_stabilizer_orbits_work() {
        // GAC-Lex: vec_p = [0, 2], vec_q = [1, 3]. With x_2 = 0, x_3 = 1 and x_0, x_1 free,
        // strict inequality at position 0 is forced: x_0 = 1, x_1 = 0!
        let mut lb = vec![0.0, 0.0, 0.0, 1.0];
        let mut ub = vec![1.0, 1.0, 0.0, 1.0];
        let mut fixed = Vec::new();
        assert!(propagate_lex_pair(
            &[0, 2],
            &[1, 3],
            &mut lb,
            &mut ub,
            &mut fixed
        ));
        assert!((lb[0] - 1.0).abs() < 1e-9 && (ub[1] - 0.0).abs() < 1e-9);
        assert_eq!(fixed.len(), 2);

        // Violation: x_0 = 0, x_1 = 1 immediately prunes.
        let mut lb2 = vec![0.0, 1.0, 0.0, 0.0];
        let mut ub2 = vec![0.0, 1.0, 1.0, 1.0];
        let mut fixed2 = Vec::new();
        assert!(!propagate_lex_pair(
            &[0, 2],
            &[1, 3],
            &mut lb2,
            &mut ub2,
            &mut fixed2
        ));
    }

    #[cfg(feature = "paranoia")]
    #[test]
    #[should_panic(expected = "PARANOIA: symmetry")]
    fn corrupted_generator_triggers_paranoia_panic() {
        let mut prob = make_interchangeable_knapsack();
        prob.vars[0].obj = -10.0;
        let lb: Vec<f64> = prob.vars.iter().map(|v| v.lb).collect();
        let ub: Vec<f64> = prob.vars.iter().map(|v| v.ub).collect();
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1e-6);
        let ctx = ParanoiaSymCtx {
            reduced: &prob,
            root_lb: &lb,
            root_ub: &ub,
            x_red: &dbg.values,
            orig_obj: prob.eval_obj(&dbg.values),
            tol: dbg.tol,
        };
        verify_single_generator_on_debug_sol(&ctx, &[(0, 1)], "fake_bad_generator");
    }

    #[test]
    fn orbitopal_fixing_shifts_diagonal_and_propagates_all_zero_blocks() {
        let fam = BlockFamily {
            blocks: vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![8, 9, 10, 11]],
            full_blocks: vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![8, 9, 10, 11]],
            all_block_cols: (0..12).collect(),
            num_packing_rows: 4,
            #[cfg(feature = "paranoia")]
            star_involutions: Vec::new(),
        };
        let mut lb = vec![0.0; 12];
        let mut ub = vec![1.0; 12];
        ub[0] = 0.0;
        let mut fixed = Vec::new();
        let mut fixed_any = false;
        assert!(orbitopal_fixing_pass(
            &fam,
            &mut lb,
            &mut ub,
            Some(&mut fixed),
            &mut fixed_any
        ));
        assert!(fixed_any);
        assert_eq!(ub[4], 0.0);
        assert_eq!(ub[5], 0.0);
        assert_eq!(ub[6], 1.0);
        assert_eq!(ub[8], 0.0);
        assert_eq!(ub[9], 0.0);
        assert_eq!(ub[10], 0.0);
        assert_eq!(ub[11], 1.0);

        ub[6] = 0.0;
        ub[7] = 0.0;
        assert!(orbitopal_fixing_pass(
            &fam,
            &mut lb,
            &mut ub,
            None,
            &mut fixed_any
        ));
        assert_eq!(ub[11], 0.0);

        lb[11] = 1.0;
        assert!(!orbitopal_fixing_pass(
            &fam,
            &mut lb,
            &mut ub,
            None,
            &mut fixed_any
        ));
    }

    fn push_xor_cut_rows(rows: &mut Vec<ConstraintRow>, c: usize, edges: &[(usize, usize)]) {
        let u_col = |v: usize| ColIdx((c * 8 + v) as u32);
        let y_col = |e: usize| ColIdx((c * 8 + 4 + e) as u32);
        let mut bcols = vec![ColIdx((c * 8) as u32)];
        let mut bvals = vec![1.0];
        for e in 0..4 {
            bcols.push(y_col(e));
            bvals.push(-1.0);
        }
        rows.push(ConstraintRow {
            name: format!("used_{c}"),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 0.0,
            cols: bcols,
            vals: bvals,
        });
        for (e, &(a, b)) in edges.iter().enumerate() {
            if a == 0 || b == 0 {
                let other = if a == 0 { b } else { a };
                rows.push(ConstraintRow {
                    name: format!("eq_{c}_{e}"),
                    sense: RowSense::Eq,
                    lhs: 0.0,
                    rhs: 0.0,
                    cols: vec![y_col(e), u_col(other)],
                    vals: vec![1.0, -1.0],
                });
            } else {
                for (tag, sense, lhs, rhs, vals) in [
                    ("x1", RowSense::Ge, 0.0, f64::INFINITY, [1.0, 1.0, -1.0]),
                    ("x2", RowSense::Ge, 0.0, f64::INFINITY, [1.0, -1.0, 1.0]),
                    (
                        "x3",
                        RowSense::Le,
                        f64::NEG_INFINITY,
                        0.0,
                        [1.0, -1.0, -1.0],
                    ),
                    ("x4", RowSense::Le, f64::NEG_INFINITY, 2.0, [1.0, 1.0, 1.0]),
                ] {
                    rows.push(ConstraintRow {
                        name: format!("{tag}_{c}_{e}"),
                        sense,
                        lhs,
                        rhs,
                        cols: vec![y_col(e), u_col(a), u_col(b)],
                        vals: vals.to_vec(),
                    });
                }
            }
        }
    }

    fn make_xor_cut_4cycle() -> (MipProblem, DebugSolution) {
        let edges = [(0usize, 1usize), (1, 2), (2, 3), (3, 0)];
        let m = 4usize;
        let bin = |name: String, obj: f64| Variable {
            name,
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        };
        let mut vars = Vec::new();
        for c in 0..m {
            vars.push(bin(format!("x_{c}"), -1.0));
            for v in 1..4 {
                vars.push(bin(format!("u_{c}_{v}"), 0.0));
            }
            for e in 0..4 {
                vars.push(bin(format!("y_{c}_{e}"), 0.0));
            }
        }
        let mut rows = Vec::new();
        for e in 0..4 {
            let cols = (0..m).map(|c| ColIdx((c * 8 + 4 + e) as u32)).collect();
            rows.push(ConstraintRow {
                name: format!("part_{e}"),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols,
                vals: vec![1.0; m],
            });
        }
        for c in 0..m {
            push_xor_cut_rows(&mut rows, c, &edges);
        }
        let prob = MipProblem::new(
            "xor_cut_4cycle".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let mut sol = vec![0.0; 32];
        for idx in [16, 17, 18, 19, 20, 23, 24, 26, 29, 30] {
            sol[idx] = 1.0;
        }
        (prob, DebugSolution::new(sol, 1e-6))
    }

    #[test]
    fn root_orbitope_cascade_solves_xor_cut_partition_and_remaps_soundly() {
        let (prob, dbg) = make_xor_cut_4cycle();
        let pre = presolve_mip_with_options(
            &prob,
            Some(&dbg),
            Budget::unbounded(),
            &SolverToggles::default(),
        );
        let cfg = SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads: 1,
            verbose: false,
            enable_strong_branching: true,
            enable_heuristics: false,
            max_nodes: None,
            allow_submip: false,
            toggles: SolverToggles::default(),
            lp_method: crate::lp::LpMethod::Auto,
            shadow_cut_pool: false,
            initial_primal_cutoff: None,
        };
        for maybe_dbg in [None, pre.debug_sol.as_ref().or(Some(&dbg))] {
            let sp = SearchProblem {
                orig: &prob,
                reduced: &pre.reduced,
                map: &pre.map,
                initial_conflicts: &pre.binary_conflicts,
                block_proj_cert: None,
            };
            let out =
                run_branch_and_bound(&sp, &cfg, maybe_dbg, Budget::unbounded(), Vec::new(), None);
            assert_eq!(out.status, SolveStatus::Optimal);
            assert!((out.primal_bound.unwrap_or(0.0) - (-2.0)).abs() < 1e-6);
        }
    }
}

//! General exact identical-block pattern reformulation (Dantzig-Wolfe aggregation).
//!
//! Detects one or more families of `K >= 4` identical, pairwise variable-disjoint bounded
//! integer blocks (`1..=4` local rows, `2..=12` local variables per block), enumerates all
//! feasible integer patterns for each block via pruned DFS, and replaces the `K * d` block
//! variables and `K * r_loc` local rows with integer pattern-count variables `z_i in [0, K]`
//! plus a single cardinality constraint (`sum z_i <= K` when a zero-contribution pattern
//! exists, or `sum z_i == K` otherwise).

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::paranoia::DebugSolution;
use crate::problem::{ConstraintRow, MipProblem, RowSense, VarType, Variable};
use crate::reformulate::pattern_detect::{
    BlockKey, CanonBlock, MIN_BLOCKS_PER_FAMILY, MatrixView, assemble_seed_blocks,
    canonicalize_block,
};
use crate::reformulate::pattern_enum::{
    EnumOutcome, KeptPattern, LocalConstraint, STRICT_FEAS_TOL, enumerate_block_patterns,
    score_patterns,
};
use std::collections::{BTreeMap, BTreeSet};

const MIN_COL_SAVINGS: usize = 16;
const MAX_SEED_GROUPS: usize = 64;
const MAX_TOTAL_BLOCK_CANONS: usize = 32_768;
const RECONSTRUCT_INT_TOL: f64 = 1e-5;
const DEBUG_INT_TOL: f64 = 1e-4;

/// Outcome of attempting identical-block pattern reformulation on a presolved MIP.
#[derive(Debug, Clone)]
pub enum PatternReformulation {
    /// No economical identical-block family was found; proceed on the presolved model.
    Unchanged,
    /// A detected local block (or emptied linking row) proved the MIP infeasible.
    Infeasible,
    /// One or more identical-block families were aggregated into pattern-count variables.
    Reformulated(Box<ReformulatedMip>),
}

/// Exact mapping for a single reformulated family of `K` identical blocks.
#[derive(Debug, Clone)]
pub struct PatternFamilyMap {
    /// For each block `k in 0..K`, presolved variable indices in canonical local order `0..d`.
    pub block_vars: Vec<Vec<usize>>,
    /// Kept feasible integer patterns `p_i` corresponding to `pattern_cols[i]`.
    pub patterns: Vec<Vec<i64>>,
    /// Column index in `ReformulatedMip::model` for each pattern-count variable `z_i`.
    pub pattern_cols: Vec<usize>,
    /// Optional zero-contribution pattern `p_0` (implicit count `K - sum(z_i)`).
    pub default_pattern: Option<Vec<i64>>,
}

/// Reformulated MILP together with exact bidirectional solution mapping.
#[derive(Debug, Clone)]
pub struct ReformulatedMip {
    pub model: MipProblem,
    pub num_presolved_vars: usize,
    /// `(presolved_col, reformulated_col)` pairs for variables untouched by reformulation.
    pub untouched_cols: Vec<(usize, usize)>,
    pub families: Vec<PatternFamilyMap>,
}

impl ReformulatedMip {
    /// Maps a presolved-space `DebugSolution` into the exact equivalent reformulated space.
    #[must_use]
    pub fn map_debug_solution(&self, presolved_dbg: &DebugSolution) -> Option<DebugSolution> {
        if presolved_dbg.values.len() < self.num_presolved_vars {
            return None;
        }
        let mut reform_vals = vec![0.0_f64; self.model.num_vars()];
        for &(pre_col, ref_col) in &self.untouched_cols {
            reform_vals[ref_col] = *presolved_dbg.values.get(pre_col)?;
        }
        for fam in &self.families {
            let pat_to_col: BTreeMap<&[i64], usize> = fam
                .patterns
                .iter()
                .zip(fam.pattern_cols.iter())
                .map(|(p, &c)| (p.as_slice(), c))
                .collect();
            let mut vec_k = Vec::new();
            for b_vars in &fam.block_vars {
                vec_k.clear();
                for &v in b_vars {
                    let raw = *presolved_dbg.values.get(v)?;
                    let rounded = raw.round();
                    if !raw.is_finite() || (raw - rounded).abs() > DEBUG_INT_TOL {
                        return None;
                    }
                    vec_k.push(rounded as i64);
                }
                if let Some(&ref_col) = pat_to_col.get(vec_k.as_slice()) {
                    reform_vals[ref_col] += 1.0;
                } else if fam.default_pattern.as_deref() != Some(vec_k.as_slice()) {
                    return None;
                }
            }
        }
        Some(DebugSolution::new(reform_vals, presolved_dbg.tol))
    }

    /// Reconstructs an exact presolved-space primal vector from a reformulated-space vector.
    #[must_use]
    pub fn reconstruct_presolved(&self, reform_vals: &[f64]) -> Option<Vec<f64>> {
        if reform_vals.len() != self.model.num_vars() {
            return None;
        }
        let mut pre_vals = vec![0.0_f64; self.num_presolved_vars];
        for &(pre_col, ref_col) in &self.untouched_cols {
            pre_vals[pre_col] = reform_vals[ref_col];
        }
        for fam in &self.families {
            let k_total = fam.block_vars.len();
            let mut cursor = 0usize;
            for (&ref_col, pat) in fam.pattern_cols.iter().zip(fam.patterns.iter()) {
                let raw = reform_vals[ref_col];
                let rounded = raw.round();
                if !raw.is_finite() || (raw - rounded).abs() > RECONSTRUCT_INT_TOL || rounded < 0.0
                {
                    return None;
                }
                let count = usize::try_from(rounded as i64).ok()?;
                let end = cursor.checked_add(count)?;
                if end > k_total {
                    return None;
                }
                assign_pattern_to_blocks(&mut pre_vals, &fam.block_vars[cursor..end], pat);
                cursor = end;
            }
            if cursor < k_total {
                let def = fam.default_pattern.as_ref()?;
                assign_pattern_to_blocks(&mut pre_vals, &fam.block_vars[cursor..k_total], def);
            }
        }
        Some(pre_vals)
    }
}

fn assign_pattern_to_blocks(pre_vals: &mut [f64], blocks: &[Vec<usize>], pat: &[i64]) {
    for b_vars in blocks {
        for (&v, &pv) in b_vars.iter().zip(pat.iter()) {
            pre_vals[v] = pv as f64;
        }
    }
}

/// Attempts exact identical-block pattern reformulation on `problem`.
#[must_use]
pub fn try_pattern_reformulation(problem: &MipProblem) -> PatternReformulation {
    try_pattern_reformulation_with_budget(problem, Budget::unbounded())
}

/// Attempts exact identical-block pattern reformulation on `problem` within `budget`.
#[must_use]
pub fn try_pattern_reformulation_with_budget(
    problem: &MipProblem,
    budget: Budget,
) -> PatternReformulation {
    if budget.is_time_exceeded() {
        return PatternReformulation::Unchanged;
    }
    let view = MatrixView::build(problem);
    let accepted = match detect_accepted_families(problem, &view, budget) {
        Ok(fams) => fams,
        Err(InfeasibleFound) => return PatternReformulation::Infeasible,
    };
    if accepted.is_empty() {
        return PatternReformulation::Unchanged;
    }
    build_reformulated_mip(problem, &view, accepted)
}

#[derive(Debug)]
struct InfeasibleFound;

struct AcceptedFamily {
    block_vars: Vec<Vec<usize>>,
    local_rows: Vec<usize>,
    kept_patterns: Vec<KeptPattern>,
    default_pattern: Option<Vec<i64>>,
}

fn detect_accepted_families(
    problem: &MipProblem,
    view: &MatrixView,
    budget: Budget,
) -> Result<Vec<AcceptedFamily>, InfeasibleFound> {
    let mut seed_order: Vec<(usize, usize)> = view
        .sig_groups
        .iter()
        .enumerate()
        .filter(|(_, g)| g.len() >= MIN_BLOCKS_PER_FAMILY)
        .map(|(id, g)| (id, g.len() * view.rows[g[0]].terms.len()))
        .collect();
    seed_order.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    seed_order.truncate(MAX_SEED_GROUPS);

    let mut claimed_vars = vec![false; problem.num_vars()];
    let mut claimed_rows = vec![false; view.rows.len()];
    let mut accepted = Vec::new();
    let mut total_canons = 0usize;

    for (sig_id, _) in seed_order {
        if budget.is_time_exceeded() || total_canons >= MAX_TOTAL_BLOCK_CANONS {
            break;
        }
        let blocks = assemble_seed_blocks(
            view,
            &view.sig_groups[sig_id],
            &claimed_vars,
            &claimed_rows,
            budget,
        );
        if blocks.len() < MIN_BLOCKS_PER_FAMILY || budget.is_time_exceeded() {
            continue;
        }
        let mut by_key: BTreeMap<BlockKey, Vec<CanonBlock>> = BTreeMap::new();
        for (b_rows, b_vars) in blocks {
            total_canons += 1;
            if total_canons > MAX_TOTAL_BLOCK_CANONS
                || (total_canons.trailing_zeros() >= 8 && budget.is_time_exceeded())
            {
                break;
            }
            let (key, canon) = canonicalize_block(problem, view, &b_rows, &b_vars);
            by_key.entry(key).or_default().push(canon);
        }
        for (_, group) in by_key {
            if group.len() < MIN_BLOCKS_PER_FAMILY
                || group.iter().any(|b| {
                    b.vars.iter().any(|&v| claimed_vars[v])
                        || b.local_rows.iter().any(|&r| claimed_rows[r])
                })
            {
                continue;
            }
            if let Some(fam) = evaluate_family(problem, view, group)? {
                for bv in &fam.block_vars {
                    for &v in bv {
                        claimed_vars[v] = true;
                    }
                }
                for &r in &fam.local_rows {
                    claimed_rows[r] = true;
                }
                accepted.push(fam);
            }
        }
    }

    Ok(accepted)
}

fn evaluate_family(
    problem: &MipProblem,
    view: &MatrixView,
    group: Vec<CanonBlock>,
) -> Result<Option<AcceptedFamily>, InfeasibleFound> {
    let k = group.len();
    let proto = &group[0];
    let d = proto.vars.len();
    let bounds: Vec<(i64, i64)> = proto
        .vars
        .iter()
        .map(|&v| view.var_int_bounds[v].unwrap_or((0, 0)))
        .collect();
    let objs: Vec<f64> = proto.vars.iter().map(|&v| problem.vars[v].obj).collect();
    let proto_local_set: BTreeSet<usize> = proto.local_rows.iter().copied().collect();
    let pos_map: BTreeMap<usize, usize> = proto
        .vars
        .iter()
        .enumerate()
        .map(|(p, &v)| (v, p))
        .collect();

    let mut local_cons = Vec::with_capacity(proto.local_rows.len());
    let mut local_nnz_per_block = 0usize;
    for &r in &proto.local_rows {
        let nr = &view.rows[r];
        let mut coeffs = vec![0.0_f64; d];
        for &(v, a) in &nr.terms {
            if let Some(&p) = pos_map.get(&v) {
                coeffs[p] = a;
            }
        }
        local_nnz_per_block += nr.terms.len();
        let row_scale = (if nr.lhs.is_finite() {
            nr.lhs.abs()
        } else {
            0.0
        })
        .max(if nr.rhs.is_finite() {
            nr.rhs.abs()
        } else {
            0.0
        });
        local_cons.push(LocalConstraint {
            lhs: nr.lhs,
            rhs: nr.rhs,
            coeffs,
            scale_tol: STRICT_FEAS_TOL * (1.0 + row_scale),
        });
    }

    let raw_patterns = match enumerate_block_patterns(&bounds, &local_cons) {
        EnumOutcome::Infeasible => return Err(InfeasibleFound),
        EnumOutcome::Aborted => return Ok(None),
        EnumOutcome::Patterns(pats) => pats,
    };

    let mut linking_rows: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
    let mut link_nnz_per_block = 0usize;
    for (pos, &v) in proto.vars.iter().enumerate() {
        for &(r, a) in &view.col_rows[v] {
            if !proto_local_set.contains(&r) {
                linking_rows.entry(r).or_default().push((pos, a));
                link_nnz_per_block += 1;
            }
        }
    }

    let Some(scored) = score_patterns(raw_patterns, &objs, &linking_rows) else {
        return Ok(None);
    };
    let p_vars = scored.kept.len();
    let old_cols = k * d;
    let old_block_nnz = k * (local_nnz_per_block + link_nnz_per_block);
    let new_pattern_nnz = scored.link_pat_nnz + p_vars;
    if p_vars * 2 > old_cols
        || old_cols < p_vars + MIN_COL_SAVINGS
        || new_pattern_nnz > old_block_nnz * 2 + 256
    {
        return Ok(None);
    }

    let mut block_vars = Vec::with_capacity(k);
    let mut local_rows = Vec::with_capacity(k * proto.local_rows.len());
    for b in group {
        block_vars.push(b.vars);
        local_rows.extend(b.local_rows);
    }
    Ok(Some(AcceptedFamily {
        block_vars,
        local_rows,
        kept_patterns: scored.kept,
        default_pattern: scored.default_pattern,
    }))
}

struct BuiltVars {
    new_vars: Vec<Variable>,
    untouched_cols: Vec<(usize, usize)>,
    old_to_new: Vec<Option<usize>>,
    families: Vec<PatternFamilyMap>,
    row_additions: BTreeMap<usize, Vec<(ColIdx, f64)>>,
    card_rows: Vec<(usize, Vec<ColIdx>, bool)>,
    is_local_row: Vec<bool>,
}

fn build_vars_and_families(
    problem: &MipProblem,
    view: &MatrixView,
    accepted: Vec<AcceptedFamily>,
) -> BuiltVars {
    let n_pre = problem.num_vars();
    let mut is_block_var = vec![false; n_pre];
    let mut is_local_row = vec![false; view.rows.len()];
    for fam in &accepted {
        for bv in &fam.block_vars {
            for &v in bv {
                is_block_var[v] = true;
            }
        }
        for &r in &fam.local_rows {
            is_local_row[r] = true;
        }
    }

    let mut new_vars = Vec::new();
    let mut untouched_cols = Vec::new();
    let mut old_to_new: Vec<Option<usize>> = vec![None; n_pre];
    let mut used_names: BTreeSet<String> = BTreeSet::new();
    for (j, var) in problem.vars.iter().enumerate() {
        if !is_block_var[j] {
            let new_idx = new_vars.len();
            old_to_new[j] = Some(new_idx);
            untouched_cols.push((j, new_idx));
            used_names.insert(var.name.clone());
            new_vars.push(var.clone());
        }
    }

    let mut families = Vec::with_capacity(accepted.len());
    let mut row_additions: BTreeMap<usize, Vec<(ColIdx, f64)>> = BTreeMap::new();
    let mut card_rows = Vec::new();
    for (f_idx, fam) in accepted.into_iter().enumerate() {
        let k = fam.block_vars.len();
        let mut patterns = Vec::with_capacity(fam.kept_patterns.len());
        let mut pattern_cols = Vec::with_capacity(fam.kept_patterns.len());
        for (p_idx, kp) in fam.kept_patterns.into_iter().enumerate() {
            let col_idx = new_vars.len();
            let mut name = format!("__pat_f{f_idx}_p{p_idx}");
            while !used_names.insert(name.clone()) {
                name.push('_');
            }
            new_vars.push(Variable {
                name,
                var_type: VarType::Integer,
                lb: 0.0,
                ub: k as f64,
                obj: kp.obj,
            });
            for (r, coeff) in kp.link_coeffs {
                row_additions
                    .entry(r)
                    .or_default()
                    .push((ColIdx(col_idx as u32), coeff));
            }
            patterns.push(kp.vec);
            pattern_cols.push(col_idx);
        }
        if !pattern_cols.is_empty() {
            let cols = pattern_cols.iter().map(|&c| ColIdx(c as u32)).collect();
            card_rows.push((k, cols, fam.default_pattern.is_some()));
        }
        families.push(PatternFamilyMap {
            block_vars: fam.block_vars,
            patterns,
            pattern_cols,
            default_pattern: fam.default_pattern,
        });
    }

    BuiltVars {
        new_vars,
        untouched_cols,
        old_to_new,
        families,
        row_additions,
        card_rows,
        is_local_row,
    }
}

fn build_reformulated_mip(
    problem: &MipProblem,
    view: &MatrixView,
    accepted: Vec<AcceptedFamily>,
) -> PatternReformulation {
    let built = build_vars_and_families(problem, view, accepted);
    let mut new_rows = Vec::new();

    for (r_idx, nr) in view.rows.iter().enumerate() {
        if built.is_local_row[r_idx] {
            continue;
        }
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for &(old_c, a) in &nr.terms {
            if let Some(nc) = built.old_to_new[old_c] {
                cols.push(ColIdx(nc as u32));
                vals.push(a);
            }
        }
        if let Some(adds) = built.row_additions.get(&r_idx) {
            for &(col, a) in adds {
                cols.push(col);
                vals.push(a);
            }
        }
        if cols.is_empty() {
            if (nr.lhs.is_finite() && 0.0 < nr.lhs - 1e-6)
                || (nr.rhs.is_finite() && 0.0 > nr.rhs + 1e-6)
            {
                return PatternReformulation::Infeasible;
            }
            continue;
        }
        new_rows.push(ConstraintRow {
            name: problem.rows[nr.orig_idx].name.clone(),
            sense: nr.sense,
            lhs: nr.lhs,
            rhs: nr.rhs,
            cols,
            vals,
        });
    }

    for (f_idx, (k, cols, has_default)) in built.card_rows.into_iter().enumerate() {
        let kf = k as f64;
        let (sense, lhs, rhs) = if has_default {
            (RowSense::Le, f64::NEG_INFINITY, kf)
        } else {
            (RowSense::Eq, kf, kf)
        };
        let vals = vec![1.0_f64; cols.len()];
        new_rows.push(ConstraintRow {
            name: format!("__pat_card_f{f_idx}"),
            sense,
            lhs,
            rhs,
            cols,
            vals,
        });
    }

    let model = MipProblem::new(
        problem.name.clone(),
        problem.obj_name.clone(),
        problem.obj_sense,
        problem.obj_offset,
        built.new_vars,
        new_rows,
    );
    PatternReformulation::Reformulated(Box::new(ReformulatedMip {
        model,
        num_presolved_vars: problem.num_vars(),
        untouched_cols: built.untouched_cols,
        families: built.families,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::ObjSense;
    use crate::search::heuristics::verify_original_solution;
    use crate::solve::{SolveConfig, solve_mip};
    use crate::stats::SolveStatus;
    use crate::toggles::{Component, SolverToggles};

    /// Builds a synthetic identical-bin packing MIP:
    /// `k` identical bins of capacity `cap`, 3 item types with weights `w` and demands `dem`.
    fn build_bin_packing(k: usize, cap: f64, w: [f64; 3], dem: [f64; 3]) -> MipProblem {
        let mut vars = Vec::new();
        let mut rows = Vec::new();
        let ubs = [
            (cap / w[0]).floor(),
            (cap / w[1]).floor(),
            (cap / w[2]).floor(),
        ];

        for b in 0..k {
            let y = vars.len();
            vars.push(Variable {
                name: format!("y_{b}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            });
            let mut cols = vec![ColIdx(y as u32)];
            let mut vals = vec![-cap];
            for i in 0..3 {
                let x = vars.len();
                vars.push(Variable {
                    name: format!("x_{b}_{i}"),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: ubs[i],
                    obj: 0.0,
                });
                cols.push(ColIdx(x as u32));
                vals.push(w[i]);
            }
            rows.push(ConstraintRow {
                name: format!("cap_{b}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 0.0,
                cols,
                vals,
            });
        }

        for (i, &d_val) in dem.iter().enumerate() {
            let cols = (0..k).map(|b| ColIdx((b * 4 + 1 + i) as u32)).collect();
            let vals = vec![1.0; k];
            rows.push(ConstraintRow {
                name: format!("dem_{i}"),
                sense: RowSense::Eq,
                lhs: d_val,
                rhs: d_val,
                cols,
                vals,
            });
        }

        MipProblem::new(
            "synth_binpack".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn synthetic_bin_packing_reformulates_and_matches_paranoia_with_open_empty_bin() {
        let prob = build_bin_packing(12, 10.0, [6.0, 4.0, 3.0], [5.0, 6.0, 7.0]);
        let res = try_pattern_reformulation(&prob);
        assert!(matches!(res, PatternReformulation::Reformulated(_)));
        let PatternReformulation::Reformulated(ref_mip) = res else {
            return;
        };
        assert!(ref_mip.model.num_vars() < prob.num_vars() / 2);
        assert_eq!(ref_mip.families.len(), 1);
        assert!(ref_mip.families[0].default_pattern.is_some());

        // 1) Verify even a strictly suboptimal solution with an OPEN EMPTY BIN (y=1, x=0,0,0)
        //    maps bijectively into the reformulated model (zero feasible-solution loss!).
        let mut subopt_vals = vec![0.0_f64; prob.num_vars()];
        for b in [11, 9, 7, 5, 3] {
            subopt_vals[b * 4] = 1.0;
            subopt_vals[b * 4 + 1] = 1.0;
            subopt_vals[b * 4 + 2] = 1.0;
        }
        subopt_vals[2 * 4] = 1.0;
        subopt_vals[2 * 4 + 2] = 1.0;
        subopt_vals[2 * 4 + 3] = 2.0;
        subopt_vals[8 * 4] = 1.0;
        subopt_vals[8 * 4 + 3] = 3.0;
        subopt_vals[10 * 4] = 1.0;
        subopt_vals[10 * 4 + 3] = 2.0;
        // Bin 0: OPEN EMPTY BIN (y=1, x=0,0,0) -> non-canonical!
        subopt_vals[0] = 1.0;

        assert_eq!(verify_original_solution(&prob, &subopt_vals), Some(9.0));
        let subopt_dbg = DebugSolution::new(subopt_vals.clone(), 1e-6);
        let mapped_subopt = ref_mip.map_debug_solution(&subopt_dbg);
        assert!(mapped_subopt.is_some());
        if let Some(m) = mapped_subopt {
            assert!((ref_mip.model.eval_obj(&m.values) - 9.0).abs() < 1e-9);
            let recon = ref_mip.reconstruct_presolved(&m.values);
            assert!(recon.is_some());
            if let Some(rv) = recon {
                assert_eq!(verify_original_solution(&prob, &rv), Some(9.0));
            }
        }

        // 2) Pass a valid OPTIMAL non-canonical debug solution (bins scattered out of order,
        //    optimal obj = 8.0) through full solve_mip under --features paranoia.
        let mut opt_dbg_vals = subopt_vals;
        opt_dbg_vals[0] = 0.0;
        assert_eq!(verify_original_solution(&prob, &opt_dbg_vals), Some(8.0));
        let dbg = DebugSolution::new(opt_dbg_vals, 1e-6);
        assert!(ref_mip.map_debug_solution(&dbg).is_some());

        let cfg_ref = SolveConfig {
            time_limit_s: 10.0,
            debug_solution: Some(dbg.clone()),
            ..SolveConfig::default()
        };
        let out_ref = solve_mip(&prob, &cfg_ref);
        assert_eq!(out_ref.stats.status, SolveStatus::Optimal);
        let ref_obj = out_ref.stats.primal_bound.unwrap_or(f64::NAN);
        assert!((ref_obj - 8.0).abs() < 1e-6);
        assert!(out_ref.solution.is_some());
        if let Some(s) = out_ref.solution.as_ref() {
            assert!(verify_original_solution(&prob, &s.values).is_some());
        }

        let mut no_ref = SolverToggles::default();
        no_ref.disable(Component::PatternReformulation);
        let cfg_base = SolveConfig {
            time_limit_s: 10.0,
            toggles: no_ref,
            debug_solution: Some(dbg),
            ..SolveConfig::default()
        };
        let out_base = solve_mip(&prob, &cfg_base);
        assert_eq!(out_base.stats.status, SolveStatus::Optimal);
        let base_obj = out_base.stats.primal_bound.unwrap_or(f64::NAN);
        assert!((ref_obj - base_obj).abs() < 1e-6);
    }

    fn mk_var(name: String, var_type: VarType, lb: f64, ub: f64, obj: f64) -> Variable {
        Variable {
            name,
            var_type,
            lb,
            ub,
            obj,
        }
    }

    fn mk_row(
        name: String,
        sense: RowSense,
        lhs: f64,
        rhs: f64,
        cols: Vec<ColIdx>,
        vals: Vec<f64>,
    ) -> ConstraintRow {
        ConstraintRow {
            name,
            sense,
            lhs,
            rhs,
            cols,
            vals,
        }
    }

    fn push_mixed_block(
        b: usize,
        sign: f64,
        vars: &mut Vec<Variable>,
        rows: &mut Vec<ConstraintRow>,
    ) -> usize {
        let base = vars.len();
        vars.push(mk_var(
            format!("y_{b}"),
            VarType::Binary,
            0.0,
            1.0,
            4.0 * sign,
        ));
        vars.push(mk_var(format!("x1_{b}"), VarType::Integer, 0.0, 2.0, -sign));
        vars.push(mk_var(
            format!("x2_{b}"),
            VarType::Integer,
            0.0,
            2.0,
            -0.5 * sign,
        ));
        let bcols = vec![
            ColIdx(base as u32),
            ColIdx((base + 1) as u32),
            ColIdx((base + 2) as u32),
        ];
        rows.push(mk_row(
            format!("loc1_{b}"),
            RowSense::Le,
            f64::NEG_INFINITY,
            0.0,
            bcols.clone(),
            vec![-5.0, 3.0, 2.0],
        ));
        rows.push(mk_row(
            format!("loc2_{b}"),
            RowSense::Le,
            f64::NEG_INFINITY,
            0.0,
            bcols,
            vec![-2.0, 1.0, 1.0],
        ));
        base
    }

    fn build_mixed_master_problem(sense: ObjSense) -> MipProblem {
        let k = 10usize;
        let sign = if sense == ObjSense::Minimize {
            1.0
        } else {
            -1.0
        };
        let mut vars = vec![
            mk_var(
                "s_cont".to_string(),
                VarType::Continuous,
                0.0,
                5.0,
                2.5 * sign,
            ),
            mk_var("m_int".to_string(), VarType::Integer, 1.0, 4.0, -3.0 * sign),
        ];
        let (s_col, m_col) = (0usize, 1usize);
        let mut rows = Vec::new();
        let block_start: Vec<usize> = (0..k)
            .map(|b| push_mixed_block(b, sign, &mut vars, &mut rows))
            .collect();

        let mut r1_cols: Vec<ColIdx> = block_start
            .iter()
            .map(|&base| ColIdx((base + 1) as u32))
            .collect();
        let mut r1_vals = vec![1.0; k];
        r1_cols.push(ColIdx(s_col as u32));
        r1_vals.push(1.0);
        rows.push(mk_row(
            "link_ranged".to_string(),
            RowSense::Le,
            5.0,
            8.0,
            r1_cols,
            r1_vals,
        ));

        let mut r2_cols: Vec<ColIdx> = block_start
            .iter()
            .map(|&base| ColIdx((base + 2) as u32))
            .collect();
        let mut r2_vals = vec![1.0; k];
        r2_cols.push(ColIdx(m_col as u32));
        r2_vals.push(-1.0);
        rows.push(mk_row(
            "link_ge".to_string(),
            RowSense::Ge,
            3.0,
            f64::INFINITY,
            r2_cols,
            r2_vals,
        ));

        rows.push(mk_row(
            "master_only".to_string(),
            RowSense::Le,
            f64::NEG_INFINITY,
            5.0,
            vec![ColIdx(s_col as u32), ColIdx(m_col as u32)],
            vec![1.0, 1.0],
        ));

        MipProblem::new(
            "mixed_master".to_string(),
            "obj".to_string(),
            sense,
            1.25,
            vars,
            rows,
        )
    }

    #[test]
    fn mixed_problem_with_untouched_master_vars_min_and_max_exact() {
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            let prob = build_mixed_master_problem(sense);

            let check = try_pattern_reformulation(&prob);
            assert!(matches!(check, PatternReformulation::Reformulated(_)));
            if let PatternReformulation::Reformulated(rm) = check {
                assert_eq!(rm.untouched_cols.len(), 2);
                assert_eq!(rm.families.len(), 1);
            }

            let out_ref = solve_mip(&prob, &SolveConfig::default());
            let mut no_ref = SolverToggles::default();
            no_ref.disable(Component::PatternReformulation);
            let out_base = solve_mip(
                &prob,
                &SolveConfig {
                    toggles: no_ref,
                    ..SolveConfig::default()
                },
            );

            assert_eq!(out_ref.stats.status, SolveStatus::Optimal);
            assert_eq!(out_base.stats.status, SolveStatus::Optimal);
            let p_ref = out_ref.stats.primal_bound.unwrap_or(f64::NAN);
            let p_base = out_base.stats.primal_bound.unwrap_or(f64::NAN);
            assert!((p_ref - p_base).abs() < 1e-6);
            if let Some(sol) = &out_ref.solution {
                assert!(verify_original_solution(&prob, &sol.values).is_some());
            }
        }
    }

    #[test]
    fn economics_gate_skips_small_k_and_high_pattern_count() {
        let small_k = build_bin_packing(3, 10.0, [6.0, 4.0, 3.0], [2.0, 2.0, 2.0]);
        assert!(matches!(
            try_pattern_reformulation(&small_k),
            PatternReformulation::Unchanged
        ));

        let mut vars = Vec::new();
        let mut rows = Vec::new();
        for b in 0..4 {
            let base = vars.len();
            for j in 0..3 {
                vars.push(Variable {
                    name: format!("x_{b}_{j}"),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1.0,
                });
            }
            rows.push(ConstraintRow {
                name: format!("r_{b}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: vec![
                    ColIdx(base as u32),
                    ColIdx((base + 1) as u32),
                    ColIdx((base + 2) as u32),
                ],
                vals: vec![1.0, 1.0, 1.0],
            });
        }
        let tiny_savings = MipProblem::new(
            "tiny".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        assert!(matches!(
            try_pattern_reformulation(&tiny_savings),
            PatternReformulation::Unchanged
        ));

        let mut h_vars = Vec::new();
        let mut h_rows = Vec::new();
        for b in 0..40 {
            let base = h_vars.len();
            let mut cols = Vec::new();
            let mut vals = Vec::new();
            for j in 0..10 {
                h_vars.push(Variable {
                    name: format!("h_{b}_{j}"),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1.0,
                });
                cols.push(ColIdx((base + j) as u32));
                vals.push(1.0);
            }
            h_rows.push(ConstraintRow {
                name: format!("hr_{b}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 9.0,
                cols,
                vals,
            });
        }
        let high_pat = MipProblem::new(
            "high_pat".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            h_vars,
            h_rows,
        );
        assert!(matches!(
            try_pattern_reformulation(&high_pat),
            PatternReformulation::Unchanged
        ));
    }

    #[test]
    fn infeasible_local_block_proves_infeasible() {
        let mut vars = Vec::new();
        let mut rows = Vec::new();
        for b in 0..8 {
            let base = vars.len();
            vars.push(Variable {
                name: format!("a_{b}"),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 3.0,
                obj: 1.0,
            });
            vars.push(Variable {
                name: format!("b_{b}"),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 3.0,
                obj: 1.0,
            });
            rows.push(ConstraintRow {
                name: format!("odd_eq_{b}"),
                sense: RowSense::Eq,
                lhs: 3.0,
                rhs: 3.0,
                cols: vec![ColIdx(base as u32), ColIdx((base + 1) as u32)],
                vals: vec![2.0, 2.0],
            });
        }
        let prob = MipProblem::new(
            "infeas_blocks".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        assert!(matches!(
            try_pattern_reformulation(&prob),
            PatternReformulation::Infeasible
        ));
        let out = solve_mip(&prob, &SolveConfig::default());
        assert_eq!(out.stats.status, SolveStatus::Infeasible);
        assert!(out.solution.is_none());
    }

    #[test]
    fn multiple_families_and_exact_equality_cardinality_without_default_pattern() {
        let mut vars = Vec::new();
        let mut rows = Vec::new();
        let mut link_cols = Vec::new();
        let mut link_vals = Vec::new();

        // Family A: 10 identical blocks with non-zero lower bound (x0 + x1 + x2 == 2, x_j in [0, 2]),
        // cost 2*x0 + 3*x1 + 5*x2 (NO zero-contribution pattern -> equality sum z_i == 10!).
        for b in 0..10 {
            let base = vars.len();
            vars.push(mk_var(format!("fa0_{b}"), VarType::Integer, 0.0, 2.0, 2.0));
            vars.push(mk_var(format!("fa1_{b}"), VarType::Integer, 0.0, 2.0, 3.0));
            vars.push(mk_var(format!("fa2_{b}"), VarType::Integer, 0.0, 2.0, 5.0));
            rows.push(ConstraintRow {
                name: format!("fa_loc_{b}"),
                sense: RowSense::Eq,
                lhs: 2.0,
                rhs: 2.0,
                cols: vec![
                    ColIdx(base as u32),
                    ColIdx((base + 1) as u32),
                    ColIdx((base + 2) as u32),
                ],
                vals: vec![1.0, 1.0, 1.0],
            });
            link_cols.push(ColIdx((base + 1) as u32));
            link_vals.push(1.0);
            link_cols.push(ColIdx((base + 2) as u32));
            link_vals.push(2.0);
        }

        // Family B: 10 identical bin blocks (y in {0,1}, u0, u1 in [0,1], u0 + u1 <= y),
        // with zero-contribution default pattern (0,0,0) -> inequality sum z_i <= 10.
        for b in 0..10 {
            let base = vars.len();
            vars.push(mk_var(format!("fby_{b}"), VarType::Binary, 0.0, 1.0, 4.0));
            vars.push(mk_var(format!("fbu0_{b}"), VarType::Binary, 0.0, 1.0, 0.0));
            vars.push(mk_var(format!("fbu1_{b}"), VarType::Binary, 0.0, 1.0, 1.0));
            rows.push(ConstraintRow {
                name: format!("fb_loc_{b}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 0.0,
                cols: vec![
                    ColIdx(base as u32),
                    ColIdx((base + 1) as u32),
                    ColIdx((base + 2) as u32),
                ],
                vals: vec![-1.0, 1.0, 1.0],
            });
            link_cols.push(ColIdx((base + 1) as u32));
            link_vals.push(1.0);
            link_cols.push(ColIdx((base + 2) as u32));
            link_vals.push(2.0);
        }

        rows.push(ConstraintRow {
            name: "shared_demand".to_string(),
            sense: RowSense::Ge,
            lhs: 17.0,
            rhs: f64::INFINITY,
            cols: link_cols,
            vals: link_vals,
        });

        let prob = MipProblem::new(
            "two_families".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let res = try_pattern_reformulation(&prob);
        assert!(matches!(res, PatternReformulation::Reformulated(_)));
        if let PatternReformulation::Reformulated(ref_mip) = res {
            assert_eq!(ref_mip.families.len(), 2);
            assert!(ref_mip.families.iter().any(|f| f.default_pattern.is_none()));
            assert!(ref_mip.families.iter().any(|f| f.default_pattern.is_some()));
        }

        let out_ref = solve_mip(&prob, &SolveConfig::default());
        let mut no_ref = SolverToggles::default();
        no_ref.disable(Component::PatternReformulation);
        let out_base = solve_mip(
            &prob,
            &SolveConfig {
                toggles: no_ref,
                ..SolveConfig::default()
            },
        );
        assert_eq!(out_ref.stats.status, SolveStatus::Optimal);
        assert_eq!(out_base.stats.status, SolveStatus::Optimal);
        let p_ref = out_ref.stats.primal_bound.unwrap_or(f64::NAN);
        let p_base = out_base.stats.primal_bound.unwrap_or(f64::NAN);
        assert!((p_ref - p_base).abs() < 1e-6);
        if let Some(sol) = &out_ref.solution {
            assert!(verify_original_solution(&prob, &sol.values).is_some());
        }
    }

    #[test]
    fn zero_budget_exits_pattern_reformulation_immediately() {
        let prob = build_bin_packing(12, 10.0, [4.0, 3.0, 2.0], [5.0, 11.0, 7.0]);
        let res = try_pattern_reformulation_with_budget(&prob, Budget::wall_clock(0.0));
        assert!(matches!(res, PatternReformulation::Unchanged));
    }
}

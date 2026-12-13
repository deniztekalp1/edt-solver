//! Sound root cutting-plane separators (GMI tableau cuts and VUB-substituted c-MIR cuts)
//! with fast O(nnz) orthogonality filtering and inactive-cut purging.
//!
//! Every generated cut is:
//! 1. Derived in unscaled original-reduced space with exact safe rounding/drop relaxation.
//! 2. Filtered for numerical conditioning (coefficient dynamic range, sparsity, efficacy, orthogonality).
//! 3. Verified live against `DebugSolution` under `--features paranoia` before being added.

use crate::index::ColIdx;
use crate::lp::lu::{BasisFactor, SparseVec};
use crate::lp::{Basis, LpConfig, LpProblem, LpStatus, VarStatus, csr_to_csc, solve_lp_with_basis};
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, VarType};
use std::time::Instant;

const GMI_FRAC_MIN: f64 = 2e-3;
const GMI_FRAC_MAX: f64 = 1.0 - 2e-3;
const CMIR_FRAC_MIN: f64 = 1e-4;
const CMIR_FRAC_MAX: f64 = 1.0 - 1e-4;
const MIN_EFFICACY: f64 = 5e-4;
const MAX_DYN_RANGE: f64 = 1e5;
const MAX_COSINE_SIM: f64 = 0.90;
const DROP_COEFF_TOL: f64 = 1e-10;
const RHS_SAFETY_EPS: f64 = 1e-8;

/// A validated linear cutting plane `sum_k vals[k] * x[cols[k]] <= rhs` in reduced variable space.
#[derive(Debug, Clone)]
pub struct Cut {
    pub cols: Vec<usize>,
    pub vals: Vec<f64>,
    pub rhs: f64,
    pub efficacy: f64,
    pub norm: f64,
}

/// Configuration for the root cutting-plane loop.
#[derive(Debug, Clone)]
pub struct CutConfig {
    pub max_rounds: usize,
    pub max_cuts_per_round: usize,
    pub max_active_cuts: usize,
    pub time_budget_s: f64,
    pub seed: u64,
}

impl Default for CutConfig {
    fn default() -> Self {
        Self {
            max_rounds: 16,
            max_cuts_per_round: 60,
            max_active_cuts: 300,
            time_budget_s: 1.5,
            seed: 42,
        }
    }
}

/// Detected Variable Upper Bound `x_cont <= coeff * x_bin + const_ub` (`coeff > 0`, `x_bin` binary).
#[derive(Debug, Clone, Copy)]
struct VubInfo {
    bin_col: usize,
    coeff: f64,
    const_ub: f64,
}

/// Runs multi-round root cutting planes (GMI + VUB-substituted c-MIR) on `lp`,
/// updating `lp` and `basis` in place and purging inactive cuts afterwards.
/// Returns total number of cuts applied across all rounds.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn run_root_cut_loop(
    reduced: &MipProblem,
    map: &PresolveMap,
    lp: &mut LpProblem,
    basis: &mut Basis,
    initial_primal: &[f64],
    debug_sol: Option<&DebugSolution>,
    cut_cfg: &CutConfig,
    lp_iters: &mut u64,
) -> usize {
    let t0 = Instant::now();
    let n = lp.num_cols;
    // Identify the true count of original presolved rows (before any prior cut passes).
    let orig_num_rows = lp
        .orig_row_map
        .iter()
        .position(Option::is_none)
        .unwrap_or(lp.num_rows);
    if n == 0 || orig_num_rows == 0 {
        return 0;
    }

    // Purge any cuts from earlier passes that became inactive after bound tightening.
    if lp.num_rows > orig_num_rows {
        purge_inactive_cuts(lp, basis, orig_num_rows);
    }

    let is_int: Vec<bool> = reduced
        .vars
        .iter()
        .map(|v| matches!(v.var_type, VarType::Binary | VarType::Integer))
        .collect();
    if !is_int.iter().any(|&b| b) {
        return 0;
    }

    let max_cut_nnz = (n / 3).clamp(60, 180);

    // Precompute binary variable mask for Knapsack Cover cuts.
    let is_bin: Vec<bool> = reduced
        .vars
        .iter()
        .enumerate()
        .map(|(j, v)| {
            v.var_type == VarType::Binary && lp.col_lb[j] >= -1e-9 && lp.col_ub[j] <= 1.0 + 1e-9
        })
        .collect();

    // Precompute which original rows have all-integer coefficients on integer variables.
    let row_is_int_slack = detect_integer_slack_rows(lp, &is_int);

    // Precompute simple VUBs `y <= u * z + c` for continuous variables to power c-MIR aggregation.
    let vubs = detect_vubs(reduced, lp);

    // Identify original equality rows for Marchand-Wolsey multi-row flow aggregation.
    let is_eq_row: Vec<bool> = (0..orig_num_rows)
        .map(|r| {
            lp.row_lhs[r].is_finite()
                && lp.row_rhs[r].is_finite()
                && (lp.row_rhs[r] - lp.row_lhs[r]).abs() <= 1e-9
        })
        .collect();

    let mut cur_primal = initial_primal.to_vec();
    let mut prev_obj = eval_min_obj(lp, &cur_primal);
    let mut total_applied = 0usize;
    let mut stall_rounds = 0usize;
    let mut cos_work = vec![0.0_f64; n];

    for round in 0..cut_cfg.max_rounds {
        let elapsed = t0.elapsed().as_secs_f64();
        if elapsed >= cut_cfg.time_budget_s {
            break;
        }

        // Purge inactive cuts between rounds whenever cut count grows.
        if lp.num_rows > orig_num_rows + 220 {
            purge_inactive_cuts(lp, basis, orig_num_rows);
        }
        if lp.num_rows >= orig_num_rows + cut_cfg.max_active_cuts {
            break;
        }

        let mut pool: Vec<Cut> = Vec::new();

        // 1. Separate VUB-substituted c-MIR cuts (single-row + Marchand-Wolsey multi-row aggregation).
        separate_cmir_cuts(
            lp,
            &cur_primal,
            &is_int,
            &vubs,
            &is_eq_row,
            orig_num_rows,
            max_cut_nnz,
            &mut pool,
        );

        // 2. Separate Lifted Minimal Knapsack Cover cuts on original rows.
        separate_knapsack_cover_cuts(
            lp,
            &cur_primal,
            &is_bin,
            orig_num_rows,
            max_cut_nnz,
            &mut pool,
        );

        // 3. Separate Zero-Half ({0, 1/2}-CG) cuts on pure-integer rows (1-row, 2-row, and GF(2)).
        separate_zero_half_cuts(
            lp,
            &cur_primal,
            &is_int,
            &row_is_int_slack,
            orig_num_rows,
            max_cut_nnz,
            &mut pool,
        );

        // 4. Separate GMI cuts from optimal simplex tableau (skip if time is nearly up).
        if t0.elapsed().as_secs_f64() < cut_cfg.time_budget_s * 0.85 {
            separate_gmi_cuts(
                lp,
                basis,
                &cur_primal,
                &is_int,
                &row_is_int_slack,
                orig_num_rows,
                max_cut_nnz,
                &mut pool,
            );
        }

        if pool.is_empty() {
            break;
        }

        // Rank by efficacy descending (tie-break deterministically by sparsity and rhs).
        pool.sort_by(|a, b| {
            b.efficacy
                .total_cmp(&a.efficacy)
                .then_with(|| a.cols.len().cmp(&b.cols.len()))
                .then_with(|| a.rhs.total_cmp(&b.rhs))
        });

        let remaining_slots = (orig_num_rows + cut_cfg.max_active_cuts).saturating_sub(lp.num_rows);
        let budget = cut_cfg.max_cuts_per_round.min(remaining_slots);
        if budget == 0 {
            break;
        }

        let selected = select_orthogonal_cuts(&pool, budget, &mut cos_work);
        if selected.is_empty() {
            break;
        }

        // Verify every selected cut under --features paranoia before adding!
        if let Some(dbg) = debug_sol {
            for cut in &selected {
                let orig_cols: Vec<ColIdx> = cut
                    .cols
                    .iter()
                    .map(|&c| ColIdx(map.reduced_to_orig[c] as u32))
                    .collect();
                dbg.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "root_cut_plane");
            }
        }

        // Append cuts to LP and extend warm-start basis (preserving dual feasibility!).
        let batch: Vec<(Vec<usize>, Vec<f64>, f64, f64)> = selected
            .into_iter()
            .map(|c| (c.cols, c.vals, f64::NEG_INFINITY, c.rhs))
            .collect();
        let added = lp.add_rows_batch(&batch);
        if added == 0 {
            break;
        }
        basis.extend_for_new_rows(n, added);
        total_applied += added;

        // Re-solve LP warm-started from the extended dual-feasible basis.
        let rem = (cut_cfg.time_budget_s - t0.elapsed().as_secs_f64()).max(0.01);
        let lp_cfg = LpConfig {
            max_iters: 15_000,
            time_limit_s: rem,
            seed: cut_cfg.seed.wrapping_add(round as u64),
            ..LpConfig::default()
        };
        let sol = solve_lp_with_basis(lp, basis, &lp_cfg);
        *lp_iters += sol.iters;

        match sol.status {
            LpStatus::Optimal => {
                *basis = sol.basis;
                cur_primal = sol.primal;
                let new_obj = eval_min_obj(lp, &cur_primal);
                let gain = new_obj - prev_obj;
                let rel_gain = gain / (1.0 + prev_obj.abs());
                prev_obj = new_obj;

                // Stop if LP solution is already integral!
                let all_int = (0..n)
                    .all(|j| !is_int[j] || (cur_primal[j] - cur_primal[j].round()).abs() <= 1e-6);
                if all_int {
                    break;
                }

                if rel_gain < 1e-5 && gain < 1e-5 {
                    stall_rounds += 1;
                    if stall_rounds >= 2 {
                        break;
                    }
                } else {
                    stall_rounds = 0;
                }
            }
            LpStatus::Infeasible => {
                // Cuts proved infeasibility! Do NOT purge cuts so caller sees infeasibility.
                return total_applied;
            }
            _ => {
                break;
            }
        }
    }

    // Purge all inactive (basic-slack) cuts after root cutting finishes so B&B stays fast and lean!
    if lp.num_rows > orig_num_rows {
        purge_inactive_cuts(lp, basis, orig_num_rows);
    }

    total_applied
}

/// Removes added cut rows (`r >= orig_num_rows`) whose logical slack is `Basic` at the current
/// optimal LP basis. Dropping a basic-slack row removes both that row and its `-e_r` basis column,
/// keeping the remaining basis nonsingular, dual-feasible, and primal-optimal with identical objective.
fn purge_inactive_cuts(lp: &mut LpProblem, basis: &mut Basis, orig_num_rows: usize) {
    let n = lp.num_cols;
    let m = lp.num_rows;
    if m <= orig_num_rows || basis.basic_vars.len() != m || basis.var_status.len() != n + m {
        return;
    }

    let mut keep_row = vec![true; m];
    let mut dropped = 0usize;
    for r in orig_num_rows..m {
        if matches!(basis.var_status[n + r], VarStatus::Basic(_)) {
            keep_row[r] = false;
            dropped += 1;
        }
    }
    if dropped == 0 {
        return;
    }

    // Build old-row -> new-row mapping.
    let mut old_to_new: Vec<Option<usize>> = vec![None; m];
    let mut new_m = 0usize;
    for r in 0..m {
        if keep_row[r] {
            old_to_new[r] = Some(new_m);
            new_m += 1;
        }
    }

    // Rebuild LP CSR rows.
    let mut new_lhs = Vec::with_capacity(new_m);
    let mut new_rhs = Vec::with_capacity(new_m);
    let mut new_orig_map = Vec::with_capacity(new_m);
    let mut new_row_starts = Vec::with_capacity(new_m + 1);
    let mut new_row_cols = Vec::with_capacity(lp.row_cols.len());
    let mut new_row_vals = Vec::with_capacity(lp.row_vals.len());
    new_row_starts.push(0);

    for r in 0..m {
        if !keep_row[r] {
            continue;
        }
        new_lhs.push(lp.row_lhs[r]);
        new_rhs.push(lp.row_rhs[r]);
        new_orig_map.push(lp.orig_row_map[r]);
        let start = lp.row_starts[r];
        let end = lp.row_starts[r + 1];
        new_row_cols.extend_from_slice(&lp.row_cols[start..end]);
        new_row_vals.extend_from_slice(&lp.row_vals[start..end]);
        new_row_starts.push(new_row_cols.len());
    }

    let (col_starts, col_rows, col_vals) =
        csr_to_csc(new_m, n, &new_row_starts, &new_row_cols, &new_row_vals);

    lp.num_rows = new_m;
    lp.row_lhs = new_lhs;
    lp.row_rhs = new_rhs;
    lp.orig_row_map = new_orig_map;
    lp.row_starts = new_row_starts;
    lp.row_cols = new_row_cols;
    lp.row_vals = new_row_vals;
    lp.col_starts = col_starts;
    lp.col_rows = col_rows;
    lp.col_vals = col_vals;

    // Rebuild basis: keep all basic vars except dropped basic logicals, remap logical indices.
    let mut new_basic_vars = Vec::with_capacity(new_m);
    let mut new_var_status = vec![VarStatus::AtLower; n + new_m];

    // Copy nonbasic statuses for structural vars and kept logical vars.
    new_var_status[..n].copy_from_slice(&basis.var_status[..n]);
    for r in 0..m {
        if let Some(nr) = old_to_new[r] {
            new_var_status[n + nr] = basis.var_status[n + r];
        }
    }

    let mut new_dse = Vec::with_capacity(new_m);
    let old_dse = basis.dse_weights.as_deref();

    for (pos, &v) in basis.basic_vars.iter().enumerate() {
        let remapped = if v < n {
            Some(v)
        } else {
            let old_r = v - n;
            old_to_new[old_r].map(|nr| n + nr)
        };
        if let Some(new_v) = remapped {
            let new_pos = new_basic_vars.len();
            new_basic_vars.push(new_v);
            new_var_status[new_v] = VarStatus::Basic(new_pos);
            new_dse.push(old_dse.and_then(|d| d.get(pos).copied()).unwrap_or(1.0));
        }
    }

    basis.basic_vars = new_basic_vars;
    basis.var_status = new_var_status;
    basis.dse_weights = Some(new_dse);
}

/// Separates Gomory Mixed-Integer (GMI) cuts from the exact unscaled simplex tableau.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn separate_gmi_cuts(
    lp: &LpProblem,
    basis: &Basis,
    primal: &[f64],
    is_int: &[bool],
    row_is_int_slack: &[bool],
    orig_num_rows: usize,
    max_cut_nnz: usize,
    out: &mut Vec<Cut>,
) {
    let n = lp.num_cols;
    let m = lp.num_rows;
    if basis.basic_vars.len() != m || basis.var_status.len() != n + m {
        return;
    }

    // Collect candidate fractional basic integer positions.
    let mut frac_rows: Vec<(usize, usize, f64)> = Vec::new();
    for (p, &v) in basis.basic_vars.iter().enumerate() {
        if v < n && is_int[v] {
            let x = primal[v];
            let f0 = x - x.floor();
            if (GMI_FRAC_MIN..=GMI_FRAC_MAX).contains(&f0) {
                let dist = f0.min(1.0 - f0);
                frac_rows.push((p, v, dist));
            }
        }
    }
    if frac_rows.is_empty() {
        return;
    }

    // Sort by most fractional first and cap how many tableau rows we solve per round.
    frac_rows.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
    frac_rows.truncate(60);

    // Factorize the unscaled basis matrix B cleanly once for this cut round.
    let mut factor = BasisFactor::new(m);
    let fac_res = factor.factorize(m, |pos, col_out| {
        let v = basis.basic_vars[pos];
        if v < n {
            for idx in lp.col_starts[v]..lp.col_starts[v + 1] {
                col_out.push((lp.col_rows[idx], lp.col_vals[idx]));
            }
        } else {
            col_out.push((v - n, -1.0));
        }
    });
    if !fac_res.singular_cols.is_empty() {
        return;
    }

    let mut rho = SparseVec::default();
    let mut row_alpha_vals = vec![0.0_f64; n + m];
    let mut row_alpha_mark = vec![0u32; n + m];
    let mut row_alpha_idx: Vec<usize> = Vec::new();
    let mut stamp = 1u32;

    let mut cut_dense = vec![0.0_f64; n];
    let mut cut_mark = vec![0u32; n];
    let mut cut_idx: Vec<usize> = Vec::new();
    let mut cut_stamp = 1u32;

    for (p, v_p, _) in frac_rows {
        let x_p = primal[v_p];
        let f0 = x_p - x_p.floor();
        if !(GMI_FRAC_MIN..=GMI_FRAC_MAX).contains(&f0) {
            continue;
        }

        // Compute tableau row p via BTRAN: rho = B^{-T} e_p.
        factor.btran_unit(p, &mut rho);
        if rho.is_empty() {
            continue;
        }

        // Compute alpha_j = rho^T a_j for nonbasic variables.
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            row_alpha_mark.fill(0);
            stamp = 1;
        }
        row_alpha_idx.clear();

        let mut abort_row = false;
        for (&r, &rho_r) in rho.indices.iter().zip(rho.values.iter()) {
            if rho_r.abs() > 1e8 {
                abort_row = true;
                break;
            }
            for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
                let c = lp.row_cols[pos];
                if matches!(basis.var_status[c], VarStatus::Basic(_) | VarStatus::Fixed) {
                    continue;
                }
                let contrib = rho_r * lp.row_vals[pos];
                if row_alpha_mark[c] == stamp {
                    row_alpha_vals[c] += contrib;
                } else {
                    row_alpha_mark[c] = stamp;
                    row_alpha_vals[c] = contrib;
                    row_alpha_idx.push(c);
                }
            }
            let logical = n + r;
            if !matches!(
                basis.var_status[logical],
                VarStatus::Basic(_) | VarStatus::Fixed
            ) {
                row_alpha_mark[logical] = stamp;
                row_alpha_vals[logical] = -rho_r;
                row_alpha_idx.push(logical);
            }
        }
        if abort_row {
            continue;
        }

        for &j in &row_alpha_idx {
            let a = row_alpha_vals[j];
            if a.abs() > 1e7 || (basis.var_status[j] == VarStatus::Zero && a.abs() > 1e-10) {
                abort_row = true;
                break;
            }
        }
        if abort_row {
            continue;
        }

        // Compute GMI coefficients gamma_j >= 0 in shifted y_j >= 0 space and substitute back to x.
        cut_stamp = cut_stamp.wrapping_add(1);
        if cut_stamp == 0 {
            cut_mark.fill(0);
            cut_stamp = 1;
        }
        cut_idx.clear();
        let mut cut_rhs = -1.0_f64;

        for &j in &row_alpha_idx {
            let alpha = row_alpha_vals[j];
            if alpha.abs() <= 1e-12 {
                continue;
            }
            let status = basis.var_status[j];
            let (a_bar, bound_val, is_lower) = match status {
                VarStatus::AtLower => (alpha, var_lb(lp, j), true),
                VarStatus::AtUpper => (-alpha, var_ub(lp, j), false),
                _ => continue,
            };
            if !bound_val.is_finite() {
                abort_row = true;
                break;
            }

            let y_is_int = if j < n {
                is_int[j] && (bound_val - bound_val.round()).abs() <= 1e-9
            } else {
                let r = j - n;
                r < orig_num_rows
                    && row_is_int_slack[r]
                    && (bound_val - bound_val.round()).abs() <= 1e-9
            };

            let gamma = if y_is_int {
                let fj = a_bar - a_bar.floor();
                if fj <= f0 {
                    fj / f0
                } else {
                    (1.0 - fj) / (1.0 - f0)
                }
            } else if a_bar >= 0.0 {
                a_bar / f0
            } else {
                -a_bar / (1.0 - f0)
            };

            if gamma <= 1e-12 || !gamma.is_finite() {
                continue;
            }

            if j < n {
                let coeff_x = if is_lower { -gamma } else { gamma };
                if is_lower {
                    cut_rhs -= gamma * bound_val;
                } else {
                    cut_rhs += gamma * bound_val;
                }
                add_dense_entry(
                    j,
                    coeff_x,
                    &mut cut_dense,
                    &mut cut_mark,
                    cut_stamp,
                    &mut cut_idx,
                );
            } else {
                let r = j - n;
                let sign = if is_lower { -gamma } else { gamma };
                if is_lower {
                    cut_rhs -= gamma * bound_val;
                } else {
                    cut_rhs += gamma * bound_val;
                }
                for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
                    let c = lp.row_cols[pos];
                    let a_rc = lp.row_vals[pos];
                    add_dense_entry(
                        c,
                        sign * a_rc,
                        &mut cut_dense,
                        &mut cut_mark,
                        cut_stamp,
                        &mut cut_idx,
                    );
                }
            }
            if cut_idx.len() > max_cut_nnz * 2 {
                abort_row = true;
                break;
            }
        }

        if abort_row || cut_idx.is_empty() || !cut_rhs.is_finite() {
            continue;
        }

        if let Some(cut) =
            finalize_and_filter_cut(lp, primal, &cut_idx, &cut_dense, cut_rhs, max_cut_nnz)
        {
            out.push(cut);
        }
    }
}

/// Separates VUB-substituted c-MIR cuts from original constraint rows and
/// Marchand-Wolsey multi-row aggregations (eliminating positive-flow continuous variables).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn separate_cmir_cuts(
    lp: &LpProblem,
    primal: &[f64],
    is_int: &[bool],
    vubs: &[Option<VubInfo>],
    is_eq_row: &[bool],
    orig_num_rows: usize,
    max_cut_nnz: usize,
    out: &mut Vec<Cut>,
) {
    let n = lp.num_cols;
    let mut base_dense = vec![0.0_f64; n];
    let mut base_mark = vec![0u32; n];
    let mut base_idx: Vec<usize> = Vec::new();
    let mut base_stamp = 1u32;

    let mut agg_dense = vec![0.0_f64; n];
    let mut agg_mark = vec![0u32; n];
    let mut agg_idx: Vec<usize> = Vec::new();
    let mut agg_stamp = 1u32;

    let mut cut_dense = vec![0.0_f64; n];
    let mut cut_mark = vec![0u32; n];
    let mut cut_idx: Vec<usize> = Vec::new();
    let mut cut_stamp = 1u32;

    let mut used_rows = vec![0u32; orig_num_rows];
    let mut used_stamp = 1u32;

    for r in 0..orig_num_rows {
        let start = lp.row_starts[r];
        let end = lp.row_starts[r + 1];
        let row_len = end - start;
        if row_len == 0 || row_len > 250 {
            continue;
        }

        let mut sides: [(f64, f64); 2] = [(0.0, 0.0); 2];
        let mut num_sides = 0usize;
        if lp.row_rhs[r].is_finite() {
            sides[num_sides] = (1.0, lp.row_rhs[r]);
            num_sides += 1;
        }
        if lp.row_lhs[r].is_finite() {
            sides[num_sides] = (-1.0, -lp.row_lhs[r]);
            num_sides += 1;
        }

        for &(row_sign, init_rhs) in &sides[..num_sides] {
            let mut act = 0.0_f64;
            for pos in start..end {
                act += row_sign * lp.row_vals[pos] * primal[lp.row_cols[pos]];
            }
            if init_rhs - act > 1e-2 * (1.0 + init_rhs.abs()) {
                continue;
            }

            base_stamp = base_stamp.wrapping_add(1);
            if base_stamp == 0 {
                base_mark.fill(0);
                base_stamp = 1;
            }
            base_idx.clear();
            let mut cur_rhs = init_rhs;
            for pos in start..end {
                add_dense_entry(
                    lp.row_cols[pos],
                    row_sign * lp.row_vals[pos],
                    &mut base_dense,
                    &mut base_mark,
                    base_stamp,
                    &mut base_idx,
                );
            }

            used_stamp = used_stamp.wrapping_add(1);
            if used_stamp == 0 {
                used_rows.fill(0);
                used_stamp = 1;
            }
            used_rows[r] = used_stamp;

            let max_agg_steps = if is_eq_row[r] { 12 } else { 3 };

            for agg_step in 0..max_agg_steps {
                let mut best_step_cut: Option<Cut> = None;
                for vub_mode in 0..2u8 {
                    agg_stamp = agg_stamp.wrapping_add(1);
                    if agg_stamp == 0 {
                        agg_mark.fill(0);
                        agg_stamp = 1;
                    }
                    agg_idx.clear();
                    let mut agg_rhs = cur_rhs;
                    let mut any_vub_diff = false;

                    for &c in &base_idx {
                        let a = base_dense[c];
                        if a.abs() <= 1e-12 {
                            continue;
                        }
                        if !is_int[c]
                            && a < -1e-9
                            && let Some(vub) = vubs[c]
                        {
                            let vub_slack =
                                vub.coeff * primal[vub.bin_col] + vub.const_ub - primal[c];
                            let lb_slack = if lp.col_lb[c].is_finite() {
                                primal[c] - lp.col_lb[c]
                            } else {
                                f64::INFINITY
                            };
                            let should_sub = if vub_mode == 0 {
                                vub_slack <= lb_slack + 1e-6
                            } else {
                                true
                            };
                            if !should_sub {
                                any_vub_diff = true;
                            }
                            if should_sub {
                                agg_rhs -= a * vub.const_ub;
                                add_dense_entry(
                                    vub.bin_col,
                                    a * vub.coeff,
                                    &mut agg_dense,
                                    &mut agg_mark,
                                    agg_stamp,
                                    &mut agg_idx,
                                );
                                continue;
                            }
                        }
                        add_dense_entry(
                            c,
                            a,
                            &mut agg_dense,
                            &mut agg_mark,
                            agg_stamp,
                            &mut agg_idx,
                        );
                    }

                    if let Some(cut) = generate_cmir_from_row(
                        lp,
                        primal,
                        is_int,
                        &agg_idx,
                        &agg_dense,
                        agg_rhs,
                        max_cut_nnz,
                        &mut cut_dense,
                        &mut cut_mark,
                        &mut cut_idx,
                        &mut cut_stamp,
                    ) && best_step_cut
                        .as_ref()
                        .is_none_or(|prev| cut.efficacy > prev.efficacy)
                    {
                        best_step_cut = Some(cut);
                    }

                    if vub_mode == 0 && !any_vub_diff {
                        break;
                    }
                }

                if let Some(cut) = best_step_cut {
                    out.push(cut);
                }

                if agg_step + 1 >= max_agg_steps || base_idx.len() > 100 {
                    break;
                }
                let Some((r2, mult)) = find_next_aggregation_row(
                    lp,
                    primal,
                    is_int,
                    is_eq_row,
                    orig_num_rows,
                    &base_idx,
                    &base_dense,
                    &used_rows,
                    used_stamp,
                ) else {
                    break;
                };
                used_rows[r2] = used_stamp;
                cur_rhs += mult * lp.row_rhs[r2];
                for pos in lp.row_starts[r2]..lp.row_starts[r2 + 1] {
                    let c = lp.row_cols[pos];
                    let v = mult * lp.row_vals[pos];
                    add_dense_entry(
                        c,
                        v,
                        &mut base_dense,
                        &mut base_mark,
                        base_stamp,
                        &mut base_idx,
                    );
                }
                base_idx.retain(|&c| base_dense[c].abs() > 1e-11);
                if base_idx.is_empty() || !cur_rhs.is_finite() {
                    break;
                }
            }
        }
    }
}

/// Finds an unused original equality row `r2` and multiplier `mult` that cancels a positive
/// interior continuous variable in the current aggregated inequality (Marchand-Wolsey flow aggregation).
#[allow(clippy::too_many_arguments)]
fn find_next_aggregation_row(
    lp: &LpProblem,
    primal: &[f64],
    is_int: &[bool],
    is_eq_row: &[bool],
    orig_num_rows: usize,
    base_idx: &[usize],
    base_dense: &[f64],
    used_rows: &[u32],
    used_stamp: u32,
) -> Option<(usize, f64)> {
    let mut best_cand: Option<(usize, f64, f64)> = None;
    for &c in base_idx {
        if is_int[c] {
            continue;
        }
        let a = base_dense[c];
        if a.abs() <= 1e-9 {
            continue;
        }
        let x = primal[c];
        // Prefer positive flow variables (including saturated arcs at ub) to expand flow cutsets.
        let dist_l = if lp.col_lb[c].is_finite() {
            (x - lp.col_lb[c]).max(0.0)
        } else {
            x.abs() + 1.0
        };
        if dist_l <= 1e-5 {
            continue;
        }
        let dist_u = if lp.col_ub[c].is_finite() {
            (lp.col_ub[c] - x).max(0.0)
        } else {
            dist_l
        };
        // Give bonus to strictly interior flows while still allowing saturated positive flows!
        let flow_score = if dist_u > 1e-5 { dist_l * 2.0 } else { dist_l };
        let mut has_unused_eq = false;
        for &r2 in &lp.col_rows[lp.col_starts[c]..lp.col_starts[c + 1]] {
            if r2 < orig_num_rows && is_eq_row[r2] && used_rows[r2] != used_stamp {
                has_unused_eq = true;
                break;
            }
        }
        if !has_unused_eq {
            continue;
        }
        let score = flow_score * a.abs();
        if best_cand.is_none_or(|(_, _, bs)| score > bs) {
            best_cand = Some((c, a, score));
        }
    }

    let (c, a_base, _) = best_cand?;
    let mut best_row: Option<(usize, f64, usize)> = None;
    for pos in lp.col_starts[c]..lp.col_starts[c + 1] {
        let r2 = lp.col_rows[pos];
        if r2 >= orig_num_rows || !is_eq_row[r2] || used_rows[r2] == used_stamp {
            continue;
        }
        let a_r2 = lp.col_vals[pos];
        if a_r2.abs() <= 1e-9 {
            continue;
        }
        let mult = -a_base / a_r2;
        if mult.abs() < 1e-4 || mult.abs() > 1e4 {
            continue;
        }
        let r_len = lp.row_starts[r2 + 1] - lp.row_starts[r2];
        if r_len > 60 {
            continue;
        }
        if best_row.is_none_or(|(_, _, bl)| r_len < bl) {
            best_row = Some((r2, mult, r_len));
        }
    }

    best_row.map(|(r2, mult, _)| (r2, mult))
}

/// Applies the exact c-MIR procedure across candidate divisors on a single aggregated row.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn generate_cmir_from_row(
    lp: &LpProblem,
    primal: &[f64],
    is_int: &[bool],
    agg_idx: &[usize],
    agg_dense: &[f64],
    agg_rhs: f64,
    max_cut_nnz: usize,
    cut_dense: &mut [f64],
    cut_mark: &mut [u32],
    cut_idx: &mut Vec<usize>,
    cut_stamp: &mut u32,
) -> Option<Cut> {
    let mut deltas: Vec<f64> = Vec::with_capacity(8);
    deltas.push(1.0);
    let mut max_int_a = 0.0_f64;
    for &c in agg_idx {
        if is_int[c] {
            let a = agg_dense[c].abs();
            if a > 1e-6 && a < 1e7 {
                max_int_a = max_int_a.max(a);
                let x = primal[c];
                let dist = (x - x.floor()).min(x.ceil() - x);
                if dist > 1e-5
                    && deltas.len() < 7
                    && !deltas.iter().any(|&d| (d - a).abs() <= 1e-6 * a)
                {
                    deltas.push(a);
                }
            }
        }
    }
    if max_int_a > 1e-6
        && !deltas
            .iter()
            .any(|&d| (d - max_int_a).abs() <= 1e-6 * max_int_a)
    {
        deltas.push(max_int_a);
    }

    let mut best_row_cut: Option<Cut> = None;

    for &delta in &deltas {
        if delta <= 1e-9 {
            continue;
        }
        let inv_d = 1.0 / delta;

        let mut b_hat = agg_rhs * inv_d;
        let mut shifted: Vec<(usize, f64, bool, f64)> = Vec::with_capacity(agg_idx.len());
        let mut valid = true;

        for &c in agg_idx {
            let a_tilde = agg_dense[c] * inv_d;
            if a_tilde.abs() <= 1e-12 {
                continue;
            }
            let l = lp.col_lb[c];
            let u = lp.col_ub[c];
            let x = primal[c];

            if is_int[c] {
                let use_ub = if l.is_finite() && u.is_finite() {
                    (u - x) < (x - l)
                } else {
                    u.is_finite() && !l.is_finite()
                };
                if use_ub {
                    if !u.is_finite() || (u - u.round()).abs() > 1e-9 {
                        valid = false;
                        break;
                    }
                    b_hat -= a_tilde * u;
                    shifted.push((c, -a_tilde, false, u));
                } else {
                    if !l.is_finite() || (l - l.round()).abs() > 1e-9 {
                        valid = false;
                        break;
                    }
                    b_hat -= a_tilde * l;
                    shifted.push((c, a_tilde, true, l));
                }
            } else if a_tilde < 0.0 && u.is_finite() {
                b_hat -= a_tilde * u;
                shifted.push((c, -a_tilde, false, u));
            } else if l.is_finite() {
                b_hat -= a_tilde * l;
                shifted.push((c, a_tilde, true, l));
            } else if u.is_finite() {
                b_hat -= a_tilde * u;
                shifted.push((c, -a_tilde, false, u));
            } else {
                valid = false;
                break;
            }
        }

        if !valid || !b_hat.is_finite() {
            continue;
        }
        let f = b_hat - b_hat.floor();
        if !(CMIR_FRAC_MIN..=CMIR_FRAC_MAX).contains(&f) {
            continue;
        }
        let b_floor = b_hat.floor();
        let inv_1mf = 1.0 / (1.0 - f);

        *cut_stamp = cut_stamp.wrapping_add(1);
        if *cut_stamp == 0 {
            cut_mark.fill(0);
            *cut_stamp = 1;
        }
        cut_idx.clear();
        let mut rhs_x = b_floor;

        for &(c, a_hat, is_lower, bound_val) in &shifted {
            let mir_coeff = if is_int[c] {
                let fj = a_hat - a_hat.floor();
                if fj > f + 1e-12 {
                    a_hat.floor() + (fj - f) * inv_1mf
                } else {
                    a_hat.floor()
                }
            } else if a_hat < -1e-12 {
                a_hat * inv_1mf
            } else {
                0.0
            };
            if mir_coeff.abs() <= 1e-12 {
                continue;
            }
            if is_lower {
                rhs_x += mir_coeff * bound_val;
                add_dense_entry(c, mir_coeff, cut_dense, cut_mark, *cut_stamp, cut_idx);
            } else {
                rhs_x -= mir_coeff * bound_val;
                add_dense_entry(c, -mir_coeff, cut_dense, cut_mark, *cut_stamp, cut_idx);
            }
        }

        if let Some(cut) =
            finalize_and_filter_cut(lp, primal, cut_idx, cut_dense, rhs_x, max_cut_nnz)
            && best_row_cut
                .as_ref()
                .is_none_or(|prev| cut.efficacy > prev.efficacy)
        {
            best_row_cut = Some(cut);
        }
    }

    best_row_cut
}

/// Separates Lifted Minimal Knapsack Cover cuts using exact sequential 0-1 DP lifting.
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn separate_knapsack_cover_cuts(
    lp: &LpProblem,
    primal: &[f64],
    is_bin: &[bool],
    orig_num_rows: usize,
    max_cut_nnz: usize,
    out: &mut Vec<Cut>,
) {
    let n = lp.num_cols;
    let mut cut_dense = vec![0.0_f64; n];
    let mut cut_mark = vec![0u32; n];
    let mut cut_idx: Vec<usize> = Vec::new();
    let mut cut_stamp = 1u32;

    for r in 0..orig_num_rows {
        let start = lp.row_starts[r];
        let end = lp.row_starts[r + 1];
        let len = end - start;
        if !(3..=200).contains(&len) {
            continue;
        }

        for dir in 0..2u8 {
            let (sign, raw_rhs) = if dir == 0 {
                if !lp.row_rhs[r].is_finite() {
                    continue;
                }
                (1.0, lp.row_rhs[r])
            } else {
                if !lp.row_lhs[r].is_finite() {
                    continue;
                }
                (-1.0, -lp.row_lhs[r])
            };

            // Extract binary knapsack `sum w_k y_k <= b_knap` with `w_k > 0`, `y_k in {0, 1}`.
            let mut b_knap = raw_rhs;
            // (col, weight, complemented, y_lp_val)
            let mut items: Vec<(usize, f64, bool, f64)> = Vec::with_capacity(len);
            let mut valid = true;
            let mut total_w = 0.0_f64;
            let mut has_frac = false;

            for pos in start..end {
                let c = lp.row_cols[pos];
                let a = sign * lp.row_vals[pos];
                if a.abs() <= 1e-12 {
                    continue;
                }
                if is_bin[c] && (lp.col_ub[c] - lp.col_lb[c]) > 0.5 {
                    let x = primal[c].clamp(0.0, 1.0);
                    if a > 0.0 {
                        items.push((c, a, false, x));
                        total_w += a;
                        if x > 1e-4 && x < 1.0 - 1e-4 {
                            has_frac = true;
                        }
                    } else {
                        let w = -a;
                        let y = 1.0 - x;
                        b_knap += w;
                        items.push((c, w, true, y));
                        total_w += w;
                        if y > 1e-4 && y < 1.0 - 1e-4 {
                            has_frac = true;
                        }
                    }
                } else if a > 0.0 {
                    if lp.col_lb[c].is_finite() {
                        b_knap -= a * lp.col_lb[c];
                    } else {
                        valid = false;
                        break;
                    }
                } else if lp.col_ub[c].is_finite() {
                    b_knap -= a * lp.col_ub[c];
                } else {
                    valid = false;
                    break;
                }
            }

            if !valid
                || !has_frac
                || items.len() < 3
                || b_knap <= 1e-6
                || total_w <= b_knap + 1e-6 * (1.0 + b_knap.abs())
            {
                continue;
            }

            // Try two greedy cover orderings: (0) ascending (1 - y)/w, (1) descending y then w.
            let mut best_cut: Option<Cut> = None;
            for order_mode in 0..2u8 {
                let mut order: Vec<usize> = (0..items.len()).collect();
                if order_mode == 0 {
                    order.sort_by(|&i, &j| {
                        let si = (1.0 - items[i].3) / items[i].1.max(1e-9);
                        let sj = (1.0 - items[j].3) / items[j].1.max(1e-9);
                        si.total_cmp(&sj)
                            .then_with(|| items[j].1.total_cmp(&items[i].1))
                            .then_with(|| items[i].0.cmp(&items[j].0))
                    });
                } else {
                    order.sort_by(|&i, &j| {
                        items[j]
                            .3
                            .total_cmp(&items[i].3)
                            .then_with(|| items[j].1.total_cmp(&items[i].1))
                            .then_with(|| items[i].0.cmp(&items[j].0))
                    });
                }

                // Greedily build a cover C with sum_{k in C} w_k > b_knap.
                let cover_eps = 1e-6 * (1.0 + b_knap.abs());
                let mut in_cover = vec![false; items.len()];
                let mut cover: Vec<usize> = Vec::new();
                let mut cover_w = 0.0_f64;
                for &idx in &order {
                    cover.push(idx);
                    in_cover[idx] = true;
                    cover_w += items[idx].1;
                    if cover_w > b_knap + cover_eps {
                        break;
                    }
                }
                if cover_w <= b_knap + cover_eps || cover.len() < 2 {
                    continue;
                }

                // Make C minimal by dropping redundant items (lowest y first, then smallest weight).
                cover.sort_by(|&i, &j| {
                    items[i]
                        .3
                        .total_cmp(&items[j].3)
                        .then_with(|| items[i].1.total_cmp(&items[j].1))
                });
                let mut minimal_cover: Vec<usize> = Vec::with_capacity(cover.len());
                for idx in cover {
                    if cover_w - items[idx].1 > b_knap + cover_eps {
                        cover_w -= items[idx].1;
                        in_cover[idx] = false;
                    } else {
                        minimal_cover.push(idx);
                    }
                }

                let r_size = minimal_cover.len();
                if !(2..=40).contains(&r_size) {
                    continue;
                }
                let cover_rhs = r_size - 1;

                // Exact sequential 0-1 DP lifting:
                // min_weight[k] = lower bound on min weight of already-lifted items achieving coeff sum >= k.
                minimal_cover.sort_by(|&i, &j| items[i].1.total_cmp(&items[j].1));
                let mut min_weight = vec![f64::INFINITY; cover_rhs + 1];
                min_weight[0] = 0.0;
                let mut pref = 0.0_f64;
                for (k, &idx) in minimal_cover.iter().take(cover_rhs).enumerate() {
                    pref += items[idx].1;
                    min_weight[k + 1] = pref;
                }

                let mut lifted_coeffs = vec![0usize; items.len()];
                for &idx in &minimal_cover {
                    lifted_coeffs[idx] = 1;
                }

                // Lift non-cover items in descending LP value order (so active items get max lifting).
                let mut non_cover: Vec<usize> =
                    (0..items.len()).filter(|&idx| !in_cover[idx]).collect();
                non_cover.sort_by(|&i, &j| {
                    items[j]
                        .3
                        .total_cmp(&items[i].3)
                        .then_with(|| items[j].1.total_cmp(&items[i].1))
                        .then_with(|| items[i].0.cmp(&items[j].0))
                });

                let dp_tol = 1e-6 * (1.0 + b_knap.abs());
                for idx in non_cover {
                    let w_j = items[idx].1;
                    let b_rem = b_knap - w_j;
                    if b_rem < -dp_tol {
                        continue;
                    }
                    let mut k_star = 0usize;
                    for (k, &mw) in min_weight.iter().enumerate() {
                        if mw <= b_rem + dp_tol {
                            k_star = k;
                        }
                    }
                    let alpha = cover_rhs.saturating_sub(k_star);
                    if alpha > 0 {
                        lifted_coeffs[idx] = alpha;
                        for k in (1..=cover_rhs).rev() {
                            let prev_k = k.saturating_sub(alpha);
                            let cand_w = min_weight[prev_k] + w_j;
                            if cand_w < min_weight[k] {
                                min_weight[k] = cand_w;
                            }
                        }
                    }
                }

                // Quick violation check in y-space before uncomplementing.
                let lhs_y: f64 = lifted_coeffs
                    .iter()
                    .enumerate()
                    .map(|(idx, &a)| (a as f64) * items[idx].3)
                    .sum();
                if lhs_y <= (cover_rhs as f64) + 1e-3 {
                    continue;
                }

                // Uncomplement back to original reduced variables x.
                cut_stamp = cut_stamp.wrapping_add(1);
                if cut_stamp == 0 {
                    cut_mark.fill(0);
                    cut_stamp = 1;
                }
                cut_idx.clear();
                let mut rhs_x = cover_rhs as f64;
                for (idx, &alpha) in lifted_coeffs.iter().enumerate() {
                    if alpha == 0 {
                        continue;
                    }
                    let (col, _, comp, _) = items[idx];
                    let a_f = alpha as f64;
                    if comp {
                        rhs_x -= a_f;
                        add_dense_entry(
                            col,
                            -a_f,
                            &mut cut_dense,
                            &mut cut_mark,
                            cut_stamp,
                            &mut cut_idx,
                        );
                    } else {
                        add_dense_entry(
                            col,
                            a_f,
                            &mut cut_dense,
                            &mut cut_mark,
                            cut_stamp,
                            &mut cut_idx,
                        );
                    }
                }

                if let Some(cut) =
                    finalize_and_filter_cut(lp, primal, &cut_idx, &cut_dense, rhs_x, max_cut_nnz)
                    && best_cut
                        .as_ref()
                        .is_none_or(|prev| cut.efficacy > prev.efficacy)
                {
                    best_cut = Some(cut);
                }
            }

            if let Some(cut) = best_cut {
                out.push(cut);
            }
        }
    }
}

/// Pure-integer `<=` row candidate for Zero-Half (`{0, 1/2}`-CG) cut separation.
struct ZhRow {
    orig_row: usize,
    is_negated: bool,
    cols: Vec<usize>,
    coeffs: Vec<i64>,
    rhs: i64,
    slack: f64,
    odd_cols: Vec<usize>,
    shifted_rhs_odd: bool,
}

/// Separates Zero-Half (`{0, 1/2}`-CG) cuts from 1-row, 2-row, and GF(2) tight-row combinations.
#[allow(clippy::too_many_lines)]
fn separate_zero_half_cuts(
    lp: &LpProblem,
    primal: &[f64],
    is_int: &[bool],
    row_is_int_slack: &[bool],
    orig_num_rows: usize,
    max_cut_nnz: usize,
    out: &mut Vec<Cut>,
) {
    let n = lp.num_cols;
    let mut best_bound: Vec<Option<(bool, i64, f64)>> = vec![None; n];
    for j in 0..n {
        if !is_int[j] {
            continue;
        }
        let l = lp.col_lb[j];
        let u = lp.col_ub[j];
        let x = primal[j];
        let l_ok = l.is_finite() && (l - l.round()).abs() <= 1e-9 && l.abs() <= 1e9;
        let u_ok = u.is_finite() && (u - u.round()).abs() <= 1e-9 && u.abs() <= 1e9;
        let dl = if l_ok {
            (x - l).max(0.0)
        } else {
            f64::INFINITY
        };
        let du = if u_ok {
            (u - x).max(0.0)
        } else {
            f64::INFINITY
        };
        if l_ok && (!u_ok || dl <= du) {
            best_bound[j] = Some((false, l.round() as i64, dl));
        } else if u_ok {
            best_bound[j] = Some((true, u.round() as i64, du));
        }
    }

    let mut zh_rows: Vec<ZhRow> = Vec::new();
    for r in 0..orig_num_rows {
        if !row_is_int_slack[r] {
            continue;
        }
        let start = lp.row_starts[r];
        let end = lp.row_starts[r + 1];
        let len = end - start;
        if len == 0 || len > 64 {
            continue;
        }

        let mut act = 0.0_f64;
        let mut all_valid = true;
        for pos in start..end {
            let c = lp.row_cols[pos];
            let a = lp.row_vals[pos];
            if best_bound[c].is_none() || a.abs() > 1e7 {
                all_valid = false;
                break;
            }
            act += a * primal[c];
        }
        if !all_valid {
            continue;
        }

        for dir in 0..2u8 {
            let (sign, raw_rhs, slack) = if dir == 0 {
                if !lp.row_rhs[r].is_finite() {
                    continue;
                }
                (1.0, lp.row_rhs[r], lp.row_rhs[r] - act)
            } else {
                if !lp.row_lhs[r].is_finite() {
                    continue;
                }
                (-1.0, -lp.row_lhs[r], act - lp.row_lhs[r])
            };
            if slack > 0.85 || raw_rhs.abs() > 1e9 {
                continue;
            }
            let rhs_int = (raw_rhs + 1e-7).floor() as i64;
            let mut cols = Vec::with_capacity(len);
            let mut coeffs = Vec::with_capacity(len);
            let mut odd_cols = Vec::new();
            let mut shifted_rhs_parity = rhs_int.rem_euclid(2) as u8;

            for pos in start..end {
                let c = lp.row_cols[pos];
                let a_i = (sign * lp.row_vals[pos]).round() as i64;
                if a_i == 0 {
                    continue;
                }
                cols.push(c);
                coeffs.push(a_i);
                if a_i.rem_euclid(2) == 1 {
                    odd_cols.push(c);
                    if let Some((_, b_int, _)) = best_bound[c]
                        && b_int.rem_euclid(2) == 1
                    {
                        shifted_rhs_parity ^= 1;
                    }
                }
            }
            if cols.is_empty() {
                continue;
            }
            zh_rows.push(ZhRow {
                orig_row: r,
                is_negated: dir == 1,
                cols,
                coeffs,
                rhs: rhs_int,
                slack: slack.max(0.0),
                odd_cols,
                shifted_rhs_odd: shifted_rhs_parity == 1,
            });
            if zh_rows.len() >= 1500 {
                break;
            }
        }
        if zh_rows.len() >= 1500 {
            break;
        }
    }

    if zh_rows.is_empty() {
        return;
    }

    let mut cut_dense = vec![0.0_f64; n];
    let mut cut_mark = vec![0u32; n];
    let mut cut_idx: Vec<usize> = Vec::new();
    let mut cut_stamp = 1u32;
    let mut acc_vals = vec![0i64; n];
    let mut acc_mark = vec![0u32; n];
    let mut acc_idx: Vec<usize> = Vec::new();
    let mut acc_stamp = 1u32;

    let mut emit_zh_combo = |row_ids: &[usize], out_cuts: &mut Vec<Cut>| {
        acc_stamp = acc_stamp.wrapping_add(1);
        if acc_stamp == 0 {
            acc_mark.fill(0);
            acc_stamp = 1;
        }
        acc_idx.clear();
        let mut sum_rhs = 0i64;
        for &rid in row_ids {
            let row = &zh_rows[rid];
            sum_rhs = sum_rhs.saturating_add(row.rhs);
            for (&c, &a) in row.cols.iter().zip(row.coeffs.iter()) {
                if acc_mark[c] == acc_stamp {
                    acc_vals[c] = acc_vals[c].saturating_add(a);
                } else {
                    acc_mark[c] = acc_stamp;
                    acc_vals[c] = a;
                    acc_idx.push(c);
                }
            }
        }
        if sum_rhs.abs() > 1_000_000_000 {
            return;
        }

        let mut shifted_rhs = sum_rhs;
        for &c in &acc_idx {
            let a = acc_vals[c];
            if a == 0 {
                continue;
            }
            let Some((_, b_int, _)) = best_bound[c] else {
                return;
            };
            shifted_rhs = shifted_rhs.saturating_sub(a.saturating_mul(b_int));
        }
        if shifted_rhs.rem_euclid(2) == 0 {
            return;
        }

        let mut rhs_x = shifted_rhs.div_euclid(2) as f64;
        cut_stamp = cut_stamp.wrapping_add(1);
        if cut_stamp == 0 {
            cut_mark.fill(0);
            cut_stamp = 1;
        }
        cut_idx.clear();

        for &c in &acc_idx {
            let a = acc_vals[c];
            if a == 0 {
                continue;
            }
            let Some((use_ub, b_int, _)) = best_bound[c] else {
                return;
            };
            let coeff = if use_ub {
                -(-a).div_euclid(2)
            } else {
                a.div_euclid(2)
            };
            rhs_x += (coeff as f64) * (b_int as f64);
            if coeff != 0 {
                add_dense_entry(
                    c,
                    coeff as f64,
                    &mut cut_dense,
                    &mut cut_mark,
                    cut_stamp,
                    &mut cut_idx,
                );
            }
        }

        if let Some(cut) =
            finalize_and_filter_cut(lp, primal, &cut_idx, &cut_dense, rhs_x, max_cut_nnz)
        {
            out_cuts.push(cut);
        }
    };

    // 1. Single-row {0, 1/2} cuts.
    for (rid, row) in zh_rows.iter().enumerate() {
        if !row.shifted_rhs_odd {
            continue;
        }
        let odd_dist: f64 = row
            .odd_cols
            .iter()
            .filter_map(|&c| best_bound[c].map(|(_, _, d)| d))
            .sum();
        if row.slack + odd_dist < 0.98 {
            emit_zh_combo(&[rid], out);
        }
    }

    // 2. Two-row {0, 1/2} cuts sharing a fractional odd column.
    let mut col_to_odd_rows: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (rid, row) in zh_rows.iter().enumerate() {
        for &c in &row.odd_cols {
            if let Some((_, _, d)) = best_bound[c]
                && d > 1e-3
                && col_to_odd_rows[c].len() < 16
            {
                col_to_odd_rows[c].push(rid);
            }
        }
    }

    let mut pairs_checked = 0usize;
    for rows_for_col in &col_to_odd_rows {
        if rows_for_col.len() < 2 {
            continue;
        }
        for i in 0..rows_for_col.len() {
            let r1 = rows_for_col[i];
            for &r2 in &rows_for_col[i + 1..] {
                if zh_rows[r1].shifted_rhs_odd == zh_rows[r2].shifted_rhs_odd {
                    continue;
                }
                if zh_rows[r1].slack + zh_rows[r2].slack >= 0.95 {
                    continue;
                }
                emit_zh_combo(&[r1, r2], out);
                pairs_checked += 1;
                if pairs_checked >= 600 {
                    break;
                }
            }
            if pairs_checked >= 600 {
                break;
            }
        }
        if pairs_checked >= 600 {
            break;
        }
    }

    // 3. Multi-row GF(2) elimination on near-tight integer rows (deduplicating `<=`/`>=` of equalities).
    let tight_ids: Vec<usize> = zh_rows
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            if r.slack > 1e-4 || r.odd_cols.is_empty() {
                return false;
            }
            // For equality rows, keep only the non-negated side in GF(2) so identical mod-2 rows aren't duplicated.
            let is_eq = lp.row_lhs[r.orig_row].is_finite()
                && lp.row_rhs[r.orig_row].is_finite()
                && (lp.row_rhs[r.orig_row] - lp.row_lhs[r.orig_row]).abs() <= 1e-9;
            !(is_eq && r.is_negated)
        })
        .map(|(id, _)| id)
        .take(200)
        .collect();
    if tight_ids.len() >= 3 {
        let mut frac_cols: Vec<(usize, f64)> = Vec::new();
        let mut col_seen = vec![false; n];
        for &rid in &tight_ids {
            for &c in &zh_rows[rid].odd_cols {
                if !col_seen[c]
                    && let Some((_, _, d)) = best_bound[c]
                    && d > 0.05
                {
                    col_seen[c] = true;
                    frac_cols.push((c, d));
                }
            }
        }
        frac_cols.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        frac_cols.truncate(128);

        if !frac_cols.is_empty() {
            let mut col_to_bit = vec![usize::MAX; n];
            for (bit, &(c, _)) in frac_cols.iter().enumerate() {
                col_to_bit[c] = bit;
            }

            let mut basis_rows: Vec<(u64, u64, bool, Vec<usize>)> =
                Vec::with_capacity(tight_ids.len());
            for &rid in &tight_ids {
                let mut lo = 0u64;
                let mut hi = 0u64;
                for &c in &zh_rows[rid].odd_cols {
                    let b = col_to_bit[c];
                    if b < 64 {
                        lo ^= 1u64 << b;
                    } else if b < 128 {
                        hi ^= 1u64 << (b - 64);
                    }
                }
                basis_rows.push((lo, hi, zh_rows[rid].shifted_rhs_odd, vec![rid]));
            }

            let mut pivot_row = 0usize;
            for bit in 0..frac_cols.len() {
                let mask_lo = if bit < 64 { 1u64 << bit } else { 0 };
                let mask_hi = if bit >= 64 { 1u64 << (bit - 64) } else { 0 };
                let found = (pivot_row..basis_rows.len()).find(|&r| {
                    (basis_rows[r].0 & mask_lo) != 0 || (basis_rows[r].1 & mask_hi) != 0
                });
                let Some(p) = found else {
                    continue;
                };
                basis_rows.swap(pivot_row, p);
                let (p_lo, p_hi, p_par, p_src) = basis_rows[pivot_row].clone();

                for (r, row) in basis_rows.iter_mut().enumerate() {
                    if r == pivot_row {
                        continue;
                    }
                    if (row.0 & mask_lo) != 0 || (row.1 & mask_hi) != 0 {
                        if row.3.len() + p_src.len() > 8 {
                            continue;
                        }
                        row.0 ^= p_lo;
                        row.1 ^= p_hi;
                        row.2 ^= p_par;
                        for &s in &p_src {
                            if let Some(pos) = row.3.iter().position(|&x| x == s) {
                                row.3.swap_remove(pos);
                            } else {
                                row.3.push(s);
                            }
                        }
                    }
                }
                pivot_row += 1;
            }

            let mut gf2_emitted = 0usize;
            for &(lo, hi, odd_rhs, ref src) in &basis_rows {
                if lo == 0 && hi == 0 && odd_rhs && src.len() >= 2 && src.len() <= 8 {
                    emit_zh_combo(src, out);
                    gf2_emitted += 1;
                    if gf2_emitted >= 40 {
                        break;
                    }
                }
            }
        }
    }
}

/// Safely drops tiny coefficients (relaxing RHS using variable bounds), normalizes the cut,
/// checks conditioning, sparsity, and efficacy, and returns `Some(Cut)` if valid and useful.
fn finalize_and_filter_cut(
    lp: &LpProblem,
    primal: &[f64],
    indices: &[usize],
    dense_vals: &[f64],
    raw_rhs: f64,
    max_cut_nnz: usize,
) -> Option<Cut> {
    if !raw_rhs.is_finite() {
        return None;
    }

    let mut cols = Vec::with_capacity(indices.len());
    let mut vals = Vec::with_capacity(indices.len());
    let mut rhs = raw_rhs;
    let mut max_abs = 0.0_f64;

    for &c in indices {
        let v = dense_vals[c];
        if !v.is_finite() {
            return None;
        }
        if v.abs() <= DROP_COEFF_TOL {
            if v > 0.0 {
                if lp.col_lb[c].is_finite() {
                    rhs -= v * lp.col_lb[c];
                } else {
                    cols.push(c);
                    vals.push(v);
                    max_abs = max_abs.max(v.abs());
                }
            } else if v < 0.0 {
                if lp.col_ub[c].is_finite() {
                    rhs -= v * lp.col_ub[c];
                } else {
                    cols.push(c);
                    vals.push(v);
                    max_abs = max_abs.max(v.abs());
                }
            }
            continue;
        }
        cols.push(c);
        vals.push(v);
        max_abs = max_abs.max(v.abs());
    }

    if cols.is_empty() || cols.len() > max_cut_nnz || max_abs <= 1e-12 || !rhs.is_finite() {
        return None;
    }

    let inv_scale = 1.0 / max_abs;
    rhs *= inv_scale;
    let mut min_abs = f64::INFINITY;
    let mut norm_sq = 0.0_f64;
    let mut lhs_lp = 0.0_f64;

    for (k, v) in vals.iter_mut().enumerate() {
        *v *= inv_scale;
        let a = v.abs();
        min_abs = min_abs.min(a);
        norm_sq += *v * *v;
        lhs_lp += *v * primal[cols[k]];
    }

    if min_abs <= 0.0 || (1.0 / min_abs) > MAX_DYN_RANGE || rhs.abs() > 1e8 {
        return None;
    }

    rhs += RHS_SAFETY_EPS * (1.0 + rhs.abs());

    let norm = norm_sq.sqrt();
    if norm <= 1e-12 {
        return None;
    }
    let viol = lhs_lp - rhs;
    let efficacy = viol / norm;
    if efficacy < MIN_EFFICACY {
        return None;
    }

    Some(Cut {
        cols,
        vals,
        rhs,
        efficacy,
        norm,
    })
}

/// Selects up to `limit` mutually orthogonal cuts in `O(selected * cut_nnz)` using `cos_work`.
fn select_orthogonal_cuts(pool: &[Cut], limit: usize, cos_work: &mut [f64]) -> Vec<Cut> {
    let mut selected: Vec<Cut> = Vec::with_capacity(limit.min(pool.len()));
    for cand in pool {
        if selected.len() >= limit {
            break;
        }
        // Scatter candidate into dense workspace.
        for (&c, &v) in cand.cols.iter().zip(cand.vals.iter()) {
            cos_work[c] = v;
        }
        let mut parallel = false;
        for prev in &selected {
            let mut dot = 0.0_f64;
            for (&c, &v) in prev.cols.iter().zip(prev.vals.iter()) {
                dot += cos_work[c] * v;
            }
            let cos = (dot / (cand.norm * prev.norm).max(1e-15)).abs();
            if cos > MAX_COSINE_SIM {
                parallel = true;
                break;
            }
        }
        // Zero only touched entries.
        for &c in &cand.cols {
            cos_work[c] = 0.0;
        }
        if !parallel {
            selected.push(cand.clone());
        }
    }
    selected
}

/// Detects rows whose slack `s_i = sum_j a_ij x_j` is guaranteed to be integer-valued.
fn detect_integer_slack_rows(lp: &LpProblem, is_int: &[bool]) -> Vec<bool> {
    let mut res = vec![false; lp.num_rows];
    for (r, flag) in res.iter_mut().enumerate() {
        let mut all_int = true;
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            let c = lp.row_cols[pos];
            let a = lp.row_vals[pos];
            if !is_int[c] || (a - a.round()).abs() > 1e-9 {
                all_int = false;
                break;
            }
        }
        *flag = all_int;
    }
    res
}

/// Detects simple Variable Upper Bounds `y <= coeff * z + const_ub` (`coeff > 0`, `z` binary)
/// from 2-variable `<=` or `>=` rows in `lp`.
fn detect_vubs(reduced: &MipProblem, lp: &LpProblem) -> Vec<Option<VubInfo>> {
    let mut vubs: Vec<Option<VubInfo>> = vec![None; lp.num_cols];

    for r in 0..lp.num_rows {
        let start = lp.row_starts[r];
        let end = lp.row_starts[r + 1];
        if end - start != 2 {
            continue;
        }
        let c0 = lp.row_cols[start];
        let a0 = lp.row_vals[start];
        let c1 = lp.row_cols[start + 1];
        let a1 = lp.row_vals[start + 1];

        let mut try_pair = |cont: usize, a_cont: f64, bin: usize, a_bin: f64, rhs: f64| {
            if reduced.vars[cont].var_type != VarType::Continuous
                || reduced.vars[bin].var_type != VarType::Binary
            {
                return;
            }
            if a_cont > 1e-9 && a_bin < -1e-9 {
                let coeff = -a_bin / a_cont;
                let const_ub = rhs / a_cont;
                if coeff.is_finite() && coeff > 1e-9 && const_ub.abs() <= 1e9 {
                    let replace = match vubs[cont] {
                        None => true,
                        Some(prev) => coeff < prev.coeff,
                    };
                    if replace {
                        vubs[cont] = Some(VubInfo {
                            bin_col: bin,
                            coeff,
                            const_ub,
                        });
                    }
                }
            }
        };

        if lp.row_rhs[r].is_finite() {
            try_pair(c0, a0, c1, a1, lp.row_rhs[r]);
            try_pair(c1, a1, c0, a0, lp.row_rhs[r]);
        }
        if lp.row_lhs[r].is_finite() {
            try_pair(c0, -a0, c1, -a1, -lp.row_lhs[r]);
            try_pair(c1, -a1, c0, -a0, -lp.row_lhs[r]);
        }
    }

    vubs
}

fn add_dense_entry(
    col: usize,
    val: f64,
    dense: &mut [f64],
    mark: &mut [u32],
    stamp: u32,
    idx: &mut Vec<usize>,
) {
    if mark[col] == stamp {
        dense[col] += val;
    } else {
        mark[col] = stamp;
        dense[col] = val;
        idx.push(col);
    }
}

fn var_lb(lp: &LpProblem, v: usize) -> f64 {
    if v < lp.num_cols {
        lp.col_lb[v]
    } else {
        lp.row_lhs[v - lp.num_cols]
    }
}

fn var_ub(lp: &LpProblem, v: usize) -> f64 {
    if v < lp.num_cols {
        lp.col_ub[v]
    } else {
        lp.row_rhs[v - lp.num_cols]
    }
}

fn eval_min_obj(lp: &LpProblem, primal: &[f64]) -> f64 {
    let mut sum = lp.min_obj_offset;
    for (&c, &x) in lp.obj.iter().zip(primal.iter()) {
        sum += c * x;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::solve_lp;
    use crate::presolve::presolve_mip;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, Variable};

    #[test]
    fn gmi_cuts_tighten_fractional_root_lp_and_pass_paranoia() {
        let prob = MipProblem::new(
            "gmi_tiny".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
                Variable {
                    name: "x2".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 3.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![2.0, 2.0, 2.0],
            }],
        );

        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0], 1e-6);
        let pre = presolve_mip(&prob, Some(&dbg));
        let mut lp = LpProblem::from_mip(&pre.reduced, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        assert!((sol0.obj_value - (-1.5)).abs() < 1e-9);

        let mut basis = sol0.basis;
        let mut iters = 0u64;
        let added = run_root_cut_loop(
            &pre.reduced,
            &pre.map,
            &mut lp,
            &mut basis,
            &sol0.primal,
            Some(&dbg),
            &CutConfig::default(),
            &mut iters,
        );
        assert!(added >= 1);

        let sol1 = solve_lp_with_basis(&lp, &basis, &LpConfig::default());
        assert_eq!(sol1.status, LpStatus::Optimal);
        assert!((sol1.obj_value - (-1.0)).abs() < 1e-7);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn vub_cmir_tightens_fixed_charge_relaxation_and_passes_paranoia() {
        let prob = MipProblem::new(
            "vub_cmir".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "z0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 10.0,
                },
                Variable {
                    name: "z1".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 10.0,
                },
                Variable {
                    name: "z2".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 10.0,
                },
                Variable {
                    name: "y0".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 4.0,
                    obj: 1.0,
                },
                Variable {
                    name: "y1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 4.0,
                    obj: 1.0,
                },
                Variable {
                    name: "y2".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 4.0,
                    obj: 1.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "demand".to_string(),
                    sense: RowSense::Ge,
                    lhs: 5.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(3), ColIdx(4), ColIdx(5)],
                    vals: vec![1.0, 1.0, 1.0],
                },
                ConstraintRow {
                    name: "vub0".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(3), ColIdx(0)],
                    vals: vec![1.0, -4.0],
                },
                ConstraintRow {
                    name: "vub1".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(4), ColIdx(1)],
                    vals: vec![1.0, -4.0],
                },
                ConstraintRow {
                    name: "vub2".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(5), ColIdx(2)],
                    vals: vec![1.0, -4.0],
                },
            ],
        );

        let dbg = DebugSolution::new(vec![1.0, 1.0, 0.0, 4.0, 1.0, 0.0], 1e-6);
        let pre = presolve_mip(&prob, Some(&dbg));
        let mut lp = LpProblem::from_mip(&pre.reduced, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        assert!((sol0.obj_value - 17.5).abs() < 1e-7);

        let mut basis = sol0.basis;
        let mut iters = 0u64;
        let added = run_root_cut_loop(
            &pre.reduced,
            &pre.map,
            &mut lp,
            &mut basis,
            &sol0.primal,
            Some(&dbg),
            &CutConfig::default(),
            &mut iters,
        );
        assert!(added >= 1);

        let sol1 = solve_lp_with_basis(&lp, &basis, &LpConfig::default());
        assert_eq!(sol1.status, LpStatus::Optimal);
        assert!(
            sol1.obj_value >= 24.99,
            "expected VUB c-MIR to jump bound from 17.5 to 25.0, got {}",
            sol1.obj_value
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn knapsack_cover_and_zero_half_cuts_tighten_and_pass_paranoia() {
        let prob = MipProblem::new(
            "knap_zh".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
                Variable {
                    name: "x2".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
                Variable {
                    name: "x3".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
            ],
            vec![ConstraintRow {
                name: "k0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 5.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                vals: vec![3.0, 3.0, 3.0, 3.0],
            }],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0, 0.0], 1e-6);
        let pre = presolve_mip(&prob, Some(&dbg));
        let lp = LpProblem::from_mip(&pre.reduced, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert!((sol0.obj_value - (-5.0 / 3.0)).abs() < 1e-7);

        let is_bin = vec![true; lp.num_cols];
        let mut kc_pool = Vec::new();
        separate_knapsack_cover_cuts(&lp, &sol0.primal, &is_bin, lp.num_rows, 50, &mut kc_pool);
        assert!(!kc_pool.is_empty(), "expected lifted knapsack cover cut");
        for cut in &kc_pool {
            let orig_cols: Vec<ColIdx> = cut
                .cols
                .iter()
                .map(|&c| ColIdx(pre.map.reduced_to_orig[c] as u32))
                .collect();
            dbg.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_knapsack_cover");
        }

        // 3-cycle odd hole: x0+x1 <= 1, x1+x2 <= 1, x0+x2 <= 1 -> GF(2) zero-half cut x0+x1+x2 <= 1.
        let odd_hole = MipProblem::new(
            "odd_hole".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
                Variable {
                    name: "x2".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "e01".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "e12".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "e02".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(2)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        let dbg2 = DebugSolution::new(vec![1.0, 0.0, 0.0], 1e-6);
        let lp2 = LpProblem::from_mip(&odd_hole, None, None);
        let sol2 = solve_lp(&lp2, &LpConfig::default());
        assert!((sol2.obj_value - (-1.5)).abs() < 1e-7);

        let is_int = vec![true; 3];
        let row_int = detect_integer_slack_rows(&lp2, &is_int);
        let mut zh_pool = Vec::new();
        separate_zero_half_cuts(
            &lp2,
            &sol2.primal,
            &is_int,
            &row_int,
            lp2.num_rows,
            50,
            &mut zh_pool,
        );
        assert!(!zh_pool.is_empty(), "expected GF(2) zero-half odd-hole cut");
        for cut in &zh_pool {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            dbg2.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_zero_half");
        }
    }
}

//! Independently checkable exact rational Lagrangian price bounds over complete block tables.

use crate::presolve::block_proj::CompleteBlockTable;
use crate::problem::{MipProblem, RowSense};
use crate::reformulate::lattice::{detect_exact_obj_lattice, from_min_val, to_min_val};
use crate::reformulate::rational::Rat128;
use std::collections::BTreeMap;

/// Independently verified exact rational dual bound derived from complete block tables and row prices.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckedPriceBound {
    pub exact_min_bound: Rat128,
    pub safe_min_f64: f64,
    pub lattice_min_f64: f64,
    pub safe_orig_f64: f64,
    pub prices_used: Vec<(usize, Rat128)>,
}

fn clamp_price_for_row(y: Rat128, sense: RowSense, lhs: f64, rhs: f64) -> Rat128 {
    if sense == RowSense::Free {
        return Rat128::ZERO;
    }
    match (lhs.is_finite(), rhs.is_finite()) {
        (false, false) => Rat128::ZERO,
        (false, true) => {
            if y.is_positive() {
                Rat128::ZERO
            } else {
                y
            }
        }
        (true, false) => {
            if y.is_negative() {
                Rat128::ZERO
            } else {
                y
            }
        }
        (true, true) => y,
    }
}

fn validate_blocks_and_owners(
    num_vars: usize,
    complete_blocks: &[CompleteBlockTable],
) -> Option<Vec<Option<usize>>> {
    let mut col_owner = vec![None; num_vars];
    for (b_idx, blk) in complete_blocks.iter().enumerate() {
        if blk.block_cols.is_empty() || blk.configs.is_empty() {
            return None;
        }
        for &c in &blk.block_cols {
            if c >= num_vars || col_owner[c].is_some() {
                return None;
            }
            col_owner[c] = Some(b_idx);
        }
    }
    Some(col_owner)
}

fn row_is_allowed_for_blocks(
    problem: &MipProblem,
    r: usize,
    col_owner: &[Option<usize>],
    complete_blocks: &[CompleteBlockTable],
) -> bool {
    let row = &problem.rows[r];
    if row.cols.len() != row.vals.len() {
        return false;
    }
    for (&c, &a) in row.cols.iter().zip(row.vals.iter()) {
        if a == 0.0 {
            continue;
        }
        let j = c.as_usize();
        if j >= col_owner.len() {
            return false;
        }
        if let Some(b_idx) = col_owner[j]
            && complete_blocks[b_idx].ext_rows.binary_search(&r).is_err()
        {
            return false;
        }
    }
    true
}

fn build_valid_prices(
    problem: &MipProblem,
    complete_blocks: &[CompleteBlockTable],
    col_owner: &[Option<usize>],
    proposed_row_prices: &[(usize, f64)],
    max_den: i128,
) -> Option<Vec<(usize, Rat128)>> {
    if max_den <= 0 {
        return None;
    }
    let mut summed: BTreeMap<usize, f64> = BTreeMap::new();
    for &(r, y) in proposed_row_prices {
        if !y.is_finite() {
            return None;
        }
        if r >= problem.num_rows() {
            return None;
        }
        *summed.entry(r).or_insert(0.0) += y;
    }
    let mut prices_used = Vec::new();
    for (r, raw_y) in summed {
        if !raw_y.is_finite() {
            return None;
        }
        if raw_y == 0.0 || !row_is_allowed_for_blocks(problem, r, col_owner, complete_blocks) {
            continue;
        }
        let rat_y = Rat128::rationalize_f64(raw_y, max_den)?;
        let row = &problem.rows[r];
        let valid_y = clamp_price_for_row(rat_y, row.sense, row.lhs, row.rhs);
        if !valid_y.is_zero() {
            prices_used.push((r, valid_y));
        }
    }
    Some(prices_used)
}

/// Evaluates an independently checkable exact rational Lagrangian lower bound on `problem`
/// given complete block tables and proposed linking-row dual prices.
///
/// Statically accepts ONLY `&[CompleteBlockTable]` so incomplete block pools can never certify
/// a bound. Returns `None` on invalid blocks, non-rational active coefficients/bounds, unbounded
/// nonzero reduced cost on any unprojected variable, or 128-bit rational overflow.
#[must_use]
pub fn compute_checked_price_bound(
    problem: &MipProblem,
    complete_blocks: &[CompleteBlockTable],
    proposed_row_prices: &[(usize, f64)],
    max_den: i128,
) -> Option<CheckedPriceBound> {
    let n = problem.num_vars();
    let cfg_work: usize = complete_blocks.iter().map(|b| b.configs.len()).sum();
    crate::work::add((n + proposed_row_prices.len() + cfg_work).max(1) as u64);
    let col_owner = validate_blocks_and_owners(n, complete_blocks)?;
    let prices_used = build_valid_prices(
        problem,
        complete_blocks,
        &col_owner,
        proposed_row_prices,
        max_den,
    )?;

    let mut bound = Rat128::from_f64_exact(to_min_val(problem.obj_sense, problem.obj_offset))?;
    let mut price_map: BTreeMap<usize, Rat128> = BTreeMap::new();
    let mut unproj_row_dot: BTreeMap<usize, Rat128> = BTreeMap::new();

    for &(r, y) in &prices_used {
        price_map.insert(r, y);
        let row = &problem.rows[r];
        let active_rhs = if y.is_positive() { row.lhs } else { row.rhs };
        if !active_rhs.is_finite() {
            return None;
        }
        let b_rat = Rat128::from_f64_exact(active_rhs)?;
        bound = bound.checked_add(y.checked_mul(b_rat)?)?;

        for (&c, &a) in row.cols.iter().zip(row.vals.iter()) {
            if a == 0.0 {
                continue;
            }
            let j = c.as_usize();
            if col_owner[j].is_none() {
                let a_rat = Rat128::from_f64_exact(a)?;
                let term = a_rat.checked_mul(y)?;
                let entry = unproj_row_dot.entry(j).or_insert(Rat128::ZERO);
                *entry = entry.checked_add(term)?;
            }
        }
    }

    for blk in complete_blocks {
        let mut best_blk: Option<Rat128> = None;
        for cfg in &blk.configs {
            let mut val = cfg.min_cost;
            for &(ext_r, coeff) in &cfg.ext_contrib {
                if let Some(&y) = price_map.get(&ext_r) {
                    val = val.checked_sub(y.checked_mul(coeff)?)?;
                }
            }
            best_blk = Some(match best_blk {
                None => val,
                Some(prev) => prev.min(val),
            });
        }
        bound = bound.checked_add(best_blk?)?;
    }

    for (j, var) in problem.vars.iter().enumerate() {
        if col_owner[j].is_some() {
            continue;
        }
        let c_min = Rat128::from_f64_exact(to_min_val(problem.obj_sense, var.obj))?;
        let dot = unproj_row_dot.get(&j).copied().unwrap_or(Rat128::ZERO);
        let rc = c_min.checked_sub(dot)?;
        if rc.is_positive() {
            if !var.lb.is_finite() {
                return None;
            }
            let lb_rat = Rat128::from_f64_exact(var.lb)?;
            bound = bound.checked_add(rc.checked_mul(lb_rat)?)?;
        } else if rc.is_negative() {
            if !var.ub.is_finite() {
                return None;
            }
            let ub_rat = Rat128::from_f64_exact(var.ub)?;
            bound = bound.checked_add(rc.checked_mul(ub_rat)?)?;
        }
    }

    let safe_min_f64 = bound.to_f64_down();
    let lattice_min_f64 = detect_exact_obj_lattice(problem)
        .and_then(|lat| {
            let step = Rat128::from_f64_exact(lat.step)?;
            let offset = Rat128::from_f64_exact(lat.offset)?;
            let ceil_r = bound.ceil_to_lattice(step, offset)?;
            Some(ceil_r.to_f64_down().max(safe_min_f64))
        })
        .unwrap_or(safe_min_f64);
    let safe_orig_f64 = from_min_val(problem.obj_sense, lattice_min_f64);

    Some(CheckedPriceBound {
        exact_min_bound: bound,
        safe_min_f64,
        lattice_min_f64,
        safe_orig_f64,
        prices_used,
    })
}

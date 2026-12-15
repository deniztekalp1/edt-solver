//! FBBT, redundant row detection, binary coefficient tightening, dual locking, and parallel rows.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::state::{PassResult, PresolveState, compute_row_activity, implied_var_bounds};
use crate::presolve::substitutions::is_exact_int_row_pivot;
use crate::presolve::{BOUND_TOL, FEAS_TOL};
use crate::problem::{ObjSense, VarType};

/// Runs Pass A (FBBT + redundancy) and Pass B (binary coefficient tightening) over all active rows.
pub(super) fn run_fbbt_and_coeff_tightening(
    st: &mut PresolveState<'_>,
    budget: Budget,
) -> PassResult {
    let mut changed = false;
    let cur_m = st.active_rows.len();

    for i in 0..cur_m {
        if i.is_multiple_of(1024) && budget.is_time_exceeded() {
            break;
        }
        if !st.active_rows[i] {
            continue;
        }
        let act = compute_row_activity(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub);

        if (act.inf_min == 0 && act.fin_min > st.row_rhs[i] + FEAS_TOL)
            || (act.inf_max == 0 && act.fin_max < st.row_lhs[i] - FEAS_TOL)
        {
            return PassResult::Infeasible;
        }

        let lb_red =
            !st.row_lhs[i].is_finite() || (act.inf_min == 0 && act.fin_min >= st.row_lhs[i] - 1e-7);
        let ub_red =
            !st.row_rhs[i].is_finite() || (act.inf_max == 0 && act.fin_max <= st.row_rhs[i] + 1e-7);
        if lb_red && ub_red {
            st.active_rows[i] = false;
            st.stats.rows_removed += 1;
            changed = true;
            continue;
        }
        let is_strict_ranged = st.row_lhs[i].is_finite()
            && st.row_rhs[i].is_finite()
            && st.row_rhs[i] - st.row_lhs[i] > 1e-9;
        if is_strict_ranged {
            if lb_red {
                st.row_lhs[i] = f64::NEG_INFINITY;
                changed = true;
            } else if ub_red {
                st.row_rhs[i] = f64::INFINITY;
                changed = true;
            }
        }

        let lhs = st.row_lhs[i];
        let rhs = st.row_rhs[i];
        for idx in 0..st.row_cols[i].len() {
            let j = st.row_cols[i][idx];
            let a = st.row_vals[i][idx];
            if a.abs() <= 1e-9 {
                continue;
            }
            if let Some((eff_l, eff_u)) =
                implied_var_bounds(st.var_types[j], act, lhs, rhs, a, st.lb[j], st.ub[j])
            {
                if eff_l > eff_u + BOUND_TOL {
                    return PassResult::Infeasible;
                }
                if let Some(dbg) = st.debug_sol {
                    dbg.check_var_bound(ColIdx(j as u32), eff_l, eff_u, "presolve_fbbt");
                }
                st.lb[j] = eff_l;
                st.ub[j] = eff_u;
                st.stats.bounds_tightened += 1;
                changed = true;
            }
        }

        if tighten_binary_row_coeffs(st, i) {
            changed = true;
        }
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn tighten_binary_row_coeffs(st: &mut PresolveState<'_>, i: usize) -> bool {
    if !st.row_lhs[i].is_finite() && st.row_rhs[i].is_finite() {
        let act2 = compute_row_activity(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub);
        if act2.inf_max != 0 {
            return false;
        }
        let mut row_changed = false;
        let mut cur_max = act2.fin_max;
        let mut cur_rhs = st.row_rhs[i];
        for idx in 0..st.row_cols[i].len() {
            let j = st.row_cols[i][idx];
            if st.var_types[j] != VarType::Binary || (st.ub[j] - st.lb[j]).abs() < 0.5 {
                continue;
            }
            let a = st.row_vals[i][idx];
            if a > 1e-7 {
                let slack = cur_rhs - (cur_max - a);
                if slack > 1e-6 * (1.0 + cur_rhs.abs()) && slack < a - 1e-9 {
                    st.row_vals[i][idx] = a - slack;
                    cur_rhs -= slack;
                    cur_max -= slack;
                    st.stats.coeffs_tightened += 1;
                    row_changed = true;
                }
            } else if a < -1e-7 {
                let slack = cur_rhs - (cur_max + a);
                if slack > 1e-6 * (1.0 + cur_rhs.abs()) && slack < (-a) - 1e-9 {
                    st.row_vals[i][idx] = a + slack;
                    st.stats.coeffs_tightened += 1;
                    row_changed = true;
                }
            }
        }
        if row_changed {
            st.row_rhs[i] = cur_rhs;
            st.check_row_paranoia(
                i,
                "presolve_coeff_tightening_le",
                "presolve_coeff_tightening_ge",
            );
        }
        return row_changed;
    }

    if st.row_lhs[i].is_finite() && !st.row_rhs[i].is_finite() {
        let act2 = compute_row_activity(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub);
        if act2.inf_min != 0 {
            return false;
        }
        let mut row_changed = false;
        let mut cur_min = act2.fin_min;
        let mut cur_lhs = st.row_lhs[i];
        for idx in 0..st.row_cols[i].len() {
            let j = st.row_cols[i][idx];
            if st.var_types[j] != VarType::Binary || (st.ub[j] - st.lb[j]).abs() < 0.5 {
                continue;
            }
            let a = st.row_vals[i][idx];
            if a > 1e-7 {
                let slack = (cur_min + a) - cur_lhs;
                if slack > 1e-6 * (1.0 + cur_lhs.abs()) && slack < a - 1e-9 {
                    st.row_vals[i][idx] = a - slack;
                    st.stats.coeffs_tightened += 1;
                    row_changed = true;
                }
            } else if a < -1e-7 {
                let slack = (cur_min - a) - cur_lhs;
                if slack > 1e-6 * (1.0 + cur_lhs.abs()) && slack < (-a) - 1e-9 {
                    st.row_vals[i][idx] = a + slack;
                    cur_lhs += slack;
                    cur_min += slack;
                    st.stats.coeffs_tightened += 1;
                    row_changed = true;
                }
            }
        }
        if row_changed {
            st.row_lhs[i] = cur_lhs;
            st.check_row_paranoia(
                i,
                "presolve_coeff_tightening_le",
                "presolve_coeff_tightening_ge",
            );
        }
        return row_changed;
    }
    false
}

struct VarLocks {
    down: Vec<u32>,
    up: Vec<u32>,
    down_row: Vec<u32>,
    up_row: Vec<u32>,
}

fn compute_var_locks(st: &PresolveState<'_>, budget: Budget) -> Option<VarLocks> {
    let n = st.num_vars();
    let mut down = vec![0u32; n];
    let mut up = vec![0u32; n];
    let mut down_row = vec![0u32; n];
    let mut up_row = vec![0u32; n];

    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return None;
        }
        if !st.active_rows[i] {
            continue;
        }
        let has_lhs = st.row_lhs[i].is_finite();
        let has_rhs = st.row_rhs[i].is_finite();
        let r_u32 = i as u32;
        for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
            if a > 1e-12 {
                if has_rhs {
                    up[j] += 1;
                    up_row[j] = r_u32;
                }
                if has_lhs {
                    down[j] += 1;
                    down_row[j] = r_u32;
                }
            } else if a < -1e-12 {
                if has_rhs {
                    down[j] += 1;
                    down_row[j] = r_u32;
                }
                if has_lhs {
                    up[j] += 1;
                    up_row[j] = r_u32;
                }
            }
        }
    }
    Some(VarLocks {
        down,
        up,
        down_row,
        up_row,
    })
}

/// Pass C: Dual-locking variable fixing for zero-lock variables with favorable or zero cost.
pub(super) fn apply_dual_locking(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let Some(locks) = compute_var_locks(st, budget) else {
        return false;
    };
    let n = st.num_vars();
    let obj_sign = match st.problem.obj_sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    };

    let allow_zero_cost = st.debug_sol.is_none();
    let mut changed = false;
    for j in 0..n {
        if st.substituted[j] || (st.ub[j] - st.lb[j]).abs() <= BOUND_TOL {
            continue;
        }
        let c_min = obj_sign * st.work_obj[j];
        let fix_lb = locks.down[j] == 0
            && st.lb[j].is_finite()
            && (c_min > 1e-9 || (allow_zero_cost && c_min >= 0.0));
        let fix_ub = !fix_lb
            && locks.up[j] == 0
            && st.ub[j].is_finite()
            && (c_min < -1e-9 || (allow_zero_cost && c_min <= 0.0));
        if fix_lb {
            if let Some(dbg) = st.debug_sol {
                dbg.check_var_bound(
                    ColIdx(j as u32),
                    st.lb[j],
                    st.lb[j],
                    "presolve_dual_lock_lb",
                );
            }
            st.ub[j] = st.lb[j];
            st.stats.bounds_tightened += 1;
            changed = true;
        } else if fix_ub {
            if let Some(dbg) = st.debug_sol {
                dbg.check_var_bound(
                    ColIdx(j as u32),
                    st.ub[j],
                    st.ub[j],
                    "presolve_dual_lock_ub",
                );
            }
            st.lb[j] = st.ub[j];
            st.stats.bounds_tightened += 1;
            changed = true;
        }
    }
    changed
}

/// Pass C2 (dual-valid): If `x_j` has a single up-lock (resp. down-lock) row `r` with
/// favorable/zero cost `c_min <= 0` (resp. `c_min >= 0`), `r` implies `x_j <= ub[j]` (resp.
/// `>= lb[j]`), pushing `x_j` to equality on `r` preserves integrality, and either `r` has 2
/// unfixed variables or `x_j` has total degree 2 (guaranteeing immediate elimination), then `r`
/// is tightened to an equality. Tightened rows in one pass have pairwise-disjoint supports.
pub(super) fn tighten_single_lock_rows_to_eq(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    if st.debug_sol.is_some() {
        return false;
    }
    let Some(locks) = compute_var_locks(st, budget) else {
        return false;
    };
    let n = st.num_vars();
    let obj_sign = match st.problem.obj_sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    };
    let mut col_dirty = vec![false; n];
    let mut changed = false;

    for j in 0..n {
        if col_dirty[j] || st.substituted[j] || st.is_fixed(j) {
            continue;
        }
        let c_min = obj_sign * st.work_obj[j];
        let (r, push_up, is_deg2) = if locks.up[j] == 1 && locks.down[j] >= 1 && c_min <= 1e-12 {
            (locks.up_row[j] as usize, true, locks.down[j] == 1)
        } else if locks.down[j] == 1 && locks.up[j] >= 1 && c_min >= -1e-12 {
            (locks.down_row[j] as usize, false, locks.up[j] == 1)
        } else {
            continue;
        };
        if !can_tighten_single_lock_row(st, r, j, push_up, is_deg2, &col_dirty) {
            continue;
        }
        if st.row_rhs[r].is_finite() {
            st.row_lhs[r] = st.row_rhs[r];
        } else {
            st.row_rhs[r] = st.row_lhs[r];
        }
        for &c in &st.row_cols[r] {
            col_dirty[c] = true;
        }
        changed = true;
    }
    changed
}

fn can_tighten_single_lock_row(
    st: &PresolveState<'_>,
    r: usize,
    j: usize,
    push_up: bool,
    is_deg2: bool,
    col_dirty: &[bool],
) -> bool {
    if !st.active_rows[r] || st.row_cols[r].len() < 2 || st.row_cols[r].len() > 256 {
        return false;
    }
    let has_lhs = st.row_lhs[r].is_finite();
    let has_rhs = st.row_rhs[r].is_finite();
    if has_lhs == has_rhs {
        return false;
    }
    let mut piv_pos = None;
    let mut piv_a = 0.0_f64;
    let mut unfixed = 0usize;
    for (p, (&c, &a)) in st.row_cols[r].iter().zip(st.row_vals[r].iter()).enumerate() {
        if col_dirty[c] {
            return false;
        }
        if a.abs() <= 1e-13 || st.substituted[c] || st.is_fixed(c) {
            continue;
        }
        unfixed += 1;
        if c == j {
            if piv_pos.is_some() {
                return false;
            }
            piv_pos = Some(p);
            piv_a = a;
        }
    }
    let Some(pos) = piv_pos else {
        return false;
    };
    if unfixed < 2 || (!is_deg2 && unfixed > 2) || piv_a.abs() < 1e-9 {
        return false;
    }
    let is_up_lock = (has_rhs && piv_a > 0.0) || (has_lhs && piv_a < 0.0);
    if is_up_lock != push_up {
        return false;
    }

    let act = compute_row_activity(&st.row_cols[r], &st.row_vals[r], &st.lb, &st.ub);
    let bound = if has_rhs {
        st.row_rhs[r]
    } else {
        st.row_lhs[r]
    };
    let bound_ok = if push_up {
        !st.ub[j].is_finite()
            || implied_row_bound(act, has_rhs, bound, piv_a, st.lb[j], st.ub[j])
                .is_some_and(|imp| imp <= st.ub[j] + 1e-9)
    } else {
        !st.lb[j].is_finite()
            || implied_row_bound(act, has_rhs, bound, piv_a, st.lb[j], st.ub[j])
                .is_some_and(|imp| imp >= st.lb[j] - 1e-9)
    };
    if !bound_ok {
        return false;
    }
    st.var_types[j] == VarType::Continuous || is_exact_int_row_pivot(st, r, pos, piv_a, bound)
}

fn implied_row_bound(
    act: crate::presolve::state::RowActivity,
    has_rhs: bool,
    bound: f64,
    piv_a: f64,
    lb: f64,
    ub: f64,
) -> Option<f64> {
    let w = if has_rhs {
        act.min_without(piv_a, lb, ub)?
    } else {
        act.max_without(piv_a, lb, ub)?
    };
    let imp = (bound - w) / piv_a;
    imp.is_finite().then_some(imp)
}

struct ParallelRowSig {
    shift: f64,
    first_a: f64,
    pairs: Vec<(usize, f64)>,
}

#[inline]
pub(super) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
pub(super) fn quantize_ratio_bits(ratio: f64) -> u64 {
    (ratio.clamp(-1e9, 1e9) * 1e5).round() as i64 as u64
}

/// Pass D: Detects and merges parallel/duplicate rows using zero-allocation `u64` hashing.
pub(super) fn merge_parallel_rows(st: &mut PresolveState<'_>, budget: Budget) -> PassResult {
    let mut buckets: Vec<(usize, u64, usize)> = Vec::new();
    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return PassResult::Unchanged;
        }
        if !st.active_rows[i] {
            continue;
        }
        if let Some((cnt, h)) = hash_row_for_parallel(st, i) {
            buckets.push((cnt, h, i));
        }
    }
    if buckets.len() < 2 {
        return PassResult::Unchanged;
    }
    buckets.sort_unstable();

    let mut changed = false;
    let mut start = 0usize;
    let mut processed = 0usize;
    while start < buckets.len() {
        if processed.is_multiple_of(1024) && budget.is_time_exceeded() {
            break;
        }
        let (cnt, h, _) = buckets[start];
        let mut end = start + 1;
        while end < buckets.len() && buckets[end].0 == cnt && buckets[end].1 == h {
            end += 1;
        }
        if end - start >= 2 {
            processed += end - start;
            match merge_parallel_row_bucket(st, &buckets[start..end]) {
                PassResult::Infeasible => return PassResult::Infeasible,
                PassResult::Changed => changed = true,
                PassResult::Unchanged => {}
            }
        }
        start = end;
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

const MAX_PARALLEL_ROW_LEN: usize = 16_384;

fn hash_row_for_parallel(st: &PresolveState<'_>, i: usize) -> Option<(usize, u64)> {
    let mut cnt = 0usize;
    let mut min_c = usize::MAX;
    let mut min_a = 0.0_f64;
    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a.abs() <= 1e-13 || st.substituted[j] || st.is_fixed(j) {
            continue;
        }
        cnt += 1;
        if cnt > MAX_PARALLEL_ROW_LEN {
            return None;
        }
        if j < min_c {
            min_c = j;
            min_a = a;
        }
    }
    if cnt < 2 || min_a.abs() <= 1e-12 {
        return None;
    }
    let mut h = 0u64;
    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a.abs() <= 1e-13 || st.substituted[j] || st.is_fixed(j) {
            continue;
        }
        let q = quantize_ratio_bits(a / min_a);
        let term = splitmix64((j as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ splitmix64(q));
        h = h.wrapping_add(term);
    }
    Some((cnt, h))
}

fn merge_parallel_row_bucket(
    st: &mut PresolveState<'_>,
    bucket: &[(usize, u64, usize)],
) -> PassResult {
    let mut reps: Vec<(usize, ParallelRowSig)> = Vec::new();
    let mut changed = false;

    for &(_, _, i) in bucket {
        if !st.active_rows[i] {
            continue;
        }
        let Some(sig) = extract_parallel_row_sig(st, i) else {
            continue;
        };
        let mut merged = false;
        for &(rep, ref rep_sig) in &reps {
            if !st.active_rows[rep] || rep_sig.pairs.len() != sig.pairs.len() {
                continue;
            }
            let scale = sig.first_a / rep_sig.first_a;
            if scale.abs() <= 1e-12 || !scale.is_finite() {
                continue;
            }
            let exact = rep_sig
                .pairs
                .iter()
                .zip(sig.pairs.iter())
                .all(|(&(rc, ra), &(c, a))| {
                    rc == c && (a - scale * ra).abs() <= 1e-10 * (1.0 + a.abs())
                });
            if !exact {
                continue;
            }
            let (mapped_l, mapped_r) = map_row_bounds(
                st.row_lhs[i],
                st.row_rhs[i],
                sig.shift,
                rep_sig.shift,
                scale,
            );
            st.row_lhs[rep] = st.row_lhs[rep].max(mapped_l);
            st.row_rhs[rep] = st.row_rhs[rep].min(mapped_r);
            if st.row_lhs[rep] > st.row_rhs[rep] + FEAS_TOL {
                return PassResult::Infeasible;
            }
            st.active_rows[i] = false;
            st.stats.rows_removed += 1;
            changed = true;
            merged = true;
            break;
        }
        if !merged {
            reps.push((i, sig));
        }
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn extract_parallel_row_sig(st: &PresolveState<'_>, i: usize) -> Option<ParallelRowSig> {
    let mut pairs = Vec::new();
    let mut shift = 0.0_f64;
    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        if st.is_fixed(j) {
            shift += a * f64::midpoint(st.lb[j], st.ub[j]);
        } else {
            pairs.push((j, a));
            if pairs.len() > MAX_PARALLEL_ROW_LEN {
                return None;
            }
        }
    }
    if pairs.len() < 2 {
        return None;
    }
    pairs.sort_by_key(|&(c, _)| c);
    let first_a = pairs[0].1;
    if first_a.abs() <= 1e-12 {
        return None;
    }
    Some(ParallelRowSig {
        shift,
        first_a,
        pairs,
    })
}

fn map_row_bounds(lhs: f64, rhs: f64, shift: f64, rep_shift: f64, scale: f64) -> (f64, f64) {
    let eff_l = if lhs.is_finite() {
        lhs - shift
    } else {
        f64::NEG_INFINITY
    };
    let eff_r = if rhs.is_finite() {
        rhs - shift
    } else {
        f64::INFINITY
    };
    let map = |v: f64, inf_val: f64| {
        if v.is_finite() {
            v / scale + rep_shift
        } else {
            inf_val
        }
    };
    if scale > 0.0 {
        (map(eff_l, f64::NEG_INFINITY), map(eff_r, f64::INFINITY))
    } else {
        (map(eff_r, f64::NEG_INFINITY), map(eff_l, f64::INFINITY))
    }
}

#[cfg(test)]
mod tests {
    use crate::index::ColIdx;
    use crate::presolve::{PresolveStatus, presolve_mip};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::solve::{SolveConfig, solve_mip};

    #[test]
    fn single_lock_row_tightening_eliminates_binary_and_avoids_cycle() {
        // Pattern 1 (neos859080): x0 in {0,1} (obj=0) has 1 up-lock (x0 + x1 <= 1)
        // and 1 down-lock (y - 10*x0 <= 0). Tightening x0 + x1 == 1 substitutes x0 = 1 - x1!
        let prob = MipProblem::new(
            "single_lock_bin".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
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
                    obj: 3.0,
                },
                Variable {
                    name: "y".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: -1.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "up".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "down".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(0), ColIdx(2)],
                    vals: vec![-10.0, 1.0],
                },
            ],
        );
        let pre = presolve_mip(&prob, None);
        assert!(
            pre.stats.vars_substituted >= 1,
            "single up-lock x0 must be substituted"
        );
        let out = solve_mip(&prob, &SolveConfig::default());
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - (-10.0)).abs() < 1e-6);

        // Pattern 2 (cycle safety): x0 - x1 <= 1 AND x1 - x0 <= 1 must NOT both tighten!
        let cycle = MipProblem::new(
            "single_lock_cycle".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 5.0,
                    obj: 0.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 5.0,
                    obj: 0.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "c0".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, -1.0],
                },
                ConstraintRow {
                    name: "c1".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![-1.0, 1.0],
                },
            ],
        );
        let pre_c = presolve_mip(&cycle, None);
        assert_ne!(pre_c.status, PresolveStatus::Infeasible);
        let out_c = solve_mip(&cycle, &SolveConfig::default());
        assert_eq!(out_c.stats.primal_bound, Some(0.0));
    }
}

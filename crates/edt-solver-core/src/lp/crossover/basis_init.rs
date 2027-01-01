use crate::lp::VarStatus;
use crate::lp::model::ScaledLpModel;

pub(super) const FIXED_TOL: f64 = 1e-12;
const MATCH_PIVOT_REL_TOL: f64 = 1e-3;

#[inline]
pub(super) fn is_fixed_bounds(lb: f64, ub: f64) -> bool {
    lb.is_finite() && ub.is_finite() && (ub - lb).abs() <= FIXED_TOL
}

#[inline]
pub(super) fn bound_dist(val: f64, lb: f64, ub: f64) -> f64 {
    let d_lo = if lb.is_finite() {
        (val - lb).max(0.0)
    } else {
        f64::INFINITY
    };
    let d_hi = if ub.is_finite() {
        (ub - val).max(0.0)
    } else {
        f64::INFINITY
    };
    d_lo.min(d_hi)
}

pub(super) fn dual_consistent_nonbasic_status(
    val: f64,
    lb: f64,
    ub: f64,
    rc: f64,
    dual_tol: f64,
) -> VarStatus {
    let l_fin = lb.is_finite();
    let u_fin = ub.is_finite();
    if l_fin && u_fin {
        if (ub - lb).abs() <= FIXED_TOL {
            VarStatus::FIXED
        } else if rc > dual_tol {
            VarStatus::AT_LOWER
        } else if rc < -dual_tol {
            VarStatus::AT_UPPER
        } else {
            let d_lo = (val - lb).abs();
            let d_hi = (ub - val).abs();
            if d_lo + 1e-8 < d_hi {
                VarStatus::AT_LOWER
            } else if d_hi + 1e-8 < d_lo || rc < 0.0 {
                VarStatus::AT_UPPER
            } else {
                VarStatus::AT_LOWER
            }
        }
    } else if l_fin {
        VarStatus::AT_LOWER
    } else if u_fin {
        VarStatus::AT_UPPER
    } else {
        VarStatus::ZERO
    }
}

pub(super) fn match_initial_basis_rows(
    model: &ScaledLpModel,
    x: &[f64],
    rc: &[f64],
) -> Vec<Option<usize>> {
    let n = model.num_cols();
    let m = model.num_rows();
    let lb = model.base_lb();
    let ub = model.base_ub();
    let max_c = model.base_max_abs_cost();
    let mut row_owner: Vec<Option<usize>> = vec![None; m];
    let mut assigned = 0usize;

    let rc_face_tol = 1e-5 * max_c;
    for (r, slot) in row_owner.iter_mut().enumerate() {
        let v = n + r;
        if !is_fixed_bounds(lb[v], ub[v])
            && bound_dist(x[v], lb[v], ub[v]) > 1e-6 * (1.0 + x[v].abs())
            && rc[v].abs() <= rc_face_tol
        {
            *slot = Some(v);
            assigned += 1;
        }
    }

    if assigned < m {
        let candidates = rank_scaled_candidates(model, x, rc, &row_owner);
        match_remaining_rows(model, &candidates, &mut row_owner, assigned);
    }
    row_owner
}

fn rank_scaled_candidates(
    model: &ScaledLpModel,
    x: &[f64],
    rc: &[f64],
    row_owner: &[Option<usize>],
) -> Vec<(usize, f64)> {
    let n = model.num_cols();
    let m = model.num_rows();
    let lb = model.base_lb();
    let ub = model.base_ub();
    let max_c = model.base_max_abs_cost();
    let mut candidates = Vec::with_capacity(n + m);

    for j in 0..n {
        if let Some(w) = score_scaled_var(x[j], lb[j], ub[j], rc[j], max_c) {
            candidates.push((j, w));
        }
    }
    for (r, slot) in row_owner.iter().enumerate() {
        if slot.is_some() {
            continue;
        }
        let v = n + r;
        if let Some(w) = score_scaled_var(x[v], lb[v], ub[v], rc[v], max_c) {
            candidates.push((v, w));
        }
    }
    candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    candidates
}

fn score_scaled_var(val: f64, lb: f64, ub: f64, rc: f64, max_c: f64) -> Option<f64> {
    let l_fin = lb.is_finite();
    let u_fin = ub.is_finite();
    if l_fin && u_fin && (ub - lb).abs() <= FIXED_TOL {
        return None;
    }
    if !l_fin && !u_fin {
        return Some(1e18);
    }
    let dist = bound_dist(val, lb, ub) / (1.0 + val.abs());
    let rc_mag = rc.abs() / max_c.max(1.0);
    Some((dist + 1e-12) / (rc_mag + 1e-12))
}

fn match_remaining_rows(
    model: &ScaledLpModel,
    candidates: &[(usize, f64)],
    row_owner: &mut [Option<usize>],
    mut assigned: usize,
) {
    let n = model.num_cols();
    let m = model.num_rows();
    let (row_max_a, col_max_a) = compute_scaled_matrix_scales(model);
    let mut visited = vec![0u32; m];
    let mut stamp = 0u32;

    for &(v, weight) in candidates {
        if assigned == m {
            break;
        }
        if v >= n {
            let r = v - n;
            if row_owner[r].is_none() {
                row_owner[r] = Some(v);
                assigned += 1;
            }
            continue;
        }
        if let Some(best_r) = find_best_free_row_scaled(model, v, row_owner, &row_max_a, &col_max_a)
        {
            row_owner[best_r] = Some(v);
            assigned += 1;
        } else if weight > 10.0 {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                visited.fill(0);
                stamp = 1;
            }
            let mut budget = 64usize;
            if augment_dfs_scaled(
                model,
                v,
                row_owner,
                &col_max_a,
                &mut visited,
                stamp,
                &mut budget,
            ) {
                assigned += 1;
            }
        }
    }
}

fn compute_scaled_matrix_scales(model: &ScaledLpModel) -> (Vec<f64>, Vec<f64>) {
    let row_starts = model.row_starts();
    let row_vals = model.row_vals();
    let mut row_max = vec![1e-12_f64; model.num_rows()];
    for (r, slot) in row_max.iter_mut().enumerate() {
        for &v in &row_vals[row_starts[r]..row_starts[r + 1]] {
            *slot = slot.max(v.abs());
        }
    }
    let col_starts = model.col_starts();
    let col_vals = model.col_vals();
    let mut col_max = vec![1e-12_f64; model.num_cols()];
    for (j, slot) in col_max.iter_mut().enumerate() {
        for &v in &col_vals[col_starts[j]..col_starts[j + 1]] {
            *slot = slot.max(v.abs());
        }
    }
    (row_max, col_max)
}

fn find_best_free_row_scaled(
    model: &ScaledLpModel,
    col: usize,
    row_owner: &[Option<usize>],
    row_max_a: &[f64],
    col_max_a: &[f64],
) -> Option<usize> {
    let min_piv = MATCH_PIVOT_REL_TOL * col_max_a[col];
    let col_starts = model.col_starts();
    let col_rows = model.col_rows();
    let col_vals = model.col_vals();
    let row_starts = model.row_starts();
    let mut best: Option<(usize, f64)> = None;
    for pos in col_starts[col]..col_starts[col + 1] {
        let r = col_rows[pos];
        if row_owner[r].is_some() {
            continue;
        }
        let a = col_vals[pos].abs();
        if a < min_piv {
            continue;
        }
        let deg = (row_starts[r + 1] - row_starts[r]).max(1) as f64;
        let score = (a / row_max_a[r]) / deg.sqrt();
        if best.is_none_or(|(br, bs)| score > bs || (score.to_bits() == bs.to_bits() && r < br)) {
            best = Some((r, score));
        }
    }
    best.map(|(r, _)| r)
}

fn augment_dfs_scaled(
    model: &ScaledLpModel,
    col: usize,
    row_owner: &mut [Option<usize>],
    col_max_a: &[f64],
    visited: &mut [u32],
    stamp: u32,
    budget: &mut usize,
) -> bool {
    if *budget == 0 {
        return false;
    }
    let min_piv = MATCH_PIVOT_REL_TOL * col_max_a[col];
    let col_starts = model.col_starts();
    let col_rows = model.col_rows();
    let col_vals = model.col_vals();
    let n = model.num_cols();
    for pos in col_starts[col]..col_starts[col + 1] {
        let r = col_rows[pos];
        if visited[r] == stamp || col_vals[pos].abs() < min_piv {
            continue;
        }
        visited[r] = stamp;
        *budget = budget.saturating_sub(1);
        match row_owner[r] {
            None => {
                row_owner[r] = Some(col);
                return true;
            }
            Some(owner) if owner < n => {
                if augment_dfs_scaled(model, owner, row_owner, col_max_a, visited, stamp, budget) {
                    row_owner[r] = Some(col);
                    return true;
                }
            }
            Some(_) => {}
        }
        if *budget == 0 {
            return false;
        }
    }
    false
}

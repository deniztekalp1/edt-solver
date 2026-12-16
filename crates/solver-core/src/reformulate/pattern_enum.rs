//! Pruned DFS integer pattern enumeration and linking-coefficient scoring for identical blocks.

use std::collections::BTreeMap;

pub(super) const MAX_COEFF_ABS: f64 = 1e12;
pub(super) const MAX_PATTERNS: usize = 256;
pub(super) const MAX_DFS_NODES: usize = 100_000;
pub(super) const STRICT_FEAS_TOL: f64 = 1e-9;
const AMBIGUOUS_FEAS_TOL: f64 = 1e-5;
const PRUNE_TOL: f64 = 1e-7;

/// Normalized single local linear constraint in canonical block coordinates `0..d`.
pub(super) struct LocalConstraint {
    pub(super) lhs: f64,
    pub(super) rhs: f64,
    pub(super) coeffs: Vec<f64>,
    pub(super) scale_tol: f64,
}

/// Result of enumerating all feasible integer vectors of a single block.
pub(super) enum EnumOutcome {
    Infeasible,
    Aborted,
    Patterns(Vec<Vec<i64>>),
}

/// Non-default feasible pattern together with its exact objective and linking contributions.
pub(super) struct KeptPattern {
    pub(super) vec: Vec<i64>,
    pub(super) obj: f64,
    pub(super) link_coeffs: Vec<(usize, f64)>,
}

/// Result of scoring all enumerated patterns against block objective and linking rows.
pub(super) struct ScoredPatterns {
    pub(super) kept: Vec<KeptPattern>,
    pub(super) default_pattern: Option<Vec<i64>>,
    pub(super) link_pat_nnz: usize,
}

#[inline]
pub(super) fn f64_key(x: f64) -> u64 {
    if x == 0.0 {
        0.0_f64.to_bits()
    } else {
        x.to_bits()
    }
}

#[inline]
pub(super) fn neumaier_add(sum: &mut f64, comp: &mut f64, val: f64) {
    let t = *sum + val;
    if sum.abs() >= val.abs() {
        *comp += (*sum - t) + val;
    } else {
        *comp += (val - t) + *sum;
    }
    *sum = t;
}

struct DfsContext<'a> {
    order: Vec<usize>,
    bounds: Vec<(i64, i64)>,
    cons: &'a [LocalConstraint],
    suffix_min: Vec<Vec<f64>>,
    suffix_max: Vec<Vec<f64>>,
    cur: Vec<i64>,
    act: Vec<f64>,
    nodes: usize,
    aborted: bool,
    patterns: Vec<Vec<i64>>,
}

/// Enumerates every feasible integer pattern `p in Z^d` satisfying `bounds` and `cons`.
pub(super) fn enumerate_block_patterns(
    bounds: &[(i64, i64)],
    cons: &[LocalConstraint],
) -> EnumOutcome {
    let d = bounds.len();
    let m = cons.len();
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&a, &b| {
        let max_a = cons
            .iter()
            .fold(0.0_f64, |acc, r| acc.max(r.coeffs[a].abs()));
        let max_b = cons
            .iter()
            .fold(0.0_f64, |acc, r| acc.max(r.coeffs[b].abs()));
        let wa = bounds[a].1 - bounds[a].0;
        let wb = bounds[b].1 - bounds[b].0;
        wa.cmp(&wb)
            .then_with(|| max_b.total_cmp(&max_a))
            .then_with(|| a.cmp(&b))
    });

    let ord_bounds: Vec<(i64, i64)> = order.iter().map(|&i| bounds[i]).collect();
    let mut suffix_min = vec![vec![0.0_f64; d + 1]; m];
    let mut suffix_max = vec![vec![0.0_f64; d + 1]; m];
    for (r_idx, con) in cons.iter().enumerate() {
        for t in (0..d).rev() {
            let a = con.coeffs[order[t]];
            let (lb, ub) = ord_bounds[t];
            let (lo_c, hi_c) = if a >= 0.0 {
                (a * (lb as f64), a * (ub as f64))
            } else {
                (a * (ub as f64), a * (lb as f64))
            };
            suffix_min[r_idx][t] = suffix_min[r_idx][t + 1] + lo_c;
            suffix_max[r_idx][t] = suffix_max[r_idx][t + 1] + hi_c;
        }
    }

    let mut ctx = DfsContext {
        order,
        bounds: ord_bounds,
        cons,
        suffix_min,
        suffix_max,
        cur: vec![0; d],
        act: vec![0.0; m],
        nodes: 0,
        aborted: false,
        patterns: Vec::new(),
    };
    dfs_patterns(&mut ctx, 0);

    if ctx.aborted {
        return EnumOutcome::Aborted;
    }
    if ctx.patterns.is_empty() {
        return EnumOutcome::Infeasible;
    }
    ctx.patterns.sort_unstable();
    EnumOutcome::Patterns(ctx.patterns)
}

fn check_leaf_feasible(ctx: &mut DfsContext<'_>) -> bool {
    for con in ctx.cons {
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for (&a, &xv) in con.coeffs.iter().zip(ctx.cur.iter()) {
            neumaier_add(&mut sum, &mut comp, a * (xv as f64));
        }
        let exact_act = sum + comp;
        let low_v = if con.lhs.is_finite() {
            (con.lhs - exact_act).max(0.0)
        } else {
            0.0
        };
        let high_v = if con.rhs.is_finite() {
            (exact_act - con.rhs).max(0.0)
        } else {
            0.0
        };
        let viol = low_v.max(high_v);
        if viol > con.scale_tol {
            if viol <= AMBIGUOUS_FEAS_TOL {
                ctx.aborted = true;
            }
            return false;
        }
    }
    true
}

fn tighten_dfs_var_bounds(ctx: &DfsContext<'_>, depth: usize) -> Option<(i64, i64)> {
    let (mut lo, mut hi) = ctx.bounds[depth];
    let orig_i = ctx.order[depth];
    for (r_idx, con) in ctx.cons.iter().enumerate() {
        let a = con.coeffs[orig_i];
        let s_min = ctx.suffix_min[r_idx][depth + 1];
        let s_max = ctx.suffix_max[r_idx][depth + 1];
        if a == 0.0 {
            if (con.lhs.is_finite() && ctx.act[r_idx] + s_max < con.lhs - PRUNE_TOL)
                || (con.rhs.is_finite() && ctx.act[r_idx] + s_min > con.rhs + PRUNE_TOL)
            {
                return None;
            }
            continue;
        }
        if con.rhs.is_finite() {
            let bound = (con.rhs - ctx.act[r_idx] - s_min + PRUNE_TOL) / a;
            if a > 0.0 {
                if bound < lo as f64 {
                    return None;
                }
                if bound < hi as f64 {
                    hi = bound.floor() as i64;
                }
            } else {
                if bound > hi as f64 {
                    return None;
                }
                if bound > lo as f64 {
                    lo = bound.ceil() as i64;
                }
            }
        }
        if con.lhs.is_finite() {
            let bound = (con.lhs - ctx.act[r_idx] - s_max - PRUNE_TOL) / a;
            if a > 0.0 {
                if bound > hi as f64 {
                    return None;
                }
                if bound > lo as f64 {
                    lo = bound.ceil() as i64;
                }
            } else {
                if bound < lo as f64 {
                    return None;
                }
                if bound < hi as f64 {
                    hi = bound.floor() as i64;
                }
            }
        }
        if lo > hi {
            return None;
        }
    }
    Some((lo, hi))
}

fn dfs_patterns(ctx: &mut DfsContext<'_>, depth: usize) {
    if ctx.aborted {
        return;
    }
    ctx.nodes += 1;
    if ctx.nodes > MAX_DFS_NODES {
        ctx.aborted = true;
        return;
    }
    if depth == ctx.order.len() {
        if check_leaf_feasible(ctx) {
            if ctx.patterns.len() >= MAX_PATTERNS {
                ctx.aborted = true;
                return;
            }
            ctx.patterns.push(ctx.cur.clone());
        }
        return;
    }
    let Some((lo, hi)) = tighten_dfs_var_bounds(ctx, depth) else {
        return;
    };
    let orig_i = ctx.order[depth];
    for v in lo..=hi {
        ctx.cur[orig_i] = v;
        let vf = v as f64;
        for (r_idx, con) in ctx.cons.iter().enumerate() {
            ctx.act[r_idx] += con.coeffs[orig_i] * vf;
        }
        dfs_patterns(ctx, depth + 1);
        for (r_idx, con) in ctx.cons.iter().enumerate() {
            ctx.act[r_idx] -= con.coeffs[orig_i] * vf;
        }
        if ctx.aborted {
            return;
        }
    }
}

/// Evaluates objective and linking-row coefficients for each enumerated pattern,
/// extracting at most one exact zero-contribution `default_pattern`.
pub(super) fn score_patterns(
    raw_patterns: Vec<Vec<i64>>,
    objs: &[f64],
    linking_rows: &BTreeMap<usize, Vec<(usize, f64)>>,
) -> Option<ScoredPatterns> {
    let mut kept = Vec::with_capacity(raw_patterns.len());
    let mut default_pattern: Option<Vec<i64>> = None;
    let mut link_pat_nnz = 0usize;

    for pat in raw_patterns {
        let mut obj_sum = 0.0_f64;
        let mut obj_comp = 0.0_f64;
        for (&c, &pv) in objs.iter().zip(pat.iter()) {
            neumaier_add(&mut obj_sum, &mut obj_comp, c * (pv as f64));
        }
        let obj_p = obj_sum + obj_comp;
        if !obj_p.is_finite() || obj_p.abs() > MAX_COEFF_ABS {
            return None;
        }

        let mut link_coeffs = Vec::new();
        for (&r, terms) in linking_rows {
            let mut s = 0.0_f64;
            let mut c = 0.0_f64;
            for &(pos, a) in terms {
                neumaier_add(&mut s, &mut c, a * (pat[pos] as f64));
            }
            let val = s + c;
            if !val.is_finite() || val.abs() > MAX_COEFF_ABS {
                return None;
            }
            if val != 0.0 {
                link_coeffs.push((r, val));
            }
        }

        if default_pattern.is_none() && obj_p == 0.0 && link_coeffs.is_empty() {
            default_pattern = Some(pat);
        } else {
            link_pat_nnz += link_coeffs.len();
            kept.push(KeptPattern {
                vec: pat,
                obj: obj_p,
                link_coeffs,
            });
        }
    }

    Some(ScoredPatterns {
        kept,
        default_pattern,
        link_pat_nnz,
    })
}

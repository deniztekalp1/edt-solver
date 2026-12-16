//! Big-M disjunctive precedence cut separator: Queyranne (1993) scheduling facets,
//! 3-cycle transitivity cuts, and 1D disjunctive-clique time-window capacity proofs.
//!
//! Recognizes 3-variable big-M precedence rows `t_i + p_ij <= t_j + M (1 - u_ij)`
//! in a single `O(nnz)` pass over original rows with zero instance-name hardcoding
//! and sub-millisecond absent fallback.

use std::collections::{BTreeMap, BTreeSet};

use crate::cuts::Cut;
use crate::cuts::pool::{
    CutContext, DenseAcc, collect_merged_row, is_unfixed_bin01, lit_is_neg, lit_lp_val, lit_neg,
    lit_pos, lit_var,
};
use crate::lp::LpProblem;

const MAX_DISJ_EDGES: usize = 60_000;
const MAX_JOB_CLIQUES: usize = 32;
const MAX_3CYCLE_CUTS: usize = 40;
const MAX_QUEYRANNE_CUTS: usize = 40;
const MIN_LAG: f64 = 1e-7;
const MIN_VIOL: f64 = 1e-4;
const COEFF_EQ_TOL: f64 = 1e-9;

/// A directed big-M precedence edge: when `active_lit == 1`, `t_src + lag <= t_dst`.
#[derive(Debug, Clone, Copy)]
struct DisjEdge {
    src: usize,
    dst: usize,
    lag: f64,
    active_lit: usize,
}

/// Verified mutually-disjunctive clique of jobs with strict positive lower-bound processing times.
#[derive(Debug, Clone)]
struct JobClique {
    /// Pairs `(time_col, p_i)` where `p_i = min_{k in Q \ {i}} p_{ik} > 0`.
    jobs: Vec<(usize, f64)>,
}

/// Cached disjunctive precedence structure extracted once per root cut loop.
#[derive(Debug, Default)]
pub(super) struct DisjunctiveStruct {
    edges: Vec<DisjEdge>,
    cliques: Vec<JobClique>,
    window_infeasible: bool,
}

impl DisjunctiveStruct {
    /// Extracts 3-variable big-M precedence rows, strict disjunctive cliques, and 1D window proofs.
    pub(super) fn build(lp: &LpProblem, is_int: &[bool], orig_num_rows: usize) -> Self {
        let is_bin: Vec<bool> = (0..lp.num_cols)
            .map(|c| is_unfixed_bin01(lp, is_int, c))
            .collect();
        if !is_bin.iter().any(|&b| b) {
            return Self::default();
        }

        let mut cover_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut edges: Vec<DisjEdge> = Vec::new();
        let mut terms: Vec<(usize, f64)> = Vec::new();

        for r in 0..orig_num_rows {
            let rlen = lp.row_starts[r + 1] - lp.row_starts[r];
            if rlen != 2 && rlen != 3 {
                continue;
            }
            collect_merged_row(lp, r, 1.0, &mut terms);
            match terms.len() {
                2 => extract_binary_cover_pairs(lp, &is_bin, r, &terms, &mut cover_pairs),
                3 if edges.len() < MAX_DISJ_EDGES => {
                    extract_disj_row(lp, &is_bin, r, &terms, &mut edges);
                }
                _ => {}
            }
        }

        if edges.is_empty() {
            return Self::default();
        }

        let job_adj = build_strict_job_graph(&edges, &cover_pairs);
        let cliques = extract_job_cliques(&job_adj);
        let window_infeasible = check_window_capacity_infeas(lp, &cliques);

        Self {
            edges,
            cliques,
            window_infeasible,
        }
    }

    #[must_use]
    pub(super) fn is_empty(&self) -> bool {
        self.edges.is_empty() && self.cliques.is_empty() && !self.window_infeasible
    }
}

/// Records all exact 2-literal covering clauses `u + v >= 1` implied by a 2-variable binary row.
fn extract_binary_cover_pairs(
    lp: &LpProblem,
    is_bin: &[bool],
    row_idx: usize,
    terms: &[(usize, f64)],
    cover_pairs: &mut BTreeSet<(usize, usize)>,
) {
    let ((c0, a0), (c1, a1)) = (terms[0], terms[1]);
    if !is_bin[c0] || !is_bin[c1] || !a0.is_finite() || !a1.is_finite() {
        return;
    }
    let lo = lp.row_lhs[row_idx];
    let hi = lp.row_rhs[row_idx];
    let scale = 1.0
        + a0.abs()
        + a1.abs()
        + if lo.is_finite() { lo.abs() } else { 0.0 }
        + if hi.is_finite() { hi.abs() } else { 0.0 };
    // Conservative tolerance: only mark a truth assignment forbidden if clearly violated.
    let tol = 1e-5 * scale;

    for v0 in [0u8, 1u8] {
        for v1 in [0u8, 1u8] {
            let val = a0 * f64::from(v0) + a1 * f64::from(v1);
            let ok_lo = !lo.is_finite() || val >= lo - tol;
            let ok_hi = !hi.is_finite() || val <= hi + tol;
            if !(ok_lo && ok_hi) {
                // Forbidding (x0 == v0, x1 == v1) forces (x0 != v0) OR (x1 != v1).
                let u = if v0 == 1 { lit_neg(c0) } else { lit_pos(c0) };
                let v = if v1 == 1 { lit_neg(c1) } else { lit_pos(c1) };
                cover_pairs.insert((u.min(v), u.max(v)));
            }
        }
    }
}

/// Checks if `a0` and `a1` cancel accurately enough to treat as `±mag * (t0 - t1)`.
fn opposite_equal_coeffs(lp: &LpProblem, t0: usize, a0: f64, t1: usize, a1: f64) -> Option<f64> {
    let mag = a0.abs();
    if mag <= 1e-12 || !a0.is_finite() || !a1.is_finite() {
        return None;
    }
    let diff = (a0 + a1).abs();
    if diff == 0.0 {
        return Some(mag);
    }
    if diff > COEFF_EQ_TOL * mag.max(1.0) {
        return None;
    }
    let b0 = lp.col_lb[t0].abs().max(lp.col_ub[t0].abs());
    let b1 = lp.col_lb[t1].abs().max(lp.col_ub[t1].abs());
    let max_b = b0.max(b1);
    if max_b.is_finite() && (diff / mag) * max_b <= 1e-9 {
        Some(mag)
    } else {
        None
    }
}

/// Extracts big-M precedence edges from a 3-variable row `(t0, t1, z)`.
fn extract_disj_row(
    lp: &LpProblem,
    is_bin: &[bool],
    row_idx: usize,
    terms: &[(usize, f64)],
    edges: &mut Vec<DisjEdge>,
) {
    let mut bin_term: Option<(usize, f64)> = None;
    let mut others = [(0usize, 0.0_f64); 2];
    let mut n_other = 0usize;

    for &(col, val) in terms {
        if !val.is_finite() {
            return;
        }
        if is_bin[col] {
            if bin_term.is_some() {
                return;
            }
            bin_term = Some((col, val));
        } else {
            if n_other == 2 {
                return;
            }
            others[n_other] = (col, val);
            n_other += 1;
        }
    }
    let (Some((zb, az)), 2) = (bin_term, n_other) else {
        return;
    };
    let ((t0, a0), (t1, a1)) = (others[0], others[1]);
    let Some(mag) = opposite_equal_coeffs(lp, t0, a0, t1, a1) else {
        return;
    };

    for (sgn, bval) in [
        (1.0_f64, lp.row_rhs[row_idx]),
        (-1.0_f64, -lp.row_lhs[row_idx]),
    ] {
        if !bval.is_finite() || edges.len() >= MAX_DISJ_EDGES {
            continue;
        }
        let c0 = (sgn * a0) / mag;
        let cz = (sgn * az) / mag;
        let rhs_n = bval / mag;
        let (src, dst) = if c0 > 0.0 { (t0, t1) } else { (t1, t0) };

        // Normalized row: t_src - t_dst + cz * z <= rhs_n
        // At z = 0: t_src + (-rhs_n) <= t_dst
        // At z = 1: t_src + (cz - rhs_n) <= t_dst
        let lag_z0 = -rhs_n;
        let lag_z1 = cz - rhs_n;
        if lag_z0 > MIN_LAG && lag_z1 < -MIN_LAG {
            edges.push(DisjEdge {
                src,
                dst,
                lag: lag_z0,
                active_lit: lit_neg(zb),
            });
        } else if lag_z1 > MIN_LAG && lag_z0 < -MIN_LAG {
            edges.push(DisjEdge {
                src,
                dst,
                lag: lag_z1,
                active_lit: lit_pos(zb),
            });
        }
    }
}

/// Builds the undirected graph of strictly pairwise-disjunctive job pairs (`u_ij + u_ji >= 1`).
fn build_strict_job_graph(
    edges: &[DisjEdge],
    cover_pairs: &BTreeSet<(usize, usize)>,
) -> BTreeMap<usize, BTreeMap<usize, f64>> {
    let mut by_pair: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (idx, e) in edges.iter().enumerate() {
        by_pair.entry((e.src, e.dst)).or_default().push(idx);
    }

    let mut adj: BTreeMap<usize, BTreeMap<usize, f64>> = BTreeMap::new();
    for (&(u, v), fwd_list) in &by_pair {
        if u >= v {
            continue;
        }
        let Some(rev_list) = by_pair.get(&(v, u)) else {
            continue;
        };
        let mut best: Option<(f64, f64)> = None;
        for &fi in fwd_list {
            let ef = edges[fi];
            for &ri in rev_list {
                let er = edges[ri];
                if ef.lag + er.lag <= MIN_LAG {
                    continue;
                }
                let is_strict = ef.active_lit == (er.active_lit ^ 1)
                    || cover_pairs.contains(&(
                        ef.active_lit.min(er.active_lit),
                        ef.active_lit.max(er.active_lit),
                    ));
                if is_strict {
                    let cur_min = ef.lag.min(er.lag);
                    if best.is_none_or(|(p, q)| cur_min > p.min(q)) {
                        best = Some((ef.lag, er.lag));
                    }
                }
            }
        }
        if let Some((p_uv, p_vu)) = best {
            adj.entry(u).or_default().insert(v, p_uv);
            adj.entry(v).or_default().insert(u, p_vu);
        }
    }
    adj
}

/// Greedily extracts maximal pairwise-disjunctive job cliques with verified `p_i > 0`.
fn extract_job_cliques(adj: &BTreeMap<usize, BTreeMap<usize, f64>>) -> Vec<JobClique> {
    if adj.is_empty() {
        return Vec::new();
    }
    let mut nodes: Vec<usize> = adj.keys().copied().collect();
    nodes.sort_by(|&a, &b| adj[&b].len().cmp(&adj[&a].len()).then_with(|| a.cmp(&b)));

    let mut cliques: Vec<JobClique> = Vec::new();
    let mut seen: BTreeSet<Vec<usize>> = BTreeSet::new();

    for seed in nodes {
        if cliques.len() >= MAX_JOB_CLIQUES {
            break;
        }
        let mut q = vec![seed];
        let mut cands: Vec<usize> = adj[&seed].keys().copied().collect();
        cands.sort_by(|&a, &b| adj[&b].len().cmp(&adj[&a].len()).then_with(|| a.cmp(&b)));
        for v in cands {
            if q.iter().all(|&w| adj[&w].contains_key(&v)) {
                q.push(v);
            }
        }
        if q.len() < 2 {
            continue;
        }
        q.sort_unstable();
        if !seen.insert(q.clone()) {
            continue;
        }
        let mut jobs = Vec::with_capacity(q.len());
        let mut valid = true;
        for &i in &q {
            let p_i = q
                .iter()
                .filter(|&&k| k != i)
                .map(|&k| adj[&i][&k])
                .fold(f64::INFINITY, f64::min);
            if !p_i.is_finite() || p_i <= 1e-9 {
                valid = false;
                break;
            }
            jobs.push((i, p_i));
        }
        if valid {
            cliques.push(JobClique { jobs });
        }
    }
    cliques
}

/// Checks 1D time-window capacity infeasibility: `min_{S} lb_i + sum_{S} p_i > max_{S} (ub_i + p_i)`.
fn check_window_capacity_infeas(lp: &LpProblem, cliques: &[JobClique]) -> bool {
    for clq in cliques {
        let mut r_vals: Vec<f64> = clq
            .jobs
            .iter()
            .map(|&(j, _)| lp.col_lb[j])
            .filter(|v| v.is_finite())
            .collect();
        let mut d_vals: Vec<f64> = clq
            .jobs
            .iter()
            .filter_map(|&(j, p)| lp.col_ub[j].is_finite().then_some(lp.col_ub[j] + p))
            .collect();
        if r_vals.is_empty() || d_vals.is_empty() {
            continue;
        }
        r_vals.sort_by(f64::total_cmp);
        r_vals.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
        d_vals.sort_by(f64::total_cmp);
        d_vals.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);

        for &r in &r_vals {
            for &d in &d_vals {
                if d < r {
                    continue;
                }
                let mut count = 0usize;
                let mut total_p = 0.0_f64;
                let mut r_exact = f64::INFINITY;
                let mut d_exact = f64::NEG_INFINITY;
                for &(j, p) in &clq.jobs {
                    let lb = lp.col_lb[j];
                    let ub = lp.col_ub[j];
                    if lb.is_finite() && ub.is_finite() && lb >= r - 1e-9 && ub + p <= d + 1e-9 {
                        count += 1;
                        total_p += p;
                        r_exact = r_exact.min(lb);
                        d_exact = d_exact.max(ub + p);
                    }
                }
                let tol = 1e-5 * (1.0 + r_exact.abs() + d_exact.abs() + total_p);
                if count >= 2 && r_exact + total_p > d_exact + tol {
                    return true;
                }
            }
        }
    }
    false
}

/// Separates violated Queyranne (1993) scheduling facets on verified disjunctive job cliques.
fn separate_queyranne(
    ctx: &CutContext<'_>,
    cliques: &[JobClique],
    acc: &mut DenseAcc,
    out: &mut Vec<Cut>,
) {
    let lp = ctx.lp;
    let mut cands: Vec<(f64, Cut)> = Vec::new();
    let mut seen: BTreeSet<Vec<usize>> = BTreeSet::new();

    for clq in cliques {
        let finite_jobs: Vec<(usize, f64)> = clq
            .jobs
            .iter()
            .copied()
            .filter(|&(j, _)| lp.col_lb[j].is_finite())
            .collect();
        if finite_jobs.len() < 2 {
            continue;
        }
        let mut r_vals: Vec<f64> = finite_jobs.iter().map(|&(j, _)| lp.col_lb[j]).collect();
        r_vals.sort_by(f64::total_cmp);
        r_vals.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);

        for &r in &r_vals {
            let mut sub: Vec<(usize, f64)> = finite_jobs
                .iter()
                .copied()
                .filter(|&(j, _)| lp.col_lb[j] >= r - 1e-9)
                .collect();
            if sub.len() < 2 {
                continue;
            }
            sub.sort_by(|&(a, _), &(b, _)| {
                ctx.primal[a]
                    .total_cmp(&ctx.primal[b])
                    .then_with(|| a.cmp(&b))
            });

            let (mut p_sum, mut p_sq_sum, mut lhs_val) = (0.0_f64, 0.0_f64, 0.0_f64);
            let mut r_exact = f64::INFINITY;
            let mut prefix: Vec<(usize, f64)> = Vec::with_capacity(sub.len());

            for &(j, p_j) in &sub {
                prefix.push((j, p_j));
                p_sum += p_j;
                p_sq_sum += p_j * p_j;
                lhs_val += p_j * ctx.primal[j];
                r_exact = r_exact.min(lp.col_lb[j]);
                if prefix.len() < 2 {
                    continue;
                }
                let rhs = r_exact * p_sum + 0.5 * (p_sum * p_sum - p_sq_sum);
                let viol = rhs - lhs_val;
                if viol <= MIN_VIOL * (1.0 + rhs.abs() * 1e-4) {
                    continue;
                }
                let mut key: Vec<usize> = prefix.iter().map(|&(c, _)| c).collect();
                key.sort_unstable();
                if !seen.insert(key) {
                    continue;
                }
                // Negate `sum p_j t_j >= rhs` into `sum (-p_j) t_j <= -rhs`.
                acc.clear();
                for &(c, p_c) in &prefix {
                    acc.add(c, -p_c);
                }
                if let Some(cut) = ctx.finalize_cut(acc, -rhs) {
                    cands.push((cut.efficacy, cut));
                }
            }
        }
    }

    cands.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cols.len().cmp(&b.1.cols.len()))
            .then_with(|| a.1.rhs.total_cmp(&b.1.rhs))
    });
    for (_, cut) in cands.into_iter().take(MAX_QUEYRANNE_CUTS) {
        out.push(cut);
    }
}

/// Separates violated 3-cycle transitivity inequalities `u_ij + u_jk + u_ki <= 2`.
fn separate_3cycles(
    ctx: &CutContext<'_>,
    edges: &[DisjEdge],
    acc: &mut DenseAcc,
    out: &mut Vec<Cut>,
) {
    if edges.is_empty() {
        return;
    }
    let mut pair_map: BTreeMap<(usize, usize), (f64, usize, f64)> = BTreeMap::new();
    for e in edges {
        let lv = lit_lp_val(ctx.primal, e.active_lit);
        if lv <= 0.05 {
            continue;
        }
        let key = (e.src, e.dst);
        if pair_map
            .get(&key)
            .is_none_or(|&(_, _, prev_lv)| lv > prev_lv)
        {
            pair_map.insert(key, (e.lag, e.active_lit, lv));
        }
    }
    if pair_map.len() < 3 {
        return;
    }

    let mut out_adj: BTreeMap<usize, Vec<(usize, f64, usize, f64)>> = BTreeMap::new();
    for (&(s, d), &(lag, lit, lv)) in &pair_map {
        out_adj.entry(s).or_default().push((d, lag, lit, lv));
    }

    let mut cands: Vec<(f64, Cut)> = Vec::new();
    let mut seen: BTreeSet<[usize; 3]> = BTreeSet::new();

    for (&i, nbrs_i) in &out_adj {
        for &(j, lag_ij, lit_ij, v_ij) in nbrs_i {
            if j <= i {
                continue;
            }
            let Some(nbrs_j) = out_adj.get(&j) else {
                continue;
            };
            for &(k, lag_jk, lit_jk, v_jk) in nbrs_j {
                if k <= i || k == j {
                    continue;
                }
                let Some(&(lag_ki, lit_ki, v_ki)) = pair_map.get(&(k, i)) else {
                    continue;
                };
                if lag_ij + lag_jk + lag_ki <= MIN_LAG || v_ij + v_jk + v_ki <= 2.0 + MIN_VIOL {
                    continue;
                }
                let mut key = [lit_ij, lit_jk, lit_ki];
                key.sort_unstable();
                if key[0] == key[1] || key[1] == key[2] || !seen.insert(key) {
                    continue;
                }
                acc.clear();
                let mut rhs = 2.0_f64;
                for lit in key {
                    if lit_is_neg(lit) {
                        acc.add(lit_var(lit), -1.0);
                        rhs -= 1.0;
                    } else {
                        acc.add(lit_var(lit), 1.0);
                    }
                }
                if let Some(cut) = ctx.finalize_cut(acc, rhs) {
                    cands.push((cut.efficacy, cut));
                }
            }
        }
    }

    cands.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.rhs.total_cmp(&b.1.rhs))
            .then_with(|| a.1.cols.cmp(&b.1.cols))
    });
    for (_, cut) in cands.into_iter().take(MAX_3CYCLE_CUTS) {
        out.push(cut);
    }
}

/// Separates disjunctive precedence cuts (1D window infeasibility, Queyranne facets, 3-cycles).
pub(super) fn separate_disjunctive_cuts(
    ctx: &CutContext<'_>,
    st: &DisjunctiveStruct,
    out: &mut Vec<Cut>,
) {
    if st.is_empty() {
        return;
    }
    if st.window_infeasible {
        out.push(Cut {
            cols: Vec::new(),
            vals: Vec::new(),
            rhs: -1.0,
            efficacy: 1e6,
            norm: 1.0,
            family: "disjunctive",
        });
        return;
    }
    let mut acc = DenseAcc::new(ctx.lp.num_cols);
    separate_queyranne(ctx, &st.cliques, &mut acc, out);
    separate_3cycles(ctx, &st.edges, &mut acc, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuts::{CutConfig, CutEnv, run_root_cut_loop};
    use crate::index::ColIdx;
    use crate::lp::{LpConfig, LpStatus, solve_lp, solve_lp_with_basis};
    use crate::paranoia::DebugSolution;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::stats::SubsystemTelemetry;
    use crate::toggles::SolverToggles;

    fn push_prec_row(
        rows: &mut Vec<ConstraintRow>,
        name: String,
        src: usize,
        dst: usize,
        z: usize,
        az: f64,
        rhs: f64,
    ) {
        rows.push(ConstraintRow {
            name,
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: vec![ColIdx(src as u32), ColIdx(dst as u32), ColIdx(z as u32)],
            vals: vec![1.0, -1.0, az],
        });
    }

    fn build_5job_scheduling_mip(
        procs: [f64; 5],
        releases: [f64; 5],
        deadlines: [f64; 5],
        weights: [f64; 5],
        strict_comp: bool,
        use_optional_leq: bool,
    ) -> (MipProblem, Vec<(usize, usize, usize, usize)>) {
        let mut vars: Vec<Variable> = (0..5)
            .map(|i| Variable {
                name: format!("t{i}"),
                var_type: VarType::Continuous,
                lb: releases[i],
                ub: deadlines[i] - procs[i],
                obj: weights[i],
            })
            .collect();
        let mut rows = Vec::new();
        let mut pair_cols = Vec::new();
        let big_m = 500.0;
        let new_bin = |vars: &mut Vec<Variable>, name: String| {
            let idx = vars.len();
            vars.push(Variable {
                name,
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            });
            idx
        };

        for i in 0..5 {
            for j in (i + 1)..5 {
                if strict_comp && !use_optional_leq {
                    let z = new_bin(&mut vars, format!("z_{i}_{j}"));
                    pair_cols.push((i, j, z, z));
                    push_prec_row(
                        &mut rows,
                        format!("p_{i}_{j}"),
                        i,
                        j,
                        z,
                        big_m,
                        big_m - procs[i],
                    );
                    push_prec_row(&mut rows, format!("p_{j}_{i}"), j, i, z, -big_m, -procs[j]);
                } else {
                    let z_ij = new_bin(&mut vars, format!("z_{i}_{j}"));
                    let z_ji = new_bin(&mut vars, format!("z_{j}_{i}"));
                    pair_cols.push((i, j, z_ij, z_ji));
                    push_prec_row(
                        &mut rows,
                        format!("p_{i}_{j}"),
                        i,
                        j,
                        z_ij,
                        big_m,
                        big_m - procs[i],
                    );
                    push_prec_row(
                        &mut rows,
                        format!("p_{j}_{i}"),
                        j,
                        i,
                        z_ji,
                        big_m,
                        big_m - procs[j],
                    );
                    rows.push(ConstraintRow {
                        name: format!("pair_{i}_{j}"),
                        sense: if use_optional_leq {
                            RowSense::Le
                        } else {
                            RowSense::Eq
                        },
                        lhs: if use_optional_leq {
                            f64::NEG_INFINITY
                        } else {
                            1.0
                        },
                        rhs: 1.0,
                        cols: vec![ColIdx(z_ij as u32), ColIdx(z_ji as u32)],
                        vals: vec![1.0, 1.0],
                    });
                }
            }
        }
        (
            MipProblem::new(
                "sched5".into(),
                "obj".into(),
                ObjSense::Minimize,
                0.0,
                vars,
                rows,
            ),
            pair_cols,
        )
    }

    fn disjunctive_only_toggles() -> SolverToggles {
        let res = SolverToggles::from_disable_csv(
            "cmir,flow_cover,knapsack_cover,zero_half,gmi,cliques,mixing_flow",
        );
        assert!(res.is_ok());
        res.unwrap_or_default()
    }

    fn enumerate_120_schedules(
        prob: &MipProblem,
        procs: [f64; 5],
        releases: [f64; 5],
        pair_cols: &[(usize, usize, usize, usize)],
    ) -> (Vec<Vec<f64>>, f64, Vec<f64>) {
        let perms = all_5_permutations();
        assert_eq!(perms.len(), 120);
        let mut feas_pts = Vec::with_capacity(120);
        let mut best_obj = f64::INFINITY;
        let mut best_x = Vec::new();
        for perm in &perms {
            let mut x = vec![0.0; prob.num_vars()];
            let mut pos = [0usize; 5];
            let mut cur_t = 0.0_f64;
            for (rank, &job) in perm.iter().enumerate() {
                pos[job] = rank;
                let start = cur_t.max(releases[job]);
                x[job] = start;
                cur_t = start + procs[job];
            }
            for &(i, j, z, _) in pair_cols {
                x[z] = if pos[i] < pos[j] { 1.0 } else { 0.0 };
            }
            let obj = prob.eval_obj(&x);
            if obj < best_obj {
                best_obj = obj;
                best_x = x.clone();
            }
            feas_pts.push(x);
        }
        (feas_pts, best_obj, best_x)
    }

    fn identity_map(n: usize) -> PresolveMap {
        PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: vec![None; n],
            postsolve_ops: Vec::new(),
        }
    }

    fn all_5_permutations() -> Vec<[usize; 5]> {
        fn rec(cur: &mut Vec<usize>, used: &mut [bool; 5], out: &mut Vec<[usize; 5]>) {
            if cur.len() == 5 {
                out.push([cur[0], cur[1], cur[2], cur[3], cur[4]]);
                return;
            }
            for i in 0..5 {
                if !used[i] {
                    used[i] = true;
                    cur.push(i);
                    rec(cur, used, out);
                    cur.pop();
                    used[i] = false;
                }
            }
        }
        let mut out = Vec::with_capacity(120);
        rec(&mut Vec::new(), &mut [false; 5], &mut out);
        out
    }

    #[test]
    fn scheduling_5job_queyranne_and_3cycle_exhaustive_120_perms_and_paranoia() {
        let procs = [4.0, 7.0, 5.0, 9.0, 6.0];
        let releases = [2.0, 0.0, 5.0, 1.0, 3.0];
        let deadlines = [80.0; 5];
        let weights = [5.0, 3.0, 4.0, 2.0, 6.0];
        let (prob, pair_cols) =
            build_5job_scheduling_mip(procs, releases, deadlines, weights, true, false);
        let lp = LpProblem::from_mip(&prob, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);

        let (feas_pts, best_obj, best_x) =
            enumerate_120_schedules(&prob, procs, releases, &pair_cols);

        // Verify direct separation on LP0 produces violated cuts valid for ALL 120 permutations!
        let is_int: Vec<bool> = prob
            .vars
            .iter()
            .map(|v| v.var_type != VarType::Continuous)
            .collect();
        let st = DisjunctiveStruct::build(&lp, &is_int, lp.num_rows);
        assert!(!st.cliques.is_empty(), "expected 5-job disjunctive clique");
        assert!(!st.window_infeasible);

        let vubs = vec![None; lp.num_cols];
        let row_int = vec![false; lp.num_rows];
        let ctx = CutContext {
            lp: &lp,
            primal: &sol0.primal,
            is_int: &is_int,
            is_bin: &is_int,
            row_is_int_slack: &row_int,
            vubs: &vubs,
            orig_num_rows: lp.num_rows,
            max_cut_nnz: 60,
        };
        let mut direct_cuts = Vec::new();
        separate_disjunctive_cuts(&ctx, &st, &mut direct_cuts);
        assert!(
            !direct_cuts.is_empty(),
            "expected violated Queyranne / 3-cycle cuts"
        );
        for cut in &direct_cuts {
            for pt in &feas_pts {
                let lhs: f64 = cut
                    .cols
                    .iter()
                    .zip(cut.vals.iter())
                    .map(|(&c, &v)| v * pt[c])
                    .sum();
                assert!(
                    lhs <= cut.rhs + 1e-6 * (1.0 + cut.rhs.abs()),
                    "cut violated feasible permutation: lhs={lhs} > rhs={}",
                    cut.rhs
                );
            }
        }

        // Now run full root cut loop with ONLY disjunctive cuts enabled + paranoia DebugSolution!
        let mut lp_cut = lp;
        let mut basis = sol0.basis;
        let mut lp_iters = 0u64;
        let mut tel = SubsystemTelemetry::default();
        let toggles = disjunctive_only_toggles();
        let cfg = CutConfig {
            toggles,
            ..CutConfig::default()
        };
        let map = identity_map(prob.num_vars());
        let dbg = DebugSolution::new(best_x, 1e-6);
        let env = CutEnv {
            reduced: &prob,
            map: &map,
            debug_sol: Some(&dbg),
            cut_cfg: &cfg,
        };
        let added = run_root_cut_loop(
            &env,
            &mut lp_cut,
            &mut basis,
            &sol0.primal,
            &mut lp_iters,
            &mut tel,
        );
        assert!(added > 0);
        let sol1 = solve_lp_with_basis(&lp_cut, &basis, &LpConfig::default());
        assert_eq!(sol1.status, LpStatus::Optimal);
        let gap_closed = (sol1.obj_value - sol0.obj_value) / (best_obj - sol0.obj_value);
        assert!(
            gap_closed > 0.80 && sol1.obj_value <= best_obj + 1e-5,
            "expected >80% root gap closure: lp0={} lp1={} opt={} ({:.1}%)",
            sol0.obj_value,
            sol1.obj_value,
            best_obj,
            gap_closed * 100.0
        );
    }

    #[test]
    fn impossible_time_window_proves_infeasibility_immediately() {
        // 5 jobs with total processing time 4+7+5+9+6 = 31 in window [2, 30] (width 28 < 31)!
        let procs = [4.0, 7.0, 5.0, 9.0, 6.0];
        let releases = [2.0; 5];
        let deadlines = [30.0; 5];
        let weights = [1.0; 5];
        let (prob, _) = build_5job_scheduling_mip(procs, releases, deadlines, weights, true, false);
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        // Big-M LP relaxation is still feasible (t_i = 2, z = 0.5)!
        assert_eq!(sol0.status, LpStatus::Optimal);

        let mut basis = sol0.basis;
        let mut lp_iters = 0u64;
        let mut tel = SubsystemTelemetry::default();
        let toggles = disjunctive_only_toggles();
        let cfg = CutConfig {
            toggles,
            ..CutConfig::default()
        };
        let map = identity_map(prob.num_vars());
        let env = CutEnv {
            reduced: &prob,
            map: &map,
            debug_sol: None,
            cut_cfg: &cfg,
        };
        let added = run_root_cut_loop(
            &env,
            &mut lp,
            &mut basis,
            &sol0.primal,
            &mut lp_iters,
            &mut tel,
        );
        assert!(added >= 1);
        let sol1 = solve_lp_with_basis(&lp, &basis, &LpConfig::default());
        assert_eq!(sol1.status, LpStatus::Infeasible);
    }

    #[test]
    fn non_complementary_optional_jobs_do_not_emit_queyranne_or_false_infeas() {
        // Same tight window [2, 30] with sum p_i = 31, EXCEPT z_ij + z_ji <= 1 (optional jobs!).
        // Setting all z = 0 and all t_i = 2 IS FEASIBLE! Queyranne / window-infeas MUST NOT fire!
        let procs = [4.0, 7.0, 5.0, 9.0, 6.0];
        let releases = [2.0; 5];
        let deadlines = [30.0; 5];
        let weights = [1.0; 5];
        let (prob, _) = build_5job_scheduling_mip(procs, releases, deadlines, weights, false, true);
        let lp = LpProblem::from_mip(&prob, None, None);
        let is_int: Vec<bool> = prob
            .vars
            .iter()
            .map(|v| v.var_type != VarType::Continuous)
            .collect();
        let st = DisjunctiveStruct::build(&lp, &is_int, lp.num_rows);
        assert!(
            st.cliques.is_empty(),
            "non-complementary z_ij + z_ji <= 1 MUST NOT form strict disjunctive cliques"
        );
        assert!(!st.window_infeasible);

        // Verify feasible all-overlap solution (t_i = 2, z = 0) passes paranoia root cut loop!
        let mut feas = vec![0.0; prob.num_vars()];
        feas[..5].fill(2.0);
        let mut lp_cut = lp;
        let sol0 = solve_lp(&lp_cut, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        let mut basis = sol0.basis;
        let mut lp_iters = 0u64;
        let mut tel = SubsystemTelemetry::default();
        let cfg = CutConfig::default();
        let map = identity_map(prob.num_vars());
        let dbg = DebugSolution::new(feas, 1e-6);
        let env = CutEnv {
            reduced: &prob,
            map: &map,
            debug_sol: Some(&dbg),
            cut_cfg: &cfg,
        };
        let _ = run_root_cut_loop(
            &env,
            &mut lp_cut,
            &mut basis,
            &sol0.primal,
            &mut lp_iters,
            &mut tel,
        );
        let sol1 = solve_lp_with_basis(&lp_cut, &basis, &LpConfig::default());
        assert_eq!(sol1.status, LpStatus::Optimal);
    }

    #[test]
    fn explicit_pair_equality_z_ij_plus_z_ji_eq_1_enables_queyranne() {
        let procs = [4.0, 7.0, 5.0, 9.0, 6.0];
        let releases = [0.0; 5];
        let deadlines = [80.0; 5];
        let weights = [1.0; 5];
        let (prob, _) =
            build_5job_scheduling_mip(procs, releases, deadlines, weights, false, false);
        let lp = LpProblem::from_mip(&prob, None, None);
        let is_int: Vec<bool> = prob
            .vars
            .iter()
            .map(|v| v.var_type != VarType::Continuous)
            .collect();
        let st = DisjunctiveStruct::build(&lp, &is_int, lp.num_rows);
        assert_eq!(st.cliques.len(), 1);
        assert_eq!(st.cliques[0].jobs.len(), 5);
    }
}

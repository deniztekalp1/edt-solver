//! Clique-based VUB row aggregation: merges 2-variable rows `sign * z + c_k * l_k <= rhs`
//! (`c_k > 0`) whose binary literals `l_k` form a clique into a single tighter constraint.

use crate::budget::Budget;
use crate::presolve::cliques::{
    CliqueTable, is_unfixed_bin01, lit_is_neg, lit_neg, lit_pos, lit_var, lits_conflict,
};
use crate::presolve::state::PresolveState;
use crate::presolve::{LinearSub, PostsolveOp};

const MAX_VUB_MERGE_LEN: usize = 256;

struct VubRow {
    row: usize,
    z_col: usize,
    z_pos: bool,
    rhs_q: i64,
    base_rhs: f64,
    lit: usize,
    coeff: f64,
}

/// Pass Q3: Aggregates 2-var VUB rows `sign * z + c_k * l_k <= base_rhs` (`c_k > 0`)
/// whose binary literals `l_k` form a clique into one tighter row.
pub(super) fn aggregate_vub_rows_over_cliques(
    st: &mut PresolveState<'_>,
    table: &CliqueTable,
    budget: Budget,
) -> bool {
    let m = st.active_rows.len();
    let mut vubs: Vec<VubRow> = Vec::new();
    for i in 0..m {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return false;
        }
        if let Some(v) = extract_vub_row(st, i) {
            vubs.push(v);
        }
    }
    if vubs.len() < 2 {
        return false;
    }
    vubs.sort_by_key(|v| (v.z_col, v.z_pos, v.rhs_q, v.row));

    let mut changed = false;
    let mut start = 0usize;
    while start < vubs.len() {
        if budget.is_time_exceeded() {
            break;
        }
        let key = (vubs[start].z_col, vubs[start].z_pos, vubs[start].rhs_q);
        let mut end = start + 1;
        while end < vubs.len() && (vubs[end].z_col, vubs[end].z_pos, vubs[end].rhs_q) == key {
            end += 1;
        }
        if end - start >= 2 && merge_vub_group(st, &vubs[start..end], table) {
            changed = true;
        }
        start = end;
    }
    changed
}

fn extract_vub_row(st: &PresolveState<'_>, i: usize) -> Option<VubRow> {
    if !st.active_rows[i] {
        return None;
    }
    let has_lhs = st.row_lhs[i].is_finite();
    let has_rhs = st.row_rhs[i].is_finite();
    if has_lhs == has_rhs {
        return None;
    }
    let sign = if has_lhs { -1.0 } else { 1.0 };
    let raw_rhs = if has_lhs {
        -st.row_lhs[i]
    } else {
        st.row_rhs[i]
    };

    let mut unfixed = [(0usize, 0.0_f64); 2];
    let mut cnt = 0usize;
    let mut shift = 0.0_f64;
    for (&j, &a_raw) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a_raw.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        let a = sign * a_raw;
        if st.is_fixed(j) {
            shift += a * st.fixed_val(j);
            continue;
        }
        if cnt >= 2 {
            return None;
        }
        unfixed[cnt] = (j, a);
        cnt += 1;
    }
    if cnt != 2 || unfixed[0].0 == unfixed[1].0 {
        return None;
    }

    let (c0, a0) = unfixed[0];
    let (c1, a1) = unfixed[1];
    let b0 = is_unfixed_bin01(st, c0);
    let b1 = is_unfixed_bin01(st, c1);
    let (z_col, a_z, b_col, a_b) = if b0 && !b1 {
        (c1, a1, c0, a0)
    } else if b1 && !b0 {
        (c0, a0, c1, a1)
    } else {
        return None;
    };

    let scale = a_z.abs();
    if scale < 1e-6 || !scale.is_finite() {
        return None;
    }
    let ab_norm = a_b / scale;
    let rhs_norm = (raw_rhs - shift) / scale;
    if !ab_norm.is_finite()
        || !rhs_norm.is_finite()
        || ab_norm.abs() < 1e-6
        || ab_norm.abs() > 1e9
        || rhs_norm.abs() > 1e12
    {
        return None;
    }

    let (lit, coeff, base_rhs) = if ab_norm > 0.0 {
        (lit_pos(b_col), ab_norm, rhs_norm)
    } else {
        (lit_neg(b_col), -ab_norm, rhs_norm - ab_norm)
    };
    if !base_rhs.is_finite() || base_rhs.abs() > 1e12 {
        return None;
    }
    let rhs_q = (base_rhs.clamp(-1e12, 1e12) * 1e4).round() as i64;
    Some(VubRow {
        row: i,
        z_col,
        z_pos: a_z > 0.0,
        rhs_q,
        base_rhs,
        lit,
        coeff,
    })
}

fn merge_vub_group(st: &mut PresolveState<'_>, group: &[VubRow], table: &CliqueTable) -> bool {
    let mut used = vec![false; group.len()];
    let mut changed = false;

    let mut clique_hits: Vec<(usize, usize)> = Vec::new();
    for (idx, v) in group.iter().enumerate() {
        if !st.active_rows[v.row] {
            used[idx] = true;
            continue;
        }
        for &cid in &table.lit_to_cliques[v.lit] {
            clique_hits.push((cid, idx));
        }
    }
    clique_hits.sort_unstable();

    let mut buckets: Vec<(usize, usize)> = Vec::new();
    let mut s = 0usize;
    while s < clique_hits.len() {
        let cid = clique_hits[s].0;
        let mut e = s + 1;
        while e < clique_hits.len() && clique_hits[e].0 == cid {
            e += 1;
        }
        if e - s >= 2 {
            buckets.push((e - s, s));
        }
        s = e;
    }
    buckets.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    for (len, start_idx) in buckets {
        let mut picked: Vec<usize> = Vec::new();
        let mut ref_rhs = 0.0_f64;
        for &(_, g_idx) in &clique_hits[start_idx..start_idx + len] {
            if used[g_idx] || picked.len() >= MAX_VUB_MERGE_LEN {
                continue;
            }
            let v = &group[g_idx];
            if picked.is_empty() {
                ref_rhs = v.base_rhs;
                picked.push(g_idx);
            } else if (v.base_rhs - ref_rhs).abs() <= 1e-9 * (1.0 + ref_rhs.abs())
                && picked
                    .iter()
                    .all(|&p| lit_var(group[p].lit) != lit_var(v.lit))
            {
                picked.push(g_idx);
            }
        }
        if picked.len() >= 2 {
            commit_vub_merge(st, group, &picked);
            for &p in &picked {
                used[p] = true;
            }
            changed = true;
        }
    }

    let rem: Vec<usize> = (0..group.len()).filter(|&i| !used[i]).collect();
    if rem.len() >= 2 && rem.len() <= 64 {
        for &seed in &rem {
            if used[seed] {
                continue;
            }
            let ref_rhs = group[seed].base_rhs;
            let mut picked = vec![seed];
            for &cand in &rem {
                if used[cand] || cand == seed || picked.len() >= MAX_VUB_MERGE_LEN {
                    continue;
                }
                let v = &group[cand];
                if (v.base_rhs - ref_rhs).abs() <= 1e-9 * (1.0 + ref_rhs.abs())
                    && picked
                        .iter()
                        .all(|&p| lits_conflict(group[p].lit, v.lit, table))
                {
                    picked.push(cand);
                }
            }
            if picked.len() >= 2 {
                commit_vub_merge(st, group, &picked);
                for &p in &picked {
                    used[p] = true;
                }
                changed = true;
            }
        }
    }

    changed
}

fn commit_vub_merge(st: &mut PresolveState<'_>, group: &[VubRow], picked: &[usize]) {
    let first = &group[picked[0]];
    let keep_row = first.row;
    let z_sign = if first.z_pos { 1.0 } else { -1.0 };
    let mut cols = Vec::with_capacity(picked.len() + 1);
    let mut vals = Vec::with_capacity(picked.len() + 1);
    cols.push(first.z_col);
    vals.push(z_sign);
    let mut rhs = first.base_rhs;

    for &idx in picked {
        let v = &group[idx];
        cols.push(lit_var(v.lit));
        if lit_is_neg(v.lit) {
            vals.push(-v.coeff);
            rhs -= v.coeff;
        } else {
            vals.push(v.coeff);
        }
    }

    st.row_cols[keep_row] = cols;
    st.row_vals[keep_row] = vals;
    st.row_lhs[keep_row] = f64::NEG_INFINITY;
    st.row_rhs[keep_row] = rhs;
    st.check_row_paranoia(keep_row, "presolve_clique_vub_le", "presolve_clique_vub_ge");

    for &idx in &picked[1..] {
        let r = group[idx].row;
        if st.active_rows[r] {
            st.active_rows[r] = false;
            st.stats.rows_removed += 1;
        }
    }
}

/// If `l1 => l2` (`l1` conflicts with `l2^1`) AND `l2 => l1` (`l1^1` conflicts with `l2`),
/// then `l1 == l2` globally; substitutes `x_j2 = offset + slope * x_j1` with zero fill-in.
pub(super) fn substitute_clique_equivalences(
    st: &mut PresolveState<'_>,
    table: &CliqueTable,
    budget: Budget,
) -> bool {
    let n = st.num_vars();
    let mut equivs: Vec<(usize, usize, f64, f64)> = Vec::new();
    for j1 in 0..n {
        if !is_unfixed_bin01(st, j1) {
            continue;
        }
        let l1 = lit_pos(j1);
        for &u in &table.adj[l1] {
            let l2 = u ^ 1;
            let j2 = lit_var(l2);
            if j2 <= j1 || !is_unfixed_bin01(st, j2) {
                continue;
            }
            if lits_conflict(l1 ^ 1, l2, table) {
                let (offset, slope) = if lit_is_neg(l2) {
                    (1.0, -1.0)
                } else {
                    (0.0, 1.0)
                };
                equivs.push((j2, j1, offset, slope));
            }
        }
    }
    if equivs.is_empty() {
        return false;
    }
    let Some(mut col_rows) = st.build_col_incidence_budgeted(usize::MAX, 1e-13, budget) else {
        return false;
    };
    let mut changed = false;
    for (elim, target, offset, slope) in equivs {
        if budget.is_time_exceeded() {
            break;
        }
        if st.substituted[elim]
            || st.substituted[target]
            || st.is_fixed(elim)
            || st.is_fixed(target)
        {
            continue;
        }
        let obj_e = st.work_obj[elim];
        if obj_e != 0.0 {
            st.obj_offset += obj_e * offset;
            st.work_obj[target] += obj_e * slope;
            st.work_obj[elim] = 0.0;
        }
        st.substituted[elim] = true;
        st.stats.vars_substituted += 1;
        let terms = vec![(target, slope)];
        st.substitute_col_in_rows(
            usize::MAX,
            elim,
            offset,
            &terms,
            &mut col_rows,
            Some(("presolve_clique_eq_le", "presolve_clique_eq_ge")),
        );
        st.postsolve_ops.push(PostsolveOp::Linear(LinearSub {
            elim_orig: elim,
            offset,
            terms,
        }));
        changed = true;
    }
    changed
}

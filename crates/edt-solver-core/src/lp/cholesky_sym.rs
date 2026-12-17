use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::lp::cholesky::CholeskyError;

pub(crate) const MAX_DENSE_COLS: usize = 64;
pub(crate) const MIN_DIAG_FLOOR: f64 = 1e-12;
pub(crate) const NONE: usize = usize::MAX;

/// Computes a deterministic fill-reducing Minimum-Degree permutation via quotient-graph absorption.
#[must_use]
pub fn order_mmd(m: usize, adj: &[Vec<usize>]) -> Vec<usize> {
    if m == 0 {
        return Vec::new();
    }
    let mut eliminated = vec![false; m];
    let mut var_adj: Vec<Vec<usize>> = adj.to_vec();
    let mut var_elems: Vec<Vec<usize>> = vec![Vec::new(); m];
    let mut elem_vars: Vec<Vec<usize>> = Vec::new();
    let mut elem_absorbed: Vec<bool> = Vec::new();
    let mut deg: Vec<usize> = adj.iter().map(Vec::len).collect();
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::with_capacity(m);
    for (v, &d) in deg.iter().enumerate() {
        heap.push(Reverse((d, v)));
    }
    let mut mark = vec![0u32; m];
    let mut stamp = 0u32;
    let mut perm = Vec::with_capacity(m);

    while perm.len() < m {
        let Some(Reverse((d, u))) = heap.pop() else {
            break;
        };
        if eliminated[u] || d != deg[u] {
            continue;
        }
        eliminated[u] = true;
        perm.push(u);

        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            mark.fill(0);
            stamp = 1;
        }
        mark[u] = stamp;

        let mut reach = Vec::new();
        for &w in &var_adj[u] {
            if !eliminated[w] && mark[w] != stamp {
                mark[w] = stamp;
                reach.push(w);
            }
        }
        var_adj[u].clear();
        for &e in &var_elems[u] {
            if elem_absorbed[e] {
                continue;
            }
            elem_absorbed[e] = true;
            for &w in &elem_vars[e] {
                if !eliminated[w] && mark[w] != stamp {
                    mark[w] = stamp;
                    reach.push(w);
                }
            }
            elem_vars[e].clear();
        }
        var_elems[u].clear();

        if reach.is_empty() {
            continue;
        }
        let e_new = elem_vars.len();
        let r_len = reach.len();
        elem_vars.push(reach);
        elem_absorbed.push(false);
        let rem_nodes = m.saturating_sub(perm.len() + 1);

        for idx in 0..r_len {
            let w = elem_vars[e_new][idx];
            var_adj[w].retain(|&x| !eliminated[x] && mark[x] != stamp);
            var_elems[w].retain(|&e| !elem_absorbed[e]);
            var_elems[w].push(e_new);

            let mut d_w = var_adj[w].len() + r_len.saturating_sub(1);
            for &e in &var_elems[w] {
                if e != e_new {
                    d_w += elem_vars[e].len().saturating_sub(1);
                }
            }
            d_w = d_w.min(rem_nodes);
            if d_w != deg[w] {
                deg[w] = d_w;
                heap.push(Reverse((d_w, w)));
            }
        }
    }
    perm
}

pub(crate) fn split_dense_columns(
    m: usize,
    n_cols: usize,
    col_starts: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    if m < 64 {
        return ((0..n_cols).collect(), Vec::new());
    }
    let thresh = (m / 8).clamp(32, 256);
    let mut dense_cands: Vec<(usize, usize)> = Vec::new();
    for j in 0..n_cols {
        let len = col_starts[j + 1] - col_starts[j];
        if len > thresh {
            dense_cands.push((len, j));
        }
    }
    dense_cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    dense_cands.truncate(MAX_DENSE_COLS);

    let mut is_dense = vec![false; n_cols];
    let mut dense_cols = Vec::with_capacity(dense_cands.len());
    for (_, j) in dense_cands {
        is_dense[j] = true;
        dense_cols.push(j);
    }
    dense_cols.sort_unstable();
    let sparse_cols: Vec<usize> = (0..n_cols).filter(|&j| !is_dense[j]).collect();
    (sparse_cols, dense_cols)
}

pub(crate) fn build_normal_adj(
    m: usize,
    sparse_cols: &[usize],
    col_starts: &[usize],
    col_rows: &[usize],
    max_factor_nnz: usize,
) -> Result<Vec<Vec<usize>>, CholeskyError> {
    let mut row_cols: Vec<Vec<usize>> = vec![Vec::new(); m];
    for (s_idx, &orig_c) in sparse_cols.iter().enumerate() {
        let start = col_starts[orig_c];
        let end = col_starts[orig_c + 1];
        if end - start <= 1 {
            continue;
        }
        for &r in &col_rows[start..end] {
            if r >= m {
                return Err(CholeskyError::InvalidDimensions);
            }
            row_cols[r].push(s_idx);
        }
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); m];
    let mut mark = vec![NONE; m];
    let mut total_edges = 0usize;
    let edge_cap = max_factor_nnz.saturating_mul(2);

    for r in 0..m {
        mark[r] = r;
        for &s_idx in &row_cols[r] {
            let orig_c = sparse_cols[s_idx];
            for &r2 in &col_rows[col_starts[orig_c]..col_starts[orig_c + 1]] {
                if mark[r2] != r {
                    mark[r2] = r;
                    adj[r].push(r2);
                }
            }
        }
        total_edges = total_edges.saturating_add(adj[r].len());
        if total_edges > edge_cap {
            return Err(CholeskyError::FactorTooLarge);
        }
    }
    Ok(adj)
}

pub(crate) struct SymbolicPattern {
    pub(crate) parent: Vec<usize>,
    pub(crate) l_col_starts: Vec<usize>,
    pub(crate) l_col_rows: Vec<usize>,
}

pub(crate) fn symbolic_etree_and_l(
    m: usize,
    perm: &[usize],
    inv_perm: &[usize],
    adj: &[Vec<usize>],
    max_factor_nnz: usize,
) -> Result<SymbolicPattern, CholeskyError> {
    let mut upper: Vec<Vec<usize>> = vec![Vec::new(); m];
    for k in 0..m {
        let orig = perm[k];
        for &nb in &adj[orig] {
            let p_nb = inv_perm[nb];
            if p_nb < k {
                upper[k].push(p_nb);
            }
        }
    }

    let mut parent = vec![NONE; m];
    let mut ancestor = vec![NONE; m];
    for (k, cols) in upper.iter().enumerate() {
        for &i in cols {
            let mut r = i;
            while r != NONE && r != k {
                let next = ancestor[r];
                ancestor[r] = k;
                if next == NONE {
                    parent[r] = k;
                }
                r = next;
            }
        }
    }

    let mut col_counts = vec![0usize; m];
    let mut flag = vec![NONE; m];
    let mut total_l_nnz = 0usize;
    for (k, cols) in upper.iter().enumerate() {
        flag[k] = k;
        for &i in cols {
            let mut j = i;
            while j != NONE && flag[j] != k {
                flag[j] = k;
                col_counts[j] += 1;
                total_l_nnz += 1;
                if total_l_nnz > max_factor_nnz {
                    return Err(CholeskyError::FactorTooLarge);
                }
                j = parent[j];
            }
        }
    }

    let mut l_col_starts = vec![0usize; m + 1];
    for j in 0..m {
        l_col_starts[j + 1] = l_col_starts[j] + col_counts[j];
    }
    let mut l_col_rows = vec![0usize; total_l_nnz];
    let mut cursor = l_col_starts[..m].to_vec();
    flag.fill(NONE);
    for (k, cols) in upper.iter().enumerate() {
        flag[k] = k;
        for &i in cols {
            let mut j = i;
            while j != NONE && flag[j] != k {
                flag[j] = k;
                l_col_rows[cursor[j]] = k;
                cursor[j] += 1;
                j = parent[j];
            }
        }
    }

    Ok(SymbolicPattern {
        parent,
        l_col_starts,
        l_col_rows,
    })
}

pub(crate) fn build_permuted_csc(
    sparse_cols: &[usize],
    inv_perm: &[usize],
    col_starts: &[usize],
    col_rows: &[usize],
    col_vals: &[f64],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut pa_starts = Vec::with_capacity(sparse_cols.len() + 1);
    pa_starts.push(0);
    let mut pa_rows = Vec::new();
    let mut pa_vals = Vec::new();
    let mut tmp: Vec<(usize, f64)> = Vec::new();

    for &orig_c in sparse_cols {
        tmp.clear();
        for pos in col_starts[orig_c]..col_starts[orig_c + 1] {
            tmp.push((inv_perm[col_rows[pos]], col_vals[pos]));
        }
        tmp.sort_unstable_by_key(|&(r, _)| r);
        for &(r, v) in &tmp {
            pa_rows.push(r);
            pa_vals.push(v);
        }
        pa_starts.push(pa_rows.len());
    }
    (pa_starts, pa_rows, pa_vals)
}

pub(crate) fn csc_to_csr(
    m: usize,
    col_starts: &[usize],
    col_rows: &[usize],
    col_vals: &[f64],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let n_s = col_starts.len().saturating_sub(1);
    let mut counts = vec![0usize; m];
    for &r in col_rows {
        counts[r] += 1;
    }
    let mut row_starts = vec![0usize; m + 1];
    for r in 0..m {
        row_starts[r + 1] = row_starts[r] + counts[r];
    }
    let nnz = col_rows.len();
    let mut row_cols = vec![0usize; nnz];
    let mut row_vals = vec![0.0_f64; nnz];
    let mut cursor = row_starts[..m].to_vec();
    for c in 0..n_s {
        for pos in col_starts[c]..col_starts[c + 1] {
            let r = col_rows[pos];
            let dst = cursor[r];
            row_cols[dst] = c;
            row_vals[dst] = col_vals[pos];
            cursor[r] += 1;
        }
    }
    (row_starts, row_cols, row_vals)
}

pub(crate) fn extract_dense_csc(
    dense_cols: &[usize],
    col_starts: &[usize],
    col_rows: &[usize],
    col_vals: &[f64],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut starts = Vec::with_capacity(dense_cols.len() + 1);
    starts.push(0);
    let mut rows = Vec::new();
    let mut vals = Vec::new();
    for &orig_c in dense_cols {
        rows.extend_from_slice(&col_rows[col_starts[orig_c]..col_starts[orig_c + 1]]);
        vals.extend_from_slice(&col_vals[col_starts[orig_c]..col_starts[orig_c + 1]]);
        starts.push(rows.len());
    }
    (starts, rows, vals)
}

pub(crate) fn dense_ldl_factor(
    k: usize,
    l: &mut [f64],
    d: &mut [f64],
) -> Result<(), CholeskyError> {
    for j in 0..k {
        let mut dj = l[j * k + j];
        for p in 0..j {
            let ljp = l[j * k + p];
            dj -= ljp * ljp * d[p];
        }
        if !dj.is_finite() {
            return Err(CholeskyError::NumericalFailure);
        }
        d[j] = dj.max(MIN_DIAG_FLOOR);
        l[j * k + j] = 1.0;
        for i in (j + 1)..k {
            let mut sum = l[i * k + j];
            for p in 0..j {
                sum -= l[i * k + p] * l[j * k + p] * d[p];
            }
            l[i * k + j] = sum / d[j];
        }
    }
    Ok(())
}

pub(crate) fn dense_ldl_solve(k: usize, l: &[f64], d: &[f64], rhs: &mut [f64]) {
    for i in 0..k {
        let mut sum = rhs[i];
        for j in 0..i {
            sum -= l[i * k + j] * rhs[j];
        }
        rhs[i] = sum;
    }
    for i in 0..k {
        rhs[i] /= d[i];
    }
    for i in (0..k).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..k {
            sum -= l[j * k + i] * rhs[j];
        }
        rhs[i] = sum;
    }
}

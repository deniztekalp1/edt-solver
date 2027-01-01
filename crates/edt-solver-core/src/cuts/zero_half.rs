//! Zero-Half ({0, 1/2}-CG) cut separator over 1-row, 2-row, and GF(2) tight-row combinations.

use crate::cuts::Cut;
use crate::cuts::pool::{CutContext, DenseAcc};
use crate::cuts::sep_kernel::{StampSet, is_eq_row, row_sides};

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

struct ZhEmitter<'a> {
    ctx: &'a CutContext<'a>,
    zh_rows: &'a [ZhRow],
    best_bound: &'a [Option<(bool, i64, f64)>],
    cut_acc: DenseAcc,
    int_vals: Vec<i64>,
    int_seen: StampSet,
    int_idx: Vec<usize>,
}

impl<'a> ZhEmitter<'a> {
    fn new(
        ctx: &'a CutContext<'a>,
        zh_rows: &'a [ZhRow],
        best_bound: &'a [Option<(bool, i64, f64)>],
    ) -> Self {
        let n = ctx.lp.num_cols;
        Self {
            ctx,
            zh_rows,
            best_bound,
            cut_acc: DenseAcc::new(n),
            int_vals: vec![0; n],
            int_seen: StampSet::new(n),
            int_idx: Vec::new(),
        }
    }

    fn emit(&mut self, row_ids: &[usize], out_cuts: &mut Vec<Cut>) {
        self.int_seen.clear();
        self.int_idx.clear();
        let mut sum_rhs = 0i64;
        for &rid in row_ids {
            let row = &self.zh_rows[rid];
            sum_rhs = sum_rhs.saturating_add(row.rhs);
            for (&c, &a) in row.cols.iter().zip(row.coeffs.iter()) {
                if self.int_seen.insert(c) {
                    self.int_vals[c] = a;
                    self.int_idx.push(c);
                } else {
                    self.int_vals[c] = self.int_vals[c].saturating_add(a);
                }
            }
        }
        if sum_rhs.abs() > 1_000_000_000 {
            return;
        }

        let mut shifted_rhs = sum_rhs;
        for &c in &self.int_idx {
            let a = self.int_vals[c];
            if a == 0 {
                continue;
            }
            let Some((_, b_int, _)) = self.best_bound[c] else {
                return;
            };
            shifted_rhs = shifted_rhs.saturating_sub(a.saturating_mul(b_int));
        }
        if shifted_rhs.rem_euclid(2) == 0 {
            return;
        }

        let mut rhs_x = shifted_rhs.div_euclid(2) as f64;
        self.cut_acc.clear();
        for &c in &self.int_idx {
            let a = self.int_vals[c];
            if a == 0 {
                continue;
            }
            let Some((use_ub, b_int, _)) = self.best_bound[c] else {
                return;
            };
            let coeff = if use_ub {
                -(-a).div_euclid(2)
            } else {
                a.div_euclid(2)
            };
            rhs_x += (coeff as f64) * (b_int as f64);
            if coeff != 0 {
                self.cut_acc.add(c, coeff as f64);
            }
        }

        if let Some(cut) = self.ctx.finalize_cut(&self.cut_acc, rhs_x) {
            out_cuts.push(cut);
        }
    }
}

/// Separates Zero-Half (`{0, 1/2}`-CG) cuts from 1-row, 2-row, and GF(2) tight-row combinations.
pub(super) fn separate_zero_half_cuts(ctx: &CutContext<'_>, out: &mut Vec<Cut>) {
    let best_bound = compute_best_int_bounds(ctx);
    let zh_rows = collect_zh_rows(ctx, &best_bound);
    crate::work::add((ctx.lp.num_cols + ctx.orig_num_rows + zh_rows.len() * 8).max(1) as u64);
    if zh_rows.is_empty() {
        return;
    }

    let mut emitter = ZhEmitter::new(ctx, &zh_rows, &best_bound);

    for (rid, row) in zh_rows.iter().enumerate() {
        if row.shifted_rhs_odd {
            let odd_dist: f64 = row
                .odd_cols
                .iter()
                .filter_map(|&c| best_bound[c].map(|(_, _, d)| d))
                .sum();
            if row.slack + odd_dist < 0.98 {
                emitter.emit(&[rid], out);
            }
        }
    }

    separate_zh_pairs(ctx.lp.num_cols, &zh_rows, &best_bound, &mut emitter, out);
    separate_zh_gf2(ctx, &zh_rows, &best_bound, &mut emitter, out);
}

#[inline]
fn int_bound_cand(b: f64, x: f64, is_ub: bool) -> Option<(bool, i64, f64)> {
    (b.is_finite() && (b - b.round()).abs() <= 1e-9 && b.abs() <= 1e9).then(|| {
        let d = if is_ub { b - x } else { x - b }.max(0.0);
        (is_ub, b.round() as i64, d)
    })
}

fn compute_best_int_bounds(ctx: &CutContext<'_>) -> Vec<Option<(bool, i64, f64)>> {
    let lp = ctx.lp;
    (0..lp.num_cols)
        .map(|j| {
            if !ctx.is_int[j] {
                return None;
            }
            let x = ctx.primal[j];
            match (
                int_bound_cand(lp.col_lb[j], x, false),
                int_bound_cand(lp.col_ub[j], x, true),
            ) {
                (Some(lo), Some(hi)) => Some(if lo.2 <= hi.2 { lo } else { hi }),
                (lo, hi) => lo.or(hi),
            }
        })
        .collect()
}

fn collect_zh_rows(ctx: &CutContext<'_>, best_bound: &[Option<(bool, i64, f64)>]) -> Vec<ZhRow> {
    let lp = ctx.lp;
    let mut zh_rows = Vec::new();
    for r in 0..ctx.orig_num_rows {
        let (start, end) = (lp.row_starts[r], lp.row_starts[r + 1]);
        let len = end - start;
        if !ctx.row_is_int_slack[r] || len == 0 || len > 64 {
            continue;
        }
        let mut act = 0.0_f64;
        if (start..end).any(|pos| {
            let (c, a) = (lp.row_cols[pos], lp.row_vals[pos]);
            act += a * ctx.primal[c];
            best_bound[c].is_none() || a.abs() > 1e7
        }) {
            continue;
        }

        for (dir, sign, raw_rhs) in row_sides(lp, r) {
            if !raw_rhs.is_finite() || raw_rhs.abs() > 1e9 {
                continue;
            }
            let slack = raw_rhs - sign * act;
            if slack > 0.85 {
                continue;
            }
            let rhs_int = (raw_rhs + 1e-7).floor() as i64;
            let (mut cols, mut coeffs, mut odd_cols) =
                (Vec::with_capacity(len), Vec::with_capacity(len), Vec::new());
            let mut parity = rhs_int.rem_euclid(2) as u8;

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
                        parity ^= 1;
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
                shifted_rhs_odd: parity == 1,
            });
            if zh_rows.len() >= 1500 {
                return zh_rows;
            }
        }
    }
    zh_rows
}

fn separate_zh_pairs(
    num_cols: usize,
    zh_rows: &[ZhRow],
    best_bound: &[Option<(bool, i64, f64)>],
    emitter: &mut ZhEmitter<'_>,
    out: &mut Vec<Cut>,
) {
    let mut col_to_odd_rows: Vec<Vec<usize>> = vec![Vec::new(); num_cols];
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
        for i in 0..rows_for_col.len() {
            let r1 = rows_for_col[i];
            for &r2 in &rows_for_col[i + 1..] {
                if zh_rows[r1].shifted_rhs_odd == zh_rows[r2].shifted_rhs_odd
                    || zh_rows[r1].slack + zh_rows[r2].slack >= 0.95
                {
                    continue;
                }
                emitter.emit(&[r1, r2], out);
                pairs_checked += 1;
                if pairs_checked >= 600 {
                    return;
                }
            }
        }
    }
}

fn separate_zh_gf2(
    ctx: &CutContext<'_>,
    zh_rows: &[ZhRow],
    best_bound: &[Option<(bool, i64, f64)>],
    emitter: &mut ZhEmitter<'_>,
    out: &mut Vec<Cut>,
) {
    let (lp, n) = (ctx.lp, ctx.lp.num_cols);
    let tight_ids: Vec<usize> = zh_rows
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            r.slack <= 1e-4
                && !r.odd_cols.is_empty()
                && !(is_eq_row(lp, r.orig_row) && r.is_negated)
        })
        .map(|(id, _)| id)
        .take(200)
        .collect();
    if tight_ids.len() < 3 {
        return;
    }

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
    if frac_cols.is_empty() {
        return;
    }

    let mut col_to_bit = vec![usize::MAX; n];
    for (bit, &(c, _)) in frac_cols.iter().enumerate() {
        col_to_bit[c] = bit;
    }

    let mut basis_rows: Vec<(u128, bool, Vec<usize>)> = tight_ids
        .iter()
        .map(|&rid| {
            let bits = zh_rows[rid]
                .odd_cols
                .iter()
                .filter(|&&c| col_to_bit[c] < 128)
                .map(|&c| 1u128 << col_to_bit[c])
                .fold(0u128, |acc, m| acc ^ m);
            (bits, zh_rows[rid].shifted_rhs_odd, vec![rid])
        })
        .collect();

    let mut pivot_row = 0usize;
    for bit in 0..frac_cols.len() {
        let mask = 1u128 << bit;
        let Some(p) = (pivot_row..basis_rows.len()).find(|&r| (basis_rows[r].0 & mask) != 0) else {
            continue;
        };
        basis_rows.swap(pivot_row, p);
        let (p_bits, p_par, p_src) = basis_rows[pivot_row].clone();

        for (r, row) in basis_rows.iter_mut().enumerate() {
            if r == pivot_row || (row.0 & mask) == 0 || row.2.len() + p_src.len() > 8 {
                continue;
            }
            row.0 ^= p_bits;
            row.1 ^= p_par;
            for &s in &p_src {
                if let Some(pos) = row.2.iter().position(|&x| x == s) {
                    row.2.swap_remove(pos);
                } else {
                    row.2.push(s);
                }
            }
        }
        pivot_row += 1;
    }

    for &(bits, odd_rhs, ref src) in basis_rows
        .iter()
        .filter(|&&(bits, odd_rhs, ref src)| bits == 0 && odd_rhs && (2..=8).contains(&src.len()))
        .take(40)
    {
        let _ = (bits, odd_rhs);
        emitter.emit(src, out);
    }
}

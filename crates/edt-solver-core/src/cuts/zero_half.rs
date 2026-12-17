//! Zero-Half ({0, 1/2}-CG) cut separator over 1-row, 2-row, and GF(2) tight-row combinations.

use crate::cuts::Cut;
use crate::cuts::pool::{CutContext, DenseAcc};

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

struct IntAcc {
    vals: Vec<i64>,
    mark: Vec<u32>,
    idx: Vec<usize>,
    stamp: u32,
}

impl IntAcc {
    fn new(len: usize) -> Self {
        Self {
            vals: vec![0; len],
            mark: vec![0; len],
            idx: Vec::new(),
            stamp: 1,
        }
    }

    fn clear(&mut self) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.mark.fill(0);
            self.stamp = 1;
        }
        self.idx.clear();
    }

    #[inline]
    fn add_saturating(&mut self, col: usize, val: i64) {
        if self.mark[col] == self.stamp {
            self.vals[col] = self.vals[col].saturating_add(val);
        } else {
            self.mark[col] = self.stamp;
            self.vals[col] = val;
            self.idx.push(col);
        }
    }
}

struct ZhEmitter<'a> {
    ctx: &'a CutContext<'a>,
    zh_rows: &'a [ZhRow],
    best_bound: &'a [Option<(bool, i64, f64)>],
    cut_acc: DenseAcc,
    int_acc: IntAcc,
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
            int_acc: IntAcc::new(n),
        }
    }

    fn emit(&mut self, row_ids: &[usize], out_cuts: &mut Vec<Cut>) {
        self.int_acc.clear();
        let mut sum_rhs = 0i64;
        for &rid in row_ids {
            let row = &self.zh_rows[rid];
            sum_rhs = sum_rhs.saturating_add(row.rhs);
            for (&c, &a) in row.cols.iter().zip(row.coeffs.iter()) {
                self.int_acc.add_saturating(c, a);
            }
        }
        if sum_rhs.abs() > 1_000_000_000 {
            return;
        }

        let mut shifted_rhs = sum_rhs;
        for &c in &self.int_acc.idx {
            let a = self.int_acc.vals[c];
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
        for &c in &self.int_acc.idx {
            let a = self.int_acc.vals[c];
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
    let base_work = (ctx.lp.num_cols + ctx.orig_num_rows + zh_rows.len() * 8).max(1) as u64;
    crate::work::add(base_work);
    if zh_rows.is_empty() {
        return;
    }

    let mut emitter = ZhEmitter::new(ctx, &zh_rows, &best_bound);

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
            emitter.emit(&[rid], out);
        }
    }

    // 2. Two-row {0, 1/2} cuts sharing a fractional odd column.
    separate_zh_pairs(ctx.lp.num_cols, &zh_rows, &best_bound, &mut emitter, out);

    // 3. Multi-row GF(2) elimination on near-tight integer rows.
    separate_zh_gf2(ctx, &zh_rows, &best_bound, &mut emitter, out);
}

fn compute_best_int_bounds(ctx: &CutContext<'_>) -> Vec<Option<(bool, i64, f64)>> {
    let lp = ctx.lp;
    let mut best_bound = vec![None; lp.num_cols];
    for j in 0..lp.num_cols {
        if !ctx.is_int[j] {
            continue;
        }
        let l = lp.col_lb[j];
        let u = lp.col_ub[j];
        let x = ctx.primal[j];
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
    best_bound
}

fn collect_zh_rows(ctx: &CutContext<'_>, best_bound: &[Option<(bool, i64, f64)>]) -> Vec<ZhRow> {
    let lp = ctx.lp;
    let mut zh_rows = Vec::new();
    for r in 0..ctx.orig_num_rows {
        if !ctx.row_is_int_slack[r] {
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
            act += a * ctx.primal[c];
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
        if rows_for_col.len() < 2 {
            continue;
        }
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
    let lp = ctx.lp;
    let n = lp.num_cols;
    let tight_ids: Vec<usize> = zh_rows
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            if r.slack > 1e-4 || r.odd_cols.is_empty() {
                return false;
            }
            let is_eq = lp.row_lhs[r.orig_row].is_finite()
                && lp.row_rhs[r.orig_row].is_finite()
                && (lp.row_rhs[r.orig_row] - lp.row_lhs[r.orig_row]).abs() <= 1e-9;
            !(is_eq && r.is_negated)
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

    let mut basis_rows: Vec<(u64, u64, bool, Vec<usize>)> = Vec::with_capacity(tight_ids.len());
    for &rid in &tight_ids {
        let (mut lo, mut hi) = (0u64, 0u64);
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
        let Some(p) = (pivot_row..basis_rows.len())
            .find(|&r| (basis_rows[r].0 & mask_lo) != 0 || (basis_rows[r].1 & mask_hi) != 0)
        else {
            continue;
        };
        basis_rows.swap(pivot_row, p);
        let (p_lo, p_hi, p_par, p_src) = basis_rows[pivot_row].clone();

        for (r, row) in basis_rows.iter_mut().enumerate() {
            if r == pivot_row || ((row.0 & mask_lo) == 0 && (row.1 & mask_hi) == 0) {
                continue;
            }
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
        pivot_row += 1;
    }

    let mut gf2_emitted = 0usize;
    for &(lo, hi, odd_rhs, ref src) in &basis_rows {
        if lo == 0 && hi == 0 && odd_rhs && src.len() >= 2 && src.len() <= 8 {
            emitter.emit(src, out);
            gf2_emitted += 1;
            if gf2_emitted >= 40 {
                break;
            }
        }
    }
}

//! Primal-exact row dominance (set-covering, subset-partitioning, general subset-support)
//! and dual-valid column dominance (Bloom-filtered binary cover and equality-sharing columns).

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::BOUND_TOL;
use crate::presolve::bound_side::{
    BoundSide, col_entries_hash, collect_unfixed_row_terms, one_sided_lock_side, push_unique_entry,
    term_min,
};
use crate::presolve::state::{
    PassResult, PresolveState, RowActivity, get_row_act, is_sorted_subset,
};
use crate::problem::VarType;
use std::cmp::Ordering;

const MAX_ROW_DOM_WORK: usize = 2_500_000;
const MAX_COVER_ROW_LEN: usize = 64;
const MAX_PART_SUB_LEN: usize = 256;
const MAX_PART_SUPER_LEN: usize = 2_048;
const MAX_GEN_DOM_SUPER_LEN: usize = 32;
const MAX_GEN_DOM_SUB_LEN: usize = 16;
const MAX_GEN_DOM_COL_DEG: usize = 256;
const MAX_DOM_WORK: usize = 5_000_000;
const MAX_EQ_DOM_BUCKET: usize = 256;

#[inline]
fn bloom_sig(cols: impl IntoIterator<Item = usize>) -> u64 {
    cols.into_iter()
        .fold(0u64, |acc, c| acc | (1u64 << (c & 63)))
}

/// Pass D2: Eliminates redundant/subset-partitioning rows (primal-exact) and
/// subset-dominated binary/equality-sharing columns (dual-valid, witness-verified under paranoia).
pub(super) fn run_dominated_rows_and_cols(
    st: &mut PresolveState<'_>,
    budget: Budget,
) -> PassResult {
    let mut changed = eliminate_dominated_covering_rows(st, budget);
    if !budget.is_time_exceeded() && !eliminate_subset_partition_rows(st, budget).fold(&mut changed)
    {
        return PassResult::Infeasible;
    }
    if !budget.is_time_exceeded() {
        changed |= eliminate_dominated_general_rows(st, budget);
    }
    if !budget.is_time_exceeded() {
        changed |= eliminate_dominated_cols(st, budget);
    }
    if !budget.is_time_exceeded() {
        changed |= eliminate_eq_dominated_cols(st, budget);
    }
    PassResult::from_bool(changed)
}

// ---------- Primal-exact row dominance ----------

fn eliminate_dominated_covering_rows(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let (m, n) = (st.active_rows.len(), st.num_vars());
    if m < 2 || n == 0 {
        return false;
    }
    let mut cover_rows: Vec<(usize, u64, Vec<usize>)> = Vec::new();
    let mut col_cover_rows: Vec<Vec<usize>> = vec![Vec::new(); n];

    for i in 0..m {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return false;
        }
        if !st.active_rows[i] || st.row_rhs[i].is_finite() || !st.row_lhs[i].is_finite() {
            continue;
        }
        let (mut cols, mut shift, mut ok) = (Vec::new(), 0.0_f64, true);
        for (&j, &a) in st.row_cols[i].iter().zip(&st.row_vals[i]) {
            if a.abs() <= 1e-13 || st.substituted[j] {
                continue;
            }
            if st.is_fixed(j) {
                shift += a * st.fixed_val(j);
            } else if (a - 1.0).abs() > 1e-9 || st.lb[j] < -1e-9 {
                ok = false;
                break;
            } else {
                cols.push(j);
            }
        }
        if !ok || cols.is_empty() || ((st.row_lhs[i] - shift) - 1.0).abs() > 1e-9 {
            continue;
        }
        cols.sort_unstable();
        cols.dedup();
        let sig = bloom_sig(cols.iter().copied());
        let entry_idx = cover_rows.len();
        for &c in &cols {
            col_cover_rows[c].push(entry_idx);
        }
        cover_rows.push((i, sig, cols));
    }
    if cover_rows.len() < 2 {
        return false;
    }

    let mut order: Vec<usize> = (0..cover_rows.len())
        .filter(|&idx| cover_rows[idx].2.len() <= MAX_COVER_ROW_LEN)
        .collect();
    order.sort_by_key(|&idx| (cover_rows[idx].2.len(), cover_rows[idx].0));

    let (mut work, mut changed) = (0usize, false);
    for idx1 in order {
        if work >= MAX_ROW_DOM_WORK || budget.is_time_exceeded() {
            break;
        }
        let (r1, sig1, ref s1) = cover_rows[idx1];
        if !st.active_rows[r1] {
            continue;
        }
        let Some(&pivot_c) = s1.iter().min_by_key(|&&c| col_cover_rows[c].len()) else {
            continue;
        };
        for &idx2 in &col_cover_rows[pivot_c] {
            let (r2, sig2, ref s2) = cover_rows[idx2];
            if idx2 == idx1
                || !st.active_rows[r2]
                || s2.len() < s1.len()
                || (s2.len() == s1.len() && r2 < r1)
            {
                continue;
            }
            work += 1;
            if (sig2 & sig1) == sig1 && {
                work += s1.len();
                is_sorted_subset(s1, s2)
            } {
                st.active_rows[r2] = false;
                st.stats.rows_removed += 1;
                changed = true;
            }
        }
    }
    changed
}

struct UnitBoundRow {
    row: usize,
    negated: bool,
    bound: f64,
    sig: u64,
    cols: Vec<usize>,
}

fn parse_unit_bound_row(st: &PresolveState<'_>, i: usize) -> Option<(bool, f64, u64, Vec<usize>)> {
    let (mut sign, mut shift, mut cols) = (0.0_f64, 0.0_f64, Vec::new());
    for (&j, &a) in st.row_cols[i].iter().zip(&st.row_vals[i]) {
        if a.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        if st.is_fixed(j) {
            shift += a * st.fixed_val(j);
            continue;
        }
        if !st.lb[j].is_finite() || cols.len() >= MAX_PART_SUPER_LEN {
            return None;
        }
        if sign == 0.0 {
            sign = a.signum();
        }
        if (a - sign).abs() > 1e-11 {
            return None;
        }
        cols.push(j);
    }
    if cols.is_empty() {
        return None;
    }
    cols.sort_unstable();
    if cols.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }
    let sig = bloom_sig(cols.iter().copied());
    Some((sign < 0.0, shift, sig, cols))
}

type UnitRowTables = (Vec<UnitBoundRow>, Vec<UnitBoundRow>, Vec<Vec<usize>>);

fn collect_unit_bound_rows(st: &PresolveState<'_>, budget: Budget) -> Option<UnitRowTables> {
    let (mut lb_rows, mut ub_rows, mut col_ub) =
        (Vec::new(), Vec::new(), vec![Vec::new(); st.num_vars()]);
    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return None;
        }
        let (has_lhs, has_rhs) = (st.row_lhs[i].is_finite(), st.row_rhs[i].is_finite());
        if !st.active_rows[i] || (!has_lhs && !has_rhs) {
            continue;
        }
        let Some((negated, shift, sig, cols)) = parse_unit_bound_row(st, i) else {
            continue;
        };
        let sign = BoundSide::from_is_ub(!negated).sign();
        let side_val = |side: BoundSide| {
            let b = side.flip_if(negated).row_bound(st, i);
            b.is_finite().then_some(sign * (b - shift))
        };
        if let Some(lb_b) = side_val(BoundSide::Lower)
            && cols.len() <= MAX_PART_SUB_LEN
        {
            lb_rows.push(UnitBoundRow {
                row: i,
                negated,
                bound: lb_b,
                sig,
                cols: cols.clone(),
            });
        }
        if let Some(bound) = side_val(BoundSide::Upper)
            && cols.len() >= 2
        {
            let ub_idx = ub_rows.len();
            for &c in &cols {
                col_ub[c].push(ub_idx);
            }
            ub_rows.push(UnitBoundRow {
                row: i,
                negated,
                bound,
                sig,
                cols,
            });
        }
    }
    Some((lb_rows, ub_rows, col_ub))
}

fn eliminate_subset_partition_rows(st: &mut PresolveState<'_>, budget: Budget) -> PassResult {
    if st.active_rows.len() < 2 || st.num_vars() == 0 {
        return PassResult::Unchanged;
    }
    let Some((mut lb_rows, ub_rows, col_ub)) = collect_unit_bound_rows(st, budget) else {
        return PassResult::Unchanged;
    };
    if lb_rows.is_empty() || ub_rows.is_empty() {
        return PassResult::Unchanged;
    }
    lb_rows.sort_by_key(|r| (r.cols.len(), r.row));

    let (mut work, mut changed) = (0usize, false);
    for r1 in &lb_rows {
        if work >= MAX_ROW_DOM_WORK || budget.is_time_exceeded() {
            break;
        }
        let Some(&pivot_c) = st.active_rows[r1.row]
            .then(|| r1.cols.iter().min_by_key(|&&c| col_ub[c].len()))
            .flatten()
        else {
            continue;
        };
        for &ub_idx in &col_ub[pivot_c] {
            let r2 = &ub_rows[ub_idx];
            if r2.row == r1.row || !st.active_rows[r2.row] || r2.cols.len() <= r1.cols.len() {
                continue;
            }
            work += 1;
            if (r2.sig & r1.sig) != r1.sig {
                continue;
            }
            work += r2.cols.len();
            let Some(diff_lb) = strict_subset_diff_lb_sum(st, &r1.cols, &r2.cols) else {
                continue;
            };
            let slack = (r2.bound - r1.bound) - diff_lb;
            let scale = 1.0 + r2.bound.abs() + r1.bound.abs() + diff_lb.abs();
            if slack < -1e-5 * scale {
                return PassResult::Infeasible;
            }
            if slack <= 1e-10 * scale {
                if !apply_subset_partition_pair(st, r1, r2) {
                    return PassResult::Infeasible;
                }
                changed = true;
            }
        }
    }
    PassResult::from_bool(changed)
}

fn apply_subset_partition_pair(
    st: &mut PresolveState<'_>,
    r1: &UnitBoundRow,
    r2: &UnitBoundRow,
) -> bool {
    let mut p1 = 0usize;
    for &c2 in &r2.cols {
        if p1 < r1.cols.len() && r1.cols[p1] == c2 {
            p1 += 1;
            continue;
        }
        let lb = st.lb[c2];
        if lb > st.ub[c2] + BOUND_TOL {
            return false;
        }
        if st.ub[c2] > lb + BOUND_TOL {
            if let Some(dbg) = st.debug_sol.as_ref() {
                dbg.check_var_bound(ColIdx(c2 as u32), lb, lb, "presolve_subset_partition");
            }
            st.ub[c2] = lb;
            st.stats.bounds_tightened += 1;
        }
    }
    let tight_side = BoundSide::from_is_ub(!r1.negated);
    let src_val = tight_side.flip().row_bound(st, r1.row);
    let dst_val = tight_side.row_bound(st, r1.row);
    if !dst_val.is_finite() || tight_side.is_tighter(src_val, dst_val, 0.0) {
        *tight_side.row_bound_mut(st, r1.row) = src_val;
        st.check_row_paranoia(r1.row, "presolve_subset_part_le", "presolve_subset_part_ge");
    }
    st.active_rows[r2.row] = false;
    st.stats.rows_removed += 1;
    true
}

fn strict_subset_diff_lb_sum(st: &PresolveState<'_>, sub: &[usize], sup: &[usize]) -> Option<f64> {
    if sup.len() <= sub.len() {
        return None;
    }
    let (mut p1, mut diff_lb) = (0usize, 0.0_f64);
    for &c2 in sup {
        if p1 < sub.len() && sub[p1] == c2 {
            p1 += 1;
        } else {
            let lb = st.lb[c2];
            if !lb.is_finite() {
                return None;
            }
            diff_lb += lb;
        }
    }
    (p1 == sub.len()).then_some(diff_lb)
}

struct GenRowSide {
    row: usize,
    is_one_sided: bool,
    sig: u64,
    rhs: f64,
    terms: Vec<(usize, f64)>,
}

fn collect_general_row_sides(
    st: &PresolveState<'_>,
    budget: Budget,
) -> Option<(Vec<GenRowSide>, Vec<Vec<usize>>)> {
    let (mut sides, mut col_sides) = (Vec::new(), vec![Vec::new(); st.num_vars()]);
    let mut push_side = |side: GenRowSide| {
        let idx = sides.len();
        for &(c, _) in &side.terms {
            if col_sides[c].len() < MAX_GEN_DOM_COL_DEG {
                col_sides[c].push(idx);
            }
        }
        sides.push(side);
    };
    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return None;
        }
        let (has_lhs, has_rhs) = (st.row_lhs[i].is_finite(), st.row_rhs[i].is_finite());
        let one_sided = has_lhs != has_rhs;
        if !st.active_rows[i] || (!one_sided && !st.is_eq_row(i, 1e-11)) {
            continue;
        }
        let mut terms = Vec::new();
        let Some(shift) = collect_unfixed_row_terms(st, i, MAX_GEN_DOM_SUPER_LEN, &mut terms)
        else {
            continue;
        };
        if terms.len() < 2 {
            continue;
        }
        terms.sort_unstable_by_key(|&(c, _)| c);
        if terms.windows(2).any(|w| w[0].0 == w[1].0) {
            continue;
        }
        let sig = bloom_sig(terms.iter().map(|&(c, _)| c));
        for side in [BoundSide::Upper, BoundSide::Lower] {
            let b = side.row_bound(st, i);
            if b.is_finite() {
                let s = side.sign();
                push_side(GenRowSide {
                    row: i,
                    is_one_sided: one_sided,
                    sig,
                    rhs: s * (b - shift),
                    terms: terms.iter().map(|&(c, a)| (c, s * a)).collect(),
                });
            }
        }
    }
    Some((sides, col_sides))
}

fn eliminate_dominated_general_rows(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    if st.active_rows.len() < 2 || st.num_vars() == 0 {
        return false;
    }
    let Some((sides, col_sides)) = collect_general_row_sides(st, budget) else {
        return false;
    };
    if sides.len() < 2 {
        return false;
    }
    let (mut work, mut changed) = (0usize, false);
    for (idx2, s2) in sides.iter().enumerate() {
        if work >= MAX_ROW_DOM_WORK || budget.is_time_exceeded() {
            break;
        }
        let Some(&(piv_c, _)) =
            (s2.is_one_sided && s2.terms.len() <= MAX_GEN_DOM_SUB_LEN && st.active_rows[s2.row])
                .then(|| s2.terms.iter().min_by_key(|&&(c, _)| col_sides[c].len()))
                .flatten()
        else {
            continue;
        };
        if col_sides[piv_c].len() >= MAX_GEN_DOM_COL_DEG {
            continue;
        }
        for &idx1 in &col_sides[piv_c] {
            let s1 = &sides[idx1];
            if idx1 == idx2
                || s1.row == s2.row
                || !st.active_rows[s1.row]
                || s1.terms.len() <= s2.terms.len()
            {
                continue;
            }
            work += 1;
            if (s1.sig & s2.sig) == s2.sig && {
                work += s1.terms.len();
                general_row_implies(st, s1, s2)
            } {
                st.active_rows[s2.row] = false;
                st.stats.rows_removed += 1;
                changed = true;
                break;
            }
        }
    }
    changed
}

fn general_row_implies(st: &PresolveState<'_>, s1: &GenRowSide, s2: &GenRowSide) -> bool {
    let (mut scale, mut min_extra, mut p2) = (None::<f64>, 0.0_f64, 0usize);
    for &(c1, a1) in &s1.terms {
        if p2 < s2.terms.len() && s2.terms[p2].0 == c1 {
            let b2 = s2.terms[p2].1;
            if let Some(sc) = scale {
                if (a1 - sc * b2).abs() > 1e-9 * (1.0 + a1.abs()) {
                    return false;
                }
            } else {
                let sc = a1 / b2;
                if !sc.is_finite() || !(1e-9..=1e9).contains(&sc) {
                    return false;
                }
                scale = Some(sc);
            }
            p2 += 1;
        } else {
            let term = term_min(a1, st.lb[c1], st.ub[c1]);
            if !term.is_finite() {
                return false;
            }
            min_extra += term;
        }
    }
    let Some(sc) = scale.filter(|_| p2 == s2.terms.len()) else {
        return false;
    };
    let implied_rhs = (s1.rhs - min_extra) / sc;
    implied_rhs.is_finite() && implied_rhs <= s2.rhs + 1e-9 * (1.0 + s2.rhs.abs())
}

// ---------- Dual-valid column dominance ----------

struct CoverColTables {
    entries: [Vec<Vec<(usize, f64)>>; 2],
    down_row_cols: Vec<Vec<usize>>,
    sigs: [Vec<u64>; 2],
    is_cover_bin: Vec<bool>,
    cover_bins: Vec<usize>,
}

fn build_cover_col_tables(st: &PresolveState<'_>, budget: Budget) -> Option<CoverColTables> {
    let (n, m) = (st.num_vars(), st.active_rows.len());
    let mut entries = [vec![Vec::new(); n], vec![Vec::new(); n]];
    let (mut col_invalid, mut down_row_cols) = (vec![false; n], vec![Vec::new(); m]);
    for i in 0..m {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return None;
        }
        if !st.active_rows[i] {
            continue;
        }
        let (has_lhs, has_rhs) = (st.row_lhs[i].is_finite(), st.row_rhs[i].is_finite());
        for (&j, &a) in st.row_cols[i].iter().zip(&st.row_vals[i]) {
            if a.abs() <= 1e-13 || st.substituted[j] || st.is_fixed(j) {
                continue;
            }
            if has_lhs && has_rhs {
                col_invalid[j] = true;
                continue;
            }
            let side = one_sided_lock_side(has_rhs, a);
            let before = entries[side.idx()][j].len();
            push_unique_entry(&mut entries[side.idx()][j], i, a.abs(), &mut col_invalid[j]);
            if side == BoundSide::Lower && entries[0][j].len() > before {
                down_row_cols[i].push(j);
            }
        }
    }
    let (mut sigs, mut is_cover_bin, mut cover_bins) =
        ([vec![0u64; n], vec![0u64; n]], vec![false; n], Vec::new());
    for j in 0..n {
        if !st.substituted[j]
            && !st.is_fixed(j)
            && !col_invalid[j]
            && !entries[0][j].is_empty()
            && st.var_types[j] == VarType::Binary
            && st.lb[j].abs() <= 1e-9
            && (st.ub[j] - 1.0).abs() <= 1e-9
        {
            sigs[0][j] = bloom_sig(entries[0][j].iter().map(|&(r, _)| r));
            sigs[1][j] = bloom_sig(entries[1][j].iter().map(|&(r, _)| r));
            is_cover_bin[j] = true;
            cover_bins.push(j);
        }
    }
    Some(CoverColTables {
        entries,
        down_row_cols,
        sigs,
        is_cover_bin,
        cover_bins,
    })
}

fn eliminate_dominated_cols(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let (n, m) = (st.num_vars(), st.active_rows.len());
    if n < 2 || m == 0 {
        return false;
    }
    let obj_sign = st.obj_sign();
    let Some(mut t) = build_cover_col_tables(st, budget) else {
        return false;
    };
    if t.cover_bins.len() < 2 {
        return false;
    }
    let (down_entries, up_entries) = (&t.entries[0], &t.entries[1]);
    let (down_sig, up_sig) = (&t.sigs[0], &t.sigs[1]);
    t.cover_bins.sort_by(|&a, &b| {
        down_entries[a]
            .len()
            .cmp(&down_entries[b].len())
            .then_with(|| up_entries[b].len().cmp(&up_entries[a].len()))
            .then_with(|| (obj_sign * st.work_obj[b]).total_cmp(&(obj_sign * st.work_obj[a])))
            .then_with(|| a.cmp(&b))
    });

    let (mut row_acts, mut work, mut changed) = (vec![None; m], 0usize, false);
    for j2 in t.cover_bins {
        if work >= MAX_DOM_WORK || budget.is_time_exceeded() {
            break;
        }
        let c2 = obj_sign * st.work_obj[j2];
        if st.is_fixed(j2) || c2 < -1e-11 {
            continue;
        }
        let (d2, u2) = (&down_entries[j2], &up_entries[j2]);
        let Some(&(pivot_r, _)) = d2.iter().min_by_key(|&&(r, _)| t.down_row_cols[r].len()) else {
            continue;
        };
        let mut dom_col = None;
        for &j1 in &t.down_row_cols[pivot_r] {
            if j1 == j2 || !t.is_cover_bin[j1] || st.is_fixed(j1) {
                continue;
            }
            let ((d1, u1), c1) = (
                (&down_entries[j1], &up_entries[j1]),
                obj_sign * st.work_obj[j1],
            );
            if d1.len() < d2.len()
                || u1.len() > u2.len()
                || c1 > c2 + 1e-11
                || (d1.len() == d2.len()
                    && u1.len() == u2.len()
                    && (c1 - c2).abs() <= 1e-11
                    && j1 > j2)
            {
                continue;
            }
            work += 1;
            if work >= MAX_DOM_WORK {
                break;
            }
            if (down_sig[j1] & down_sig[j2]) == down_sig[j2]
                && (up_sig[j2] & up_sig[j1]) == up_sig[j1]
            {
                work += d2.len() + u1.len();
                if is_weighted_subset(u1, u2, |_, _| true)
                    && is_weighted_subset(d2, d1, |r, a1| {
                        let side = BoundSide::from_is_ub(!st.row_lhs[r].is_finite());
                        let (fin, inf) = side.activity_side(get_row_act(st, r, &mut row_acts));
                        inf == 0
                            && side.is_implied_by(
                                fin - side.sign() * a1,
                                side.row_bound(st, r),
                                1e-7,
                            )
                    })
                {
                    dom_col = Some(j1);
                    break;
                }
            }
        }
        if let Some(j1) = dom_col {
            st.witness_dom_binary_zero(j1, j2);
            st.ub[j2] = 0.0;
            st.stats.bounds_tightened += 1;
            changed = true;
        }
    }
    if changed {
        st.verify_debug_witness("presolve_dom_cols");
    }
    changed
}

fn is_weighted_subset(
    sub: &[(usize, f64)],
    sup: &[(usize, f64)],
    mut extra: impl FnMut(usize, f64) -> bool,
) -> bool {
    let mut p = 0usize;
    for &(r, w_sub) in sub {
        while p < sup.len() && sup[p].0 < r {
            p += 1;
        }
        if p >= sup.len() || sup[p].0 != r || sup[p].1 < w_sub - 1e-9 || !extra(r, sup[p].1) {
            return false;
        }
        p += 1;
    }
    true
}

struct EqColTables {
    eq_entries: Vec<Vec<(usize, f64)>>,
    ineq_entries: Vec<Vec<(usize, (f64, BoundSide))>>,
    buckets: Vec<(usize, u64, usize)>,
}

fn build_eq_col_tables(st: &PresolveState<'_>, budget: Budget) -> Option<EqColTables> {
    let (n, m) = (st.num_vars(), st.active_rows.len());
    let (mut eq_entries, mut ineq_entries, mut col_dup) =
        (vec![Vec::new(); n], vec![Vec::new(); n], vec![false; n]);
    for i in 0..m {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return None;
        }
        if !st.active_rows[i] {
            continue;
        }
        let (has_lhs, has_rhs) = (st.row_lhs[i].is_finite(), st.row_rhs[i].is_finite());
        let two_sided = has_lhs && has_rhs;
        for (&j, &a) in st.row_cols[i].iter().zip(&st.row_vals[i]) {
            if a.abs() <= 1e-13 || st.substituted[j] || st.is_fixed(j) {
                continue;
            }
            if two_sided {
                push_unique_entry(&mut eq_entries[j], i, a, &mut col_dup[j]);
            } else if has_lhs || has_rhs {
                push_unique_entry(
                    &mut ineq_entries[j],
                    i,
                    (a, BoundSide::from_is_ub(has_rhs)),
                    &mut col_dup[j],
                );
            }
        }
    }
    let mut buckets = Vec::new();
    for j in 0..n {
        if !st.substituted[j] && !st.is_fixed(j) && !col_dup[j] && !eq_entries[j].is_empty() {
            buckets.push((
                eq_entries[j].len(),
                col_entries_hash(&eq_entries[j], 1.0),
                j,
            ));
        }
    }
    buckets.sort_unstable();
    Some(EqColTables {
        eq_entries,
        ineq_entries,
        buckets,
    })
}

fn eliminate_eq_dominated_cols(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let (n, m) = (st.num_vars(), st.active_rows.len());
    if n < 2 || m == 0 {
        return false;
    }
    let Some(tables) = build_eq_col_tables(st, budget) else {
        return false;
    };
    if tables.buckets.len() < 2 {
        return false;
    }
    let obj_sign = st.obj_sign();
    let (mut row_acts, mut used_as_dom) = (vec![None; m], vec![false; n]);
    let (mut work, mut changed, mut start) = (0usize, false, 0usize);

    while start < tables.buckets.len() && work < MAX_DOM_WORK && !budget.is_time_exceeded() {
        let (len, h, _) = tables.buckets[start];
        let end = start
            + tables.buckets[start..]
                .iter()
                .take_while(|&&(l, bh, _)| l == len && bh == h)
                .count();
        if (2..=MAX_EQ_DOM_BUCKET).contains(&(end - start)) {
            let mut cols: Vec<usize> = tables.buckets[start..end]
                .iter()
                .map(|&(_, _, c)| c)
                .collect();
            cols.sort_by(|&a, &b| {
                (obj_sign * st.work_obj[a])
                    .total_cmp(&(obj_sign * st.work_obj[b]))
                    .then_with(|| {
                        tables.ineq_entries[a]
                            .len()
                            .cmp(&tables.ineq_entries[b].len())
                    })
                    .then_with(|| a.cmp(&b))
            });
            for &j2 in &cols {
                if work >= MAX_DOM_WORK {
                    break;
                }
                if st.is_fixed(j2) || !st.lb[j2].is_finite() || used_as_dom[j2] {
                    continue;
                }
                let c2 = obj_sign * st.work_obj[j2];
                for &j1 in &cols {
                    if j1 == j2 || st.is_fixed(j1) {
                        continue;
                    }
                    let c1 = obj_sign * st.work_obj[j1];
                    if c1 > c2 + 1e-11 {
                        break;
                    }
                    if st.var_types[j1] != VarType::Continuous
                        && st.var_types[j2] == VarType::Continuous
                    {
                        continue;
                    }
                    work += 1 + len;
                    if !eq_entries_match(&tables.eq_entries[j1], &tables.eq_entries[j2]) {
                        continue;
                    }
                    let (dom_ok, ineq_eq) =
                        ineq_entries_dominate(&tables.ineq_entries[j1], &tables.ineq_entries[j2]);
                    work += tables.ineq_entries[j1].len() + tables.ineq_entries[j2].len();
                    if dom_ok
                        && !((c1 - c2).abs() <= 1e-11 && ineq_eq && j1 > j2)
                        && pair_sum_fits_ub(st, j1, j2, &tables, &mut row_acts)
                    {
                        st.witness_transfer_to_dom(j1, j2, st.lb[j2], 1.0, "presolve_eq_dom_cols");
                        st.ub[j2] = st.lb[j2];
                        st.stats.bounds_tightened += 1;
                        used_as_dom[j1] = true;
                        changed = true;
                        break;
                    }
                }
            }
        }
        start = end;
    }
    if changed {
        st.verify_debug_witness("presolve_eq_dom_cols");
    }
    changed
}

fn eq_entries_match(e1: &[(usize, f64)], e2: &[(usize, f64)]) -> bool {
    e1.len() == e2.len()
        && e1.iter().zip(e2).all(|(&(r1, a1), &(r2, a2))| {
            r1 == r2 && (a1 - a2).abs() <= 1e-10 * (1.0 + a1.abs().max(a2.abs()))
        })
}

fn ineq_entries_dominate(
    e1: &[(usize, (f64, BoundSide))],
    e2: &[(usize, (f64, BoundSide))],
) -> (bool, bool) {
    let (mut p1, mut p2, mut all_equal) = (0usize, 0usize, true);
    while p1 < e1.len() || p2 < e2.len() {
        let r1 = e1.get(p1).map_or(usize::MAX, |&(r, _)| r);
        let r2 = e2.get(p2).map_or(usize::MAX, |&(r, _)| r);
        let (a1, a2, side) = match r1.cmp(&r2) {
            Ordering::Less => {
                let (_, (a, s)) = e1[p1];
                p1 += 1;
                (a, 0.0, s)
            }
            Ordering::Greater => {
                let (_, (a, s)) = e2[p2];
                p2 += 1;
                (0.0, a, s)
            }
            Ordering::Equal => {
                let ((_, (a1, s)), (_, (a2, _))) = (e1[p1], e2[p2]);
                p1 += 1;
                p2 += 1;
                (a1, a2, s)
            }
        };
        let tol = 1e-10 * (1.0 + a1.abs().max(a2.abs()));
        all_equal &= (a1 - a2).abs() <= tol;
        if side.is_tighter(a2, a1, tol) {
            return (false, false);
        }
    }
    (true, all_equal)
}

fn pair_sum_fits_ub(
    st: &PresolveState<'_>,
    j1: usize,
    j2: usize,
    tables: &EqColTables,
    row_acts: &mut [Option<RowActivity>],
) -> bool {
    if !st.ub[j1].is_finite() {
        return true;
    }
    if tables.eq_entries[j1]
        .iter()
        .any(|&(r, a)| row_certifies_sum_ub(st, r, (j1, a), (j2, a), row_acts))
    {
        return true;
    }
    let (e1, e2) = (&tables.ineq_entries[j1], &tables.ineq_entries[j2]);
    let (mut p1, mut p2) = (0usize, 0usize);
    while p1 < e1.len() && p2 < e2.len() {
        match e1[p1].0.cmp(&e2[p2].0) {
            Ordering::Less => p1 += 1,
            Ordering::Greater => p2 += 1,
            Ordering::Equal => {
                if row_certifies_sum_ub(st, e1[p1].0, (j1, e1[p1].1.0), (j2, e2[p2].1.0), row_acts)
                {
                    return true;
                }
                p1 += 1;
                p2 += 1;
            }
        }
    }
    false
}

fn row_certifies_sum_ub(
    st: &PresolveState<'_>,
    r: usize,
    t1: (usize, f64),
    t2: (usize, f64),
    row_acts: &mut [Option<RowActivity>],
) -> bool {
    let ((j1, a1), (j2, a2)) = (t1, t2);
    if a1.abs() <= 1e-9 {
        return false;
    }
    let side = BoundSide::from_is_ub(a1 > 0.0);
    let (sign, side_val) = (side.sign(), side.row_bound(st, r));
    if !side_val.is_finite() || sign * a2 < sign * a1 - 1e-9 {
        return false;
    }
    let (mut fin, mut inf) = side.flip().activity_side(get_row_act(st, r, row_acts));
    for (j, a) in [(j1, a1), (j2, a2)] {
        let term = a * st.lb[j];
        if term.is_finite() {
            fin -= term;
        } else {
            inf = inf.saturating_sub(1);
        }
    }
    if inf != 0 {
        return false;
    }
    let ub_sum = (sign * (side_val - fin) - sign * (a2 - a1) * st.lb[j2]) / (sign * a1);
    ub_sum.is_finite() && ub_sum <= st.ub[j1] + st.lb[j2] + 1e-9
}

#[cfg(test)]
mod tests {
    use crate::index::ColIdx;
    use crate::paranoia::DebugSolution;
    use crate::presolve::presolve_mip;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::solve::{SolveConfig, solve_mip};

    fn var(name: &str, vt: VarType, lb: f64, ub: f64, obj: f64) -> Variable {
        Variable {
            name: name.into(),
            var_type: vt,
            lb,
            ub,
            obj,
        }
    }

    fn row(
        name: &str,
        sense: RowSense,
        lhs: f64,
        rhs: f64,
        cols: Vec<u32>,
        vals: Vec<f64>,
    ) -> ConstraintRow {
        ConstraintRow {
            name: name.into(),
            sense,
            lhs,
            rhs,
            cols: cols.into_iter().map(ColIdx).collect(),
            vals,
        }
    }

    #[test]
    fn subset_partition_row_fixes_extra_vars_and_removes_superset() {
        let prob = MipProblem::new(
            "subset_part".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                var("x0", VarType::Binary, 0.0, 1.0, 2.0),
                var("x1", VarType::Binary, 0.0, 1.0, 5.0),
                var("x2", VarType::Binary, 0.0, 1.0, 7.0),
                var("x3", VarType::Binary, 0.0, 1.0, -10.0),
                var("x4", VarType::Binary, 0.0, 1.0, -20.0),
            ],
            vec![
                row(
                    "r1",
                    RowSense::Ge,
                    1.0,
                    f64::INFINITY,
                    vec![0, 1, 2],
                    vec![1.0; 3],
                ),
                row(
                    "r2",
                    RowSense::Le,
                    f64::NEG_INFINITY,
                    1.0,
                    vec![0, 1, 2, 3, 4],
                    vec![1.0; 5],
                ),
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0, 0.0, 0.0], 1e-6);
        let mut toggles = crate::toggles::SolverToggles::default();
        toggles.disable(crate::toggles::Component::SingletonCol);
        toggles.disable(crate::toggles::Component::ParallelCols);
        let pre = crate::presolve::presolve_mip_with_options(
            &prob,
            Some(&dbg),
            crate::budget::Budget::unbounded(),
            &toggles,
        );
        assert_eq!(pre.map.fixed_values[3], Some(0.0));
        assert_eq!(pre.map.fixed_values[4], Some(0.0));
        let out = solve_mip(
            &prob,
            &SolveConfig {
                debug_solution: Some(dbg),
                ..SolveConfig::default()
            },
        );
        assert_eq!(out.stats.primal_bound, Some(2.0));
    }

    #[test]
    fn general_subset_row_dominance_eliminates_implied_row() {
        let prob = MipProblem::new(
            "gen_row_dom".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                var("b", VarType::Binary, 0.0, 1.0, 1.0),
                var("x", VarType::Continuous, 0.0, 5.0, -2.0),
                var("y", VarType::Continuous, 0.0, 5.0, 1.0),
            ],
            vec![
                row(
                    "r1",
                    RowSense::Ge,
                    0.0001,
                    f64::INFINITY,
                    vec![0, 1, 2],
                    vec![0.0001, -1.0, 1.0],
                ),
                row(
                    "r2",
                    RowSense::Le,
                    f64::NEG_INFINITY,
                    0.0,
                    vec![1, 2],
                    vec![1.0, -1.0],
                ),
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 5.0, 5.0], 1e-6);
        assert!(presolve_mip(&prob, Some(&dbg)).stats.rows_removed >= 1);
        assert!(
            (solve_mip(&prob, &SolveConfig::default())
                .stats
                .primal_bound
                .unwrap_or(f64::NAN)
                - (-4.9999))
                .abs()
                < 1e-3
        );
    }

    #[test]
    fn dominated_covering_row_and_subset_column_eliminate_cleanly() {
        let prob = MipProblem::new(
            "setcov_dom".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                var("x0", VarType::Binary, 0.0, 1.0, 2.0),
                var("x1", VarType::Binary, 0.0, 1.0, 3.0),
                var("x2", VarType::Binary, 0.0, 1.0, 4.0),
            ],
            vec![
                row(
                    "r0",
                    RowSense::Ge,
                    1.0,
                    f64::INFINITY,
                    vec![0, 1],
                    vec![1.0, 1.0],
                ),
                row(
                    "r1",
                    RowSense::Ge,
                    1.0,
                    f64::INFINITY,
                    vec![0, 1, 2],
                    vec![1.0; 3],
                ),
                row(
                    "r2",
                    RowSense::Ge,
                    1.0,
                    f64::INFINITY,
                    vec![0, 2],
                    vec![1.0, 1.0],
                ),
            ],
        );
        let pre = presolve_mip(&prob, None);
        assert_eq!(pre.map.fixed_values[1], Some(0.0));
        assert_eq!(pre.map.fixed_values[2], Some(0.0));
        assert_eq!(
            solve_mip(&prob, &SolveConfig::default()).stats.primal_bound,
            Some(2.0)
        );
    }

    #[test]
    fn binary_dominance_respects_budget_upper_lock_rows() {
        let prob = MipProblem::new(
            "setcov_budget".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                var("x0", VarType::Binary, 0.0, 1.0, 2.0),
                var("x1", VarType::Binary, 0.0, 1.0, 3.0),
                var("x2", VarType::Binary, 0.0, 1.0, 4.0),
            ],
            vec![
                row(
                    "r0",
                    RowSense::Ge,
                    1.0,
                    f64::INFINITY,
                    vec![0, 1],
                    vec![1.0, 1.0],
                ),
                row(
                    "r1",
                    RowSense::Ge,
                    1.0,
                    f64::INFINITY,
                    vec![0, 2],
                    vec![1.0, 1.0],
                ),
                row(
                    "r2",
                    RowSense::Le,
                    f64::NEG_INFINITY,
                    2.0,
                    vec![0, 1, 2],
                    vec![1.0; 3],
                ),
            ],
        );
        let pre = presolve_mip(&prob, None);
        assert_eq!(pre.map.fixed_values[1], Some(0.0));
        assert_eq!(pre.map.fixed_values[2], Some(0.0));
        assert_eq!(
            solve_mip(&prob, &SolveConfig::default()).stats.primal_bound,
            Some(2.0)
        );
    }

    #[test]
    fn eq_sharing_dominated_continuous_col_eliminates_cleanly() {
        let prob = MipProblem::new(
            "eq_dom_col".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                var("x0", VarType::Continuous, 0.0, 1.0, 10.0),
                var("x1", VarType::Continuous, 0.0, 1.0, -5.0),
                var("z", VarType::Continuous, 0.0, 1.0, 0.0),
            ],
            vec![
                row(
                    "eq",
                    RowSense::Eq,
                    0.0,
                    0.0,
                    vec![0, 1, 2],
                    vec![1.0, 1.0, -1.0],
                ),
                row(
                    "pack",
                    RowSense::Le,
                    f64::NEG_INFINITY,
                    1.0,
                    vec![0, 1],
                    vec![1.0, 1.0],
                ),
                row(
                    "extra_up",
                    RowSense::Le,
                    f64::NEG_INFINITY,
                    50.0,
                    vec![0],
                    vec![100.0],
                ),
            ],
        );
        assert_eq!(presolve_mip(&prob, None).map.fixed_values[0], Some(0.0));
        assert!(
            (solve_mip(&prob, &SolveConfig::default())
                .stats
                .primal_bound
                .unwrap_or(f64::NAN)
                - (-5.0))
                .abs()
                < 1e-6
        );
    }
}

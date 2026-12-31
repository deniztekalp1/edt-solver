//! Exact rational RREF and low-slack local pattern enumeration for common-target blocks.

use crate::budget::Budget;
use crate::reformulate::rational::Rat128;
use crate::search::target_reform_detect::{
    AggregateCert, FixedLocalVar, LocalLeRow, MAX_BLOCK_VARS, TargetBlock, TargetDir,
};
use std::collections::BTreeMap;

/// Bitmask representation of one valid `{0, 1}^{n_w}` local block assignment (`n_w <= 64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct BlockPattern {
    pub mask: u64,
}

/// Configurable bounds controlling exact RREF + low-slack enumeration cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnumLimits {
    pub max_recon_space: u128,
    pub max_free: usize,
    pub max_rows: usize,
    pub max_vars: usize,
}

impl Default for EnumLimits {
    fn default() -> Self {
        Self {
            max_recon_space: 250_000,
            max_free: 12,
            max_rows: 128,
            max_vars: MAX_BLOCK_VARS,
        }
    }
}

/// Borrowed block specification passed to [`enumerate_block_patterns`].
#[derive(Debug, Clone, Copy)]
pub struct BlockEnumInput<'a> {
    pub n_w: usize,
    pub cert: &'a AggregateCert,
    pub all_local_le: &'a [LocalLeRow],
    pub fixed_local: &'a [FixedLocalVar],
}

/// Outcome of exact local pattern enumeration for one block at a given target cardinality.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatternEnumResult {
    /// Complete, exact set of all valid binary patterns (sorted & deduplicated).
    Complete(Vec<BlockPattern>),
    /// Declined or stopped early (budget exceeded, overflow, or reconstruction space too large).
    Incomplete,
}

struct ExactRref {
    m: usize,
    pivot_cols: Vec<usize>,
    free_cols: Vec<usize>,
    free_mat: Vec<Vec<Rat128>>,
    u_mat: Vec<Vec<Rat128>>,
    z_mat: Vec<Vec<Rat128>>,
}

fn checked_binom_u128(n: u128, k: u128) -> Option<u128> {
    if k > n {
        return Some(0);
    }
    let k = k.min(n - k);
    let mut res = 1_u128;
    for i in 1..=k {
        res = res.checked_mul(n - k + i)? / i;
    }
    Some(res)
}

fn compute_exact_rref(n_w: usize, cert: &AggregateCert, budget: Budget) -> Option<ExactRref> {
    let m = cert.rows.len();
    let width = n_w + m;
    let mut mat = vec![vec![Rat128::ZERO; width]; m];
    for (r_idx, row) in cert.rows.iter().enumerate() {
        for &(loc, coeff) in &row.terms {
            let c = usize::from(loc);
            if c >= n_w {
                return None;
            }
            mat[r_idx][c] = Rat128::from_i64(coeff);
        }
        mat[r_idx][n_w + r_idx] = Rat128::ONE;
    }

    let mut pivot_cols = Vec::with_capacity(n_w.min(m));
    let mut is_pivot = vec![false; n_w];
    let mut piv_row = 0usize;
    let mut work_acc = 0_u64;

    for col in 0..n_w {
        if piv_row >= m {
            break;
        }
        let Some(p) = (piv_row..m).find(|&r| !mat[r][col].is_zero()) else {
            continue;
        };
        mat.swap(piv_row, p);
        let lead = mat[piv_row][col];
        for cell in &mut mat[piv_row][col..width] {
            if !cell.is_zero() {
                *cell = cell.checked_div(lead)?;
            }
        }
        work_acc += (width - col) as u64;

        for r in 0..m {
            if r == piv_row || mat[r][col].is_zero() {
                continue;
            }
            let factor = mat[r][col];
            mat[r][col] = Rat128::ZERO;
            let (piv_slice, target_slice) = if r < piv_row {
                let (head, tail) = mat.split_at_mut(piv_row);
                (&tail[0], &mut head[r])
            } else {
                let (head, tail) = mat.split_at_mut(r);
                (&head[piv_row], &mut tail[0])
            };
            for j in (col + 1)..width {
                let pv = piv_slice[j];
                if !pv.is_zero() {
                    target_slice[j] = target_slice[j].checked_sub(factor.checked_mul(pv)?)?;
                }
            }
            work_acc += (width - col) as u64;
        }
        if work_acc >= 256 {
            crate::work::add(work_acc);
            work_acc = 0;
            if budget.is_stopped() {
                return None;
            }
        }
        pivot_cols.push(col);
        is_pivot[col] = true;
        piv_row += 1;
    }
    if work_acc > 0 {
        crate::work::add(work_acc);
    }

    let rank = pivot_cols.len();
    let free_cols: Vec<usize> = (0..n_w).filter(|&c| !is_pivot[c]).collect();
    let free_mat = mat[..rank]
        .iter()
        .map(|row| free_cols.iter().map(|&fc| row[fc]).collect())
        .collect();
    let u_mat = mat[..rank]
        .iter()
        .map(|row| row[n_w..width].to_vec())
        .collect();
    let z_mat = mat[rank..m]
        .iter()
        .map(|row| row[n_w..width].to_vec())
        .collect();

    Some(ExactRref {
        m,
        pivot_cols,
        free_cols,
        free_mat,
        u_mat,
        z_mat,
    })
}

fn pattern_satisfies_local_le(mask: u64, rows: &[LocalLeRow]) -> bool {
    for row in rows {
        let mut lhs = 0_i64;
        for &(loc, coeff) in &row.terms {
            if ((mask >> u32::from(loc)) & 1) != 0 {
                let Some(next) = lhs.checked_add(coeff) else {
                    return false;
                };
                lhs = next;
            }
        }
        if lhs > row.rhs {
            return false;
        }
    }
    true
}

struct EnumCtx<'a> {
    rref: &'a ExactRref,
    cert: &'a AggregateCert,
    all_local_le: &'a [LocalLeRow],
    ub_vec: &'a [Rat128],
    max_row_slack: &'a [i64],
    s_sign: i64,
    target: i64,
    fixed_zero_mask: u64,
    fixed_one_mask: u64,
    free_forced_zero: u64,
    free_forced_one: u64,
    budget: Budget,
    work_acc: u64,
    aborted: bool,
    patterns: Vec<BlockPattern>,
}

impl EnumCtx<'_> {
    fn reconstruct_from_slacks(&mut self, active: &[(usize, i64)]) {
        let rank = self.rref.pivot_cols.len();
        let f = self.rref.free_cols.len();
        let mut base_piv = Vec::with_capacity(rank);
        for r in 0..rank {
            let mut val = self.ub_vec[r];
            for &(row_j, s_j) in active {
                let u = self.rref.u_mat[r][row_j];
                if !u.is_zero() {
                    let Some(delta) = u.checked_mul_i64(self.s_sign.saturating_mul(s_j)) else {
                        self.aborted = true;
                        return;
                    };
                    let Some(next) = val.checked_add(delta) else {
                        self.aborted = true;
                        return;
                    };
                    val = next;
                }
            }
            base_piv.push(val);
        }

        for fmask in 0..(1_usize << f) {
            let fm_u64 = fmask as u64;
            if (fm_u64 & self.free_forced_zero) != 0
                || (fm_u64 & self.free_forced_one) != self.free_forced_one
            {
                continue;
            }
            self.work_acc += (rank as u64).max(1);
            if self.work_acc >= 256 {
                crate::work::add(self.work_acc);
                self.work_acc = 0;
                if self.budget.is_stopped() {
                    self.aborted = true;
                    return;
                }
            }

            let mut mask = 0_u64;
            for (fi, &fc) in self.rref.free_cols.iter().enumerate() {
                if ((fmask >> fi) & 1) != 0 {
                    mask |= 1_u64 << fc;
                }
            }

            let mut valid = true;
            for (r, &pc) in self.rref.pivot_cols.iter().enumerate() {
                let mut val = base_piv[r];
                for fi in 0..f {
                    if ((fmask >> fi) & 1) != 0 {
                        let fv = self.rref.free_mat[r][fi];
                        if !fv.is_zero() {
                            let Some(next) = val.checked_sub(fv) else {
                                self.aborted = true;
                                return;
                            };
                            val = next;
                        }
                    }
                }
                if val == Rat128::ONE {
                    mask |= 1_u64 << pc;
                } else if val != Rat128::ZERO {
                    valid = false;
                    break;
                }
            }

            if valid
                && i64::from(mask.count_ones()) == self.target
                && (mask & self.fixed_zero_mask) == 0
                && (mask & self.fixed_one_mask) == self.fixed_one_mask
                && pattern_satisfies_local_le(mask, self.all_local_le)
            {
                self.patterns.push(BlockPattern { mask });
            }
        }
    }

    fn dfs_slacks(
        &mut self,
        row_idx: usize,
        rem_slack: i64,
        z_cur: &mut [Rat128],
        active: &mut Vec<(usize, i64)>,
    ) {
        if self.aborted {
            return;
        }
        if rem_slack == 0 || row_idx == self.rref.m {
            if self.cert.exact_col_sum && rem_slack != 0 {
                return;
            }
            self.work_acc += (z_cur.len() as u64).max(1);
            if self.work_acc >= 256 {
                crate::work::add(self.work_acc);
                self.work_acc = 0;
                if self.budget.is_stopped() {
                    self.aborted = true;
                    return;
                }
            }
            if z_cur.iter().all(|v| v.is_zero()) {
                self.reconstruct_from_slacks(active);
            }
            return;
        }

        let lam = self.cert.rows[row_idx].lambda;
        let max_s = (rem_slack / lam).min(self.max_row_slack[row_idx]);
        self.dfs_slacks(row_idx + 1, rem_slack, z_cur, active);
        if self.aborted || max_s <= 0 {
            return;
        }

        let saved_z: Vec<Rat128> = z_cur.to_vec();
        for s_j in 1..=max_s {
            let signed_s = self.s_sign.saturating_mul(s_j);
            for (z_idx, z_val) in z_cur.iter_mut().enumerate() {
                let coeff = self.rref.z_mat[z_idx][row_idx];
                if coeff.is_zero() {
                    *z_val = saved_z[z_idx];
                } else {
                    let Some(delta) = coeff.checked_mul_i64(signed_s) else {
                        self.aborted = true;
                        return;
                    };
                    let Some(next) = saved_z[z_idx].checked_add(delta) else {
                        self.aborted = true;
                        return;
                    };
                    *z_val = next;
                }
            }
            active.push((row_idx, s_j));
            self.dfs_slacks(row_idx + 1, rem_slack - lam * s_j, z_cur, active);
            active.pop();
            if self.aborted {
                return;
            }
        }
        z_cur.copy_from_slice(&saved_z);
    }
}

fn mat_mul_rhs(rows: &[Vec<Rat128>], cert: &AggregateCert) -> Option<Vec<Rat128>> {
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let mut sum = Rat128::ZERO;
        for (j, crow) in cert.rows.iter().enumerate() {
            let coeff = row[j];
            if !coeff.is_zero() {
                sum = sum.checked_add(coeff.checked_mul_i64(crow.rhs)?)?;
            }
        }
        out.push(sum);
    }
    Some(out)
}

fn compute_slack_budget(cert: &AggregateCert, target: i64) -> Option<i64> {
    let at = cert.alpha.checked_mul(target)?;
    match cert.dir {
        TargetDir::MaxTarget => cert.rhs_sum.checked_sub(at),
        TargetDir::MinTarget => at.checked_sub(cert.rhs_sum),
    }
}

fn check_recon_budget(
    cert: &AggregateCert,
    slack_budget: i64,
    free_count: usize,
    limits: EnumLimits,
) -> bool {
    if free_count > limits.max_free {
        return false;
    }
    let Ok(s_u) = u128::try_from(slack_budget) else {
        return false;
    };
    let m_u = cert.rows.len() as u128;
    let slack_space = if cert.exact_col_sum {
        checked_binom_u128(s_u.saturating_add(m_u - 1), s_u)
    } else {
        checked_binom_u128(s_u.saturating_add(m_u), s_u)
    };
    slack_space
        .and_then(|sp| sp.checked_mul(1_u128 << free_count))
        .is_some_and(|est| est <= limits.max_recon_space)
}

fn compute_max_row_slacks(cert: &AggregateCert) -> Vec<i64> {
    cert.rows
        .iter()
        .map(|crow| match cert.dir {
            TargetDir::MaxTarget => crow.rhs.max(0),
            TargetDir::MinTarget => {
                let sum_a: i64 = crow
                    .terms
                    .iter()
                    .fold(0_i64, |acc, &(_, a)| acc.saturating_add(a));
                sum_a.saturating_sub(crow.rhs).max(0)
            }
        })
        .collect()
}

/// Enumerates ALL valid `{0, 1}^{n_w}` patterns of a block with cardinality `== target`.
#[must_use]
pub fn enumerate_block_patterns(
    input: BlockEnumInput<'_>,
    target: i64,
    apply_fixed_local: bool,
    limits: EnumLimits,
    budget: Budget,
) -> PatternEnumResult {
    if input.n_w == 0 || input.n_w > limits.max_vars || input.n_w > MAX_BLOCK_VARS {
        return PatternEnumResult::Incomplete;
    }
    if target < 0 || target > i64::try_from(input.n_w).unwrap_or(i64::MAX) {
        return PatternEnumResult::Complete(Vec::new());
    }
    let Some(slack_budget) = compute_slack_budget(input.cert, target) else {
        return PatternEnumResult::Incomplete;
    };
    if slack_budget < 0 {
        return PatternEnumResult::Complete(Vec::new());
    }

    let (mut fixed_zero_mask, mut fixed_one_mask) = (0_u64, 0_u64);
    if apply_fixed_local {
        for fv in input.fixed_local {
            if usize::from(fv.local_idx) >= input.n_w {
                return PatternEnumResult::Incomplete;
            }
            let bit = 1_u64 << u32::from(fv.local_idx);
            if fv.val == 0 {
                fixed_zero_mask |= bit;
            } else {
                fixed_one_mask |= bit;
            }
        }
        if (fixed_zero_mask & fixed_one_mask) != 0 {
            return PatternEnumResult::Complete(Vec::new());
        }
    }

    let m = input.cert.rows.len();
    if m == 0 || m > limits.max_rows {
        return PatternEnumResult::Incomplete;
    }
    let Some(rref) = compute_exact_rref(input.n_w, input.cert, budget) else {
        return PatternEnumResult::Incomplete;
    };
    if !check_recon_budget(input.cert, slack_budget, rref.free_cols.len(), limits) {
        return PatternEnumResult::Incomplete;
    }
    let (Some(ub_vec), Some(mut zb_vec)) = (
        mat_mul_rhs(&rref.u_mat, input.cert),
        mat_mul_rhs(&rref.z_mat, input.cert),
    ) else {
        return PatternEnumResult::Incomplete;
    };

    let (mut free_forced_zero, mut free_forced_one) = (0_u64, 0_u64);
    for (fi, &fc) in rref.free_cols.iter().enumerate() {
        let bit = 1_u64 << fc;
        if (fixed_zero_mask & bit) != 0 {
            free_forced_zero |= 1_u64 << fi;
        }
        if (fixed_one_mask & bit) != 0 {
            free_forced_one |= 1_u64 << fi;
        }
    }

    let max_row_slack = compute_max_row_slacks(input.cert);
    let s_sign = match input.cert.dir {
        TargetDir::MaxTarget => -1_i64,
        TargetDir::MinTarget => 1_i64,
    };
    let mut ctx = EnumCtx {
        rref: &rref,
        cert: input.cert,
        all_local_le: input.all_local_le,
        ub_vec: &ub_vec,
        max_row_slack: &max_row_slack,
        s_sign,
        target,
        fixed_zero_mask,
        fixed_one_mask,
        free_forced_zero,
        free_forced_one,
        budget,
        work_acc: 0,
        aborted: false,
        patterns: Vec::new(),
    };
    let mut active = Vec::new();
    ctx.dfs_slacks(0, slack_budget, &mut zb_vec, &mut active);
    if ctx.work_acc > 0 {
        crate::work::add(ctx.work_acc);
    }
    if ctx.aborted {
        return PatternEnumResult::Incomplete;
    }
    ctx.patterns.sort_unstable();
    ctx.patterns.dedup();
    PatternEnumResult::Complete(ctx.patterns)
}

type CertRowKey = (i64, i64, Vec<(u8, i64)>);

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct BlockEnumKey {
    n_w: usize,
    dir: TargetDir,
    alpha: i64,
    rhs_sum: i64,
    exact_col_sum: bool,
    cert_rows: Vec<CertRowKey>,
    local_rows: Vec<(i64, Vec<(u8, i64)>)>,
    fixed: Vec<(u8, u8)>,
    target: i64,
}

fn make_block_enum_key(block: &TargetBlock, target: i64, apply_fixed_local: bool) -> BlockEnumKey {
    let mut cert_rows: Vec<CertRowKey> = block
        .agg_cert
        .rows
        .iter()
        .map(|r| (r.lambda, r.rhs, r.terms.clone()))
        .collect();
    cert_rows.sort_unstable();
    let mut local_rows: Vec<(i64, Vec<(u8, i64)>)> = block
        .local_le_rows
        .iter()
        .map(|r| (r.rhs, r.terms.clone()))
        .collect();
    local_rows.sort_unstable();
    let mut fixed = if apply_fixed_local {
        block
            .fixed_local
            .iter()
            .map(|f| (f.local_idx, f.val))
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    fixed.sort_unstable();
    fixed.dedup();
    BlockEnumKey {
        n_w: block.cols.len(),
        dir: block.agg_cert.dir,
        alpha: block.agg_cert.alpha,
        rhs_sum: block.agg_cert.rhs_sum,
        exact_col_sum: block.agg_cert.exact_col_sum,
        cert_rows,
        local_rows,
        fixed,
        target,
    }
}

/// Enumerates exact local patterns for all blocks at `target`, caching by canonical block signature.
#[must_use]
pub fn enumerate_all_blocks_patterns(
    blocks: &[TargetBlock],
    target: i64,
    apply_fixed_local: bool,
    limits: EnumLimits,
    budget: Budget,
) -> Option<Vec<Vec<BlockPattern>>> {
    let mut cache: BTreeMap<BlockEnumKey, Vec<BlockPattern>> = BTreeMap::new();
    let mut out = Vec::with_capacity(blocks.len());
    for blk in blocks {
        let key = make_block_enum_key(blk, target, apply_fixed_local);
        if let Some(cached) = cache.get(&key) {
            out.push(cached.clone());
            continue;
        }
        let input = BlockEnumInput {
            n_w: blk.cols.len(),
            cert: &blk.agg_cert,
            all_local_le: &blk.local_le_rows,
            fixed_local: &blk.fixed_local,
        };
        match enumerate_block_patterns(input, target, apply_fixed_local, limits, budget) {
            PatternEnumResult::Complete(pats) => {
                cache.insert(key, pats.clone());
                out.push(pats);
            }
            PatternEnumResult::Incomplete => return None,
        }
    }
    Some(out)
}

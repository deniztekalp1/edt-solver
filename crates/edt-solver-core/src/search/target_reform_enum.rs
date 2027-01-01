use crate::budget::Budget;
use crate::problem::{MipProblem, RowSense};
use crate::reformulate::rational::Rat128;
use crate::row_activity::{compute_row_activity, implied_var_bounds};
use crate::search::heuristics::verify_original_solution;
use crate::search::target_reform_detect::{
    AggregateCert, CommonTargetModel, FixedLocalVar, LocalLeRow, MAX_BLOCK_VARS, TargetBlock,
    TargetDir, checked_binom_u128, is_integer_col,
};
use crate::search::target_reform_search::{MergedCross, merge_cross_rows};
use crate::solve::{SolveConfig, solve_mip};
use crate::toggles::{Component, SolverToggles};
use std::collections::BTreeMap;

const MAX_PRIMAL_POOL_PER_SIG: usize = 16_384;
const MAX_EVAL_CANDS_PER_STEP: usize = 4_096;
const REPAIR_RESTARTS: usize = 12;
const REPAIR_MAX_STEPS: usize = 500;
const REPAIR_STAGNATION_LIMIT: usize = 20;
const FBBT_MAX_PASSES: usize = 64;
const LIFT_SUBMIP_WORK_CAP: u64 = 2_000_000;
const LIFT_SUBMIP_TIME_CAP_S: f64 = 3.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct BlockPattern {
    pub mask: u64,
}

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

#[derive(Debug, Clone, Copy)]
pub struct BlockEnumInput<'a> {
    pub n_w: usize,
    pub cert: &'a AggregateCert,
    pub all_local_le: &'a [LocalLeRow],
    pub fixed_local: &'a [FixedLocalVar],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatternEnumResult {
    Complete(Vec<BlockPattern>),
    Incomplete,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct LocalSigKey {
    n_w: usize,
    rows: Vec<(i64, Vec<(u8, i64)>)>,
}

fn block_local_sig(block: &TargetBlock) -> LocalSigKey {
    let mut rows: Vec<(i64, Vec<(u8, i64)>)> = block
        .local_le_rows
        .iter()
        .map(|r| (r.rhs, r.terms.clone()))
        .collect();
    rows.sort_unstable();
    LocalSigKey {
        n_w: block.cols.len(),
        rows,
    }
}

fn block_fixed_masks(n_w: usize, fixed_local: &[FixedLocalVar]) -> Option<(u64, u64)> {
    fixed_local.iter().try_fold((0_u64, 0_u64), |(z, o), fv| {
        (usize::from(fv.local_idx) < n_w).then(|| {
            let bit = 1_u64 << u32::from(fv.local_idx);
            if fv.val == 0 {
                (z | bit, o)
            } else {
                (z, o | bit)
            }
        })
    })
}

struct ExactRref {
    m: usize,
    pivot_cols: Vec<usize>,
    free_cols: Vec<usize>,
    free_mat: Vec<Vec<Rat128>>,
    u_mat: Vec<Vec<Rat128>>,
    z_mat: Vec<Vec<Rat128>>,
}

fn compute_exact_rref(n_w: usize, cert: &AggregateCert, budget: Budget) -> Option<ExactRref> {
    let (m, width) = (cert.rows.len(), n_w + cert.rows.len());
    let mut mat = vec![vec![Rat128::ZERO; width]; m];
    for (r_idx, row) in cert.rows.iter().enumerate() {
        for &(loc, coeff) in &row.terms {
            let c = usize::from(loc);
            (c < n_w).then_some(())?;
            mat[r_idx][c] = Rat128::from_i64(coeff);
        }
        mat[r_idx][n_w + r_idx] = Rat128::ONE;
    }
    let (mut pivot_cols, mut is_pivot, mut piv_row, mut work_acc) = (
        Vec::with_capacity(n_w.min(m)),
        vec![false; n_w],
        0usize,
        0_u64,
    );
    for col in 0..n_w {
        let Some(p) = (piv_row < m)
            .then(|| (piv_row..m).find(|&r| !mat[r][col].is_zero()))
            .flatten()
        else {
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
            let (piv_s, tgt_s) = if r < piv_row {
                let (h, t) = mat.split_at_mut(piv_row);
                (&t[0], &mut h[r])
            } else {
                let (h, t) = mat.split_at_mut(r);
                (&h[piv_row], &mut t[0])
            };
            for j in (col + 1)..width {
                if !piv_s[j].is_zero() {
                    tgt_s[j] = tgt_s[j].checked_sub(factor.checked_mul(piv_s[j])?)?;
                }
            }
            work_acc += (width - col) as u64;
        }
        if work_acc >= 256 {
            crate::work::add(work_acc);
            work_acc = 0;
            (!budget.is_stopped()).then_some(())?;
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
    Some(ExactRref {
        m,
        pivot_cols,
        free_mat: mat[..rank]
            .iter()
            .map(|r| free_cols.iter().map(|&fc| r[fc]).collect())
            .collect(),
        u_mat: mat[..rank].iter().map(|r| r[n_w..width].to_vec()).collect(),
        z_mat: mat[rank..m]
            .iter()
            .map(|r| r[n_w..width].to_vec())
            .collect(),
        free_cols,
    })
}

fn pattern_satisfies_local_le(mask: u64, rows: &[LocalLeRow]) -> bool {
    rows.iter().all(|row| {
        row.terms
            .iter()
            .filter(|&&(loc, _)| ((mask >> u32::from(loc)) & 1) != 0)
            .map(|&(_, coeff)| i128::from(coeff))
            .sum::<i128>()
            <= i128::from(row.rhs)
    })
}

struct EnumCtx<'a> {
    rref: &'a ExactRref,
    cert: &'a AggregateCert,
    all_local_le: &'a [LocalLeRow],
    ub_vec: &'a [Rat128],
    max_row_slack: &'a [i64],
    s_sign: i64,
    target: i64,
    masks: [u64; 4], // [fixed_zero, fixed_one, free_zero, free_one]
    budget: Budget,
    work_acc: u64,
    aborted: bool,
    patterns: Vec<BlockPattern>,
}

impl EnumCtx<'_> {
    fn tick(&mut self, delta: u64) -> bool {
        self.work_acc += delta;
        if self.work_acc >= 256 {
            crate::work::add(self.work_acc);
            self.work_acc = 0;
            if self.budget.is_stopped() {
                self.aborted = true;
                return false;
            }
        }
        true
    }

    fn reconstruct_from_slacks(&mut self, active: &[(usize, i64)]) {
        let (rank, f) = (self.rref.pivot_cols.len(), self.rref.free_cols.len());
        let Some(base_piv) = (0..rank)
            .map(|r| {
                active.iter().try_fold(self.ub_vec[r], |val, &(rj, sj)| {
                    let u = self.rref.u_mat[r][rj];
                    if u.is_zero() {
                        Some(val)
                    } else {
                        val.checked_add(u.checked_mul_i64(self.s_sign.saturating_mul(sj))?)
                    }
                })
            })
            .collect::<Option<Vec<_>>>()
        else {
            self.aborted = true;
            return;
        };

        for fmask in 0..(1_usize << f) {
            let fm = fmask as u64;
            if (fm & self.masks[2]) != 0 || (fm & self.masks[3]) != self.masks[3] {
                continue;
            }
            if !self.tick((rank as u64).max(1)) {
                return;
            }
            let mut mask = self
                .rref
                .free_cols
                .iter()
                .enumerate()
                .filter(|&(fi, _)| ((fmask >> fi) & 1) != 0)
                .fold(0_u64, |m, (_, &fc)| m | (1_u64 << fc));
            let mut valid = true;
            for (r, &pc) in self.rref.pivot_cols.iter().enumerate() {
                let Some(val) = (0..f)
                    .filter(|&fi| ((fmask >> fi) & 1) != 0 && !self.rref.free_mat[r][fi].is_zero())
                    .try_fold(base_piv[r], |v, fi| {
                        v.checked_sub(self.rref.free_mat[r][fi])
                    })
                else {
                    self.aborted = true;
                    return;
                };
                if val == Rat128::ONE {
                    mask |= 1_u64 << pc;
                } else if val != Rat128::ZERO {
                    valid = false;
                    break;
                }
            }
            if valid
                && i64::from(mask.count_ones()) == self.target
                && (mask & self.masks[0]) == 0
                && (mask & self.masks[1]) == self.masks[1]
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
            if (!self.cert.exact_col_sum || rem_slack == 0)
                && self.tick((z_cur.len() as u64).max(1))
                && z_cur.iter().all(|v| v.is_zero())
            {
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
        let saved_z = z_cur.to_vec();
        for s_j in 1..=max_s {
            let signed_s = self.s_sign.saturating_mul(s_j);
            for (zi, z_val) in z_cur.iter_mut().enumerate() {
                let c = self.rref.z_mat[zi][row_idx];
                *z_val = if c.is_zero() {
                    saved_z[zi]
                } else if let Some(next) = c
                    .checked_mul_i64(signed_s)
                    .and_then(|d| saved_z[zi].checked_add(d))
                {
                    next
                } else {
                    self.aborted = true;
                    return;
                };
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
    rows.iter()
        .map(|row| {
            cert.rows
                .iter()
                .enumerate()
                .try_fold(Rat128::ZERO, |sum, (j, cr)| {
                    if row[j].is_zero() {
                        Some(sum)
                    } else {
                        sum.checked_add(row[j].checked_mul_i64(cr.rhs)?)
                    }
                })
        })
        .collect()
}

fn build_enum_rref(
    input: BlockEnumInput<'_>,
    slack_budget: i64,
    limits: EnumLimits,
    budget: Budget,
) -> Option<(ExactRref, Vec<Rat128>, Vec<Rat128>)> {
    let (m, s_u) = (input.cert.rows.len(), u128::try_from(slack_budget).ok()?);
    let rref = (1..=limits.max_rows)
        .contains(&m)
        .then(|| compute_exact_rref(input.n_w, input.cert, budget))
        .flatten()?;
    let free_cnt = rref.free_cols.len();
    let ok = free_cnt <= limits.max_free
        && checked_binom_u128(
            s_u.saturating_add((m as u128) - u128::from(input.cert.exact_col_sum)),
            s_u,
        )
        .and_then(|sp| sp.checked_mul(1_u128 << free_cnt))
        .is_some_and(|est| est <= limits.max_recon_space);
    ok.then_some(())?;
    let ub_vec = mat_mul_rhs(&rref.u_mat, input.cert)?;
    let zb_vec = mat_mul_rhs(&rref.z_mat, input.cert)?;
    Some((rref, ub_vec, zb_vec))
}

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
    let Some(slack_budget) =
        input
            .cert
            .alpha
            .checked_mul(target)
            .and_then(|at| match input.cert.dir {
                TargetDir::MaxTarget => input.cert.rhs_sum.checked_sub(at),
                TargetDir::MinTarget => at.checked_sub(input.cert.rhs_sum),
            })
    else {
        return PatternEnumResult::Incomplete;
    };
    if slack_budget < 0 {
        return PatternEnumResult::Complete(Vec::new());
    }
    let (fz, fo) = if apply_fixed_local {
        let Some((z, o)) = block_fixed_masks(input.n_w, input.fixed_local) else {
            return PatternEnumResult::Incomplete;
        };
        if (z & o) != 0 {
            return PatternEnumResult::Complete(Vec::new());
        }
        (z, o)
    } else {
        (0, 0)
    };
    let Some((rref, ub_vec, mut zb_vec)) = build_enum_rref(input, slack_budget, limits, budget)
    else {
        return PatternEnumResult::Incomplete;
    };
    let (free_zero, free_one) =
        rref.free_cols
            .iter()
            .enumerate()
            .fold((0_u64, 0_u64), |(z, o), (fi, &fc)| {
                let (bit, fbit) = (1_u64 << fc, 1_u64 << fi);
                (
                    z | if (fz & bit) != 0 { fbit } else { 0 },
                    o | if (fo & bit) != 0 { fbit } else { 0 },
                )
            });
    let max_row_slack: Vec<i64> = input
        .cert
        .rows
        .iter()
        .map(|cr| match input.cert.dir {
            TargetDir::MaxTarget => cr.rhs.max(0),
            TargetDir::MinTarget => cr
                .terms
                .iter()
                .fold(0_i64, |a, &(_, c)| a.saturating_add(c))
                .saturating_sub(cr.rhs)
                .max(0),
        })
        .collect();
    let mut ctx = EnumCtx {
        rref: &rref,
        cert: input.cert,
        all_local_le: input.all_local_le,
        ub_vec: &ub_vec,
        max_row_slack: &max_row_slack,
        s_sign: match input.cert.dir {
            TargetDir::MaxTarget => -1,
            TargetDir::MinTarget => 1,
        },
        target,
        masks: [fz, fo, free_zero, free_one],
        budget,
        work_acc: 0,
        aborted: false,
        patterns: Vec::new(),
    };
    ctx.dfs_slacks(0, slack_budget, &mut zb_vec, &mut Vec::new());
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
    local_sig: LocalSigKey,
    dir: TargetDir,
    alpha: i64,
    rhs_sum: i64,
    exact_col_sum: bool,
    cert_rows: Vec<CertRowKey>,
    fixed: Vec<(u8, u8)>,
    target: i64,
}

#[must_use]
pub(crate) fn enumerate_all_blocks_patterns(
    blocks: &[TargetBlock],
    target: i64,
    apply_fixed_local: bool,
    limits: EnumLimits,
    budget: Budget,
) -> Option<Vec<Vec<BlockPattern>>> {
    let mut cache: BTreeMap<BlockEnumKey, Vec<BlockPattern>> = BTreeMap::new();
    blocks
        .iter()
        .map(|blk| {
            let mut cert_rows: Vec<_> = blk
                .agg_cert
                .rows
                .iter()
                .map(|r| (r.lambda, r.rhs, r.terms.clone()))
                .collect();
            cert_rows.sort_unstable();
            let mut fixed: Vec<_> = if apply_fixed_local {
                blk.fixed_local
                    .iter()
                    .map(|f| (f.local_idx, f.val))
                    .collect()
            } else {
                Vec::new()
            };
            fixed.sort_unstable();
            fixed.dedup();
            let key = BlockEnumKey {
                local_sig: block_local_sig(blk),
                dir: blk.agg_cert.dir,
                alpha: blk.agg_cert.alpha,
                rhs_sum: blk.agg_cert.rhs_sum,
                exact_col_sum: blk.agg_cert.exact_col_sum,
                cert_rows,
                fixed,
                target,
            };
            if let Some(cached) = cache.get(&key) {
                return Some(cached.clone());
            }
            let PatternEnumResult::Complete(pats) = enumerate_block_patterns(
                BlockEnumInput {
                    n_w: blk.cols.len(),
                    cert: &blk.agg_cert,
                    all_local_le: &blk.local_le_rows,
                    fixed_local: &blk.fixed_local,
                },
                target,
                apply_fixed_local,
                limits,
                budget,
            ) else {
                return None;
            };
            cache.insert(key, pats.clone());
            Some(pats)
        })
        .collect()
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn gen_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) as usize) % bound
    }
}

struct BacktrackGen<'a> {
    rows: &'a [LocalLeRow],
    var_rows: &'a [Vec<(usize, i64)>],
    order: &'a [usize],
    target: usize,
    budget: Budget,
    work_acc: u64,
    aborted: bool,
    capped: bool,
    pool: Vec<BlockPattern>,
}

impl BacktrackGen<'_> {
    fn dfs(&mut self, depth: usize, ones: usize, mask: u64, min_act: &mut [i64]) {
        let rem = self.order.len() - depth;
        if self.aborted || self.capped || ones > self.target || ones + rem < self.target {
            return;
        }
        if depth == self.order.len() {
            self.pool.push(BlockPattern { mask });
            self.capped = self.pool.len() >= MAX_PRIMAL_POOL_PER_SIG;
            return;
        }
        self.work_acc += 1;
        if self.work_acc >= 256 {
            crate::work::add(self.work_acc);
            self.work_acc = 0;
            if self.budget.is_stopped() {
                self.aborted = true;
                return;
            }
        }
        let loc = self.order[depth];
        let inc = &self.var_rows[loc];
        for take_one in [true, false] {
            if (take_one && ones == self.target)
                || (!take_one && ones + rem == self.target)
                || !inc.iter().all(|&(r, a)| {
                    min_act[r].saturating_add(if take_one { a.max(0) } else { (-a).max(0) })
                        <= self.rows[r].rhs
                })
            {
                continue;
            }
            for &(r, a) in inc {
                min_act[r] += if take_one { a.max(0) } else { (-a).max(0) };
            }
            self.dfs(
                depth + 1,
                ones + usize::from(take_one),
                mask | (u64::from(take_one) << loc),
                min_act,
            );
            for &(r, a) in inc {
                min_act[r] -= if take_one { a.max(0) } else { (-a).max(0) };
            }
            if self.aborted || self.capped {
                return;
            }
        }
    }
}

fn generate_pool_for_spec(
    n_w: usize,
    rows: &[LocalLeRow],
    fz: u64,
    fo: u64,
    target: i64,
    budget: Budget,
) -> (Vec<BlockPattern>, bool) {
    let Ok(target_u) = usize::try_from(target) else {
        return (Vec::new(), false);
    };
    let fixed_ones = fo.count_ones() as usize;
    if n_w == 0 || n_w > 64 || (fz & fo) != 0 || target_u > n_w || fixed_ones > target_u {
        return (Vec::new(), false);
    }
    let (mut min_act, mut var_rows) = (vec![0_i64; rows.len()], vec![Vec::new(); n_w]);
    for (r_idx, row) in rows.iter().enumerate() {
        let mut act = 0_i64;
        for &(loc, coeff) in &row.terms {
            let (l, bit) = (usize::from(loc), 1_u64 << usize::from(loc));
            if (fo & bit) != 0 {
                act = act.saturating_add(coeff);
            } else if (fz & bit) == 0 {
                act = act.saturating_add(coeff.min(0));
                var_rows[l].push((r_idx, coeff));
            }
        }
        if act > row.rhs {
            return (Vec::new(), false);
        }
        min_act[r_idx] = act;
    }
    let mut order: Vec<usize> = (0..n_w)
        .filter(|&l| ((fz | fo) & (1_u64 << l)) == 0)
        .collect();
    order.sort_unstable_by(|&a, &b| var_rows[b].len().cmp(&var_rows[a].len()).then(a.cmp(&b)));
    let mut bt = BacktrackGen {
        rows,
        var_rows: &var_rows,
        order: &order,
        target: target_u,
        budget,
        work_acc: 0,
        aborted: false,
        capped: false,
        pool: Vec::new(),
    };
    bt.dfs(0, fixed_ones, fo, &mut min_act);
    if bt.work_acc > 0 {
        crate::work::add(bt.work_acc);
    }
    (bt.pool, bt.capped)
}

#[inline]
fn cross_row_viol(row: &MergedCross, val: i128) -> i128 {
    row.lhs
        .map_or(0, |lb| lb.saturating_sub(val).max(0))
        .saturating_add(row.rhs.map_or(0, |ub| val.saturating_sub(ub).max(0)))
}

#[inline]
fn eval_block_cross_contrib(terms: &[(u8, i64)], mask: u64) -> i128 {
    terms
        .iter()
        .filter(|&&(l, _)| ((mask >> u32::from(l)) & 1) != 0)
        .map(|&(_, c)| i128::from(c))
        .sum()
}

fn pair_sat(u_to_v: &[u64; 64], mut mask_u: u64, mask_v: u64) -> bool {
    while mask_u != 0 {
        if (mask_v & u_to_v[mask_u.trailing_zeros() as usize]) != 0 {
            return true;
        }
        mask_u &= mask_u - 1;
    }
    false
}

type BlockCrossList = Vec<(usize, Vec<(u8, i64)>)>;

struct RepairTables {
    cross_rows: Vec<MergedCross>,
    block_cross: Vec<BlockCrossList>,
    row_blocks: Vec<Vec<usize>>,
    fast_pairs: Vec<(usize, usize, [u64; 64])>,
    block_pairs: Vec<Vec<usize>>,
}

impl RepairTables {
    fn build(model: &CommonTargetModel) -> Option<Self> {
        let num_blocks = model.blocks.len();
        let (merged_terms, cross_rows) = merge_cross_rows(&model.cross_rows)?;
        let (mut block_cross, mut row_blocks) = (
            vec![Vec::new(); num_blocks],
            Vec::with_capacity(merged_terms.len()),
        );
        for (c_idx, terms) in merged_terms.into_iter().enumerate() {
            let mut by_b: BTreeMap<usize, Vec<(u8, i64)>> = BTreeMap::new();
            for (b_id, loc, coeff) in terms {
                by_b.entry(b_id).or_default().push((loc, coeff));
            }
            row_blocks.push(by_b.keys().copied().collect());
            for (b_id, b_terms) in by_b {
                block_cross[b_id].push((c_idx, b_terms));
            }
        }
        let mut fast_pairs = Vec::with_capacity(model.pair_implications.len());
        let mut block_pairs = vec![Vec::new(); num_blocks];
        for imp in &model.pair_implications {
            let mut u_to_v = [0_u64; 64];
            for &(lu, lv) in &imp.allowed_pairs {
                u_to_v[usize::from(lu)] |= 1_u64 << u32::from(lv);
            }
            let pid = fast_pairs.len();
            fast_pairs.push((imp.block_u, imp.block_v, u_to_v));
            block_pairs[imp.block_u].push(pid);
            block_pairs[imp.block_v].push(pid);
        }
        Some(Self {
            cross_rows,
            block_cross,
            row_blocks,
            fast_pairs,
            block_pairs,
        })
    }

    fn eval_violations(&self, cov: &[i128], chosen: &[BlockPattern]) -> (i128, Vec<u32>) {
        let (mut total_viol, mut viol_blocks) = (0_i128, vec![0_u32; self.block_cross.len()]);
        for (c_idx, row) in self.cross_rows.iter().enumerate() {
            let v = cross_row_viol(row, cov[c_idx]);
            if v > 0 {
                total_viol = total_viol.saturating_add(v);
                for &b in &self.row_blocks[c_idx] {
                    viol_blocks[b] += 1;
                }
            }
        }
        for &(u, v, ref m) in &self.fast_pairs {
            if !pair_sat(m, chosen[u].mask, chosen[v].mask) {
                total_viol = total_viol.saturating_add(2);
                viol_blocks[u] += 2;
                viol_blocks[v] += 2;
            }
        }
        (total_viol, viol_blocks)
    }

    fn local_viol(
        &self,
        w: usize,
        cm: u64,
        chosen: &[BlockPattern],
        cov_without_w: &[i128],
    ) -> i128 {
        let cv = self.block_cross[w].iter().fold(0_i128, |acc, (c_idx, t)| {
            acc.saturating_add(cross_row_viol(
                &self.cross_rows[*c_idx],
                cov_without_w[*c_idx] + eval_block_cross_contrib(t, cm),
            ))
        });
        let pv = self.block_pairs[w]
            .iter()
            .filter(|&&p| {
                let (u, v, ref m) = self.fast_pairs[p];
                !if u == w {
                    pair_sat(m, cm, chosen[v].mask)
                } else {
                    pair_sat(m, chosen[u].mask, cm)
                }
            })
            .count() as i128;
        cv.saturating_add(2 * pv)
    }

    fn pick_best_move(
        &self,
        w: usize,
        pools: &[Vec<BlockPattern>],
        st: &RepairState,
        base_other: i128,
        step: usize,
        rng: &mut SplitMix64,
    ) -> (usize, u64) {
        let (pool, old_idx) = (&pools[w], st.chosen_idx[w]);
        let pool_len = pool.len();
        let eval_count = pool_len.min(MAX_EVAL_CANDS_PER_STEP);
        let (start_off, stride) = if eval_count < pool_len {
            (rng.gen_usize(pool_len), (pool_len / eval_count).max(1))
        } else {
            (0, 1)
        };
        let (mut best_score, mut best_cand, mut ties) = (i128::MAX, old_idx, 0usize);
        for k in 0..eval_count {
            let ci = (start_off + k * stride) % pool_len;
            if ci == old_idx {
                continue;
            }
            let ct =
                base_other.saturating_add(self.local_viol(w, pool[ci].mask, &st.chosen, &st.cov));
            let score = ct.saturating_add(i128::from(ct > 0 && st.tabu[w][ci] > step));
            if score < best_score {
                (best_score, best_cand, ties) = (score, ci, 1);
                if ct == 0 {
                    break;
                }
            } else if score == best_score {
                ties += 1;
                if rng.gen_usize(ties) == 0 {
                    best_cand = ci;
                }
            }
        }
        (best_cand, (eval_count as u64).max(1))
    }
}

struct RepairState {
    chosen_idx: Vec<usize>,
    chosen: Vec<BlockPattern>,
    cov: Vec<i128>,
    tabu: Vec<Vec<usize>>,
}

impl RepairState {
    fn replace_block(&mut self, tbl: &RepairTables, w: usize, ni: usize, pat: BlockPattern) {
        let (om, nm) = (self.chosen[w].mask, pat.mask);
        for (c_idx, t) in &tbl.block_cross[w] {
            self.cov[*c_idx] += eval_block_cross_contrib(t, nm) - eval_block_cross_contrib(t, om);
        }
        self.chosen_idx[w] = ni;
        self.chosen[w] = pat;
    }
}

fn repair_block_patterns(
    model: &CommonTargetModel,
    pools: &[Vec<BlockPattern>],
    seed: u64,
    budget: Budget,
) -> Option<Vec<BlockPattern>> {
    let num_blocks = model.blocks.len();
    (pools.len() == num_blocks && pools.iter().all(|p| !p.is_empty())).then_some(())?;
    let tbl = RepairTables::build(model)?;
    let (mut rng, mut work_acc) = (SplitMix64(seed ^ 0xA5A5_5A5A_1234_5678), 0_u64);
    for _ in 0..REPAIR_RESTARTS {
        if budget.is_stopped() {
            break;
        }
        let chosen_idx: Vec<usize> = (0..num_blocks)
            .map(|w| rng.gen_usize(pools[w].len()))
            .collect();
        let chosen: Vec<BlockPattern> = (0..num_blocks).map(|w| pools[w][chosen_idx[w]]).collect();
        let mut cov = vec![0_i128; tbl.cross_rows.len()];
        for (w, pat) in chosen.iter().enumerate() {
            for (c_idx, terms) in &tbl.block_cross[w] {
                cov[*c_idx] += eval_block_cross_contrib(terms, pat.mask);
            }
        }
        let mut st = RepairState {
            chosen_idx,
            chosen,
            cov,
            tabu: pools.iter().map(|p| vec![0; p.len()]).collect(),
        };
        let (mut best_viol, mut stale) = (i128::MAX, 0usize);

        for step in 1..=REPAIR_MAX_STEPS {
            if step.is_multiple_of(8) && budget.is_stopped() {
                break;
            }
            let (total_viol, viol_blocks) = tbl.eval_violations(&st.cov, &st.chosen);
            if total_viol == 0 {
                if work_acc > 0 {
                    crate::work::add(work_acc);
                }
                return Some(st.chosen);
            }
            if total_viol < best_viol {
                best_viol = total_viol;
                stale = 0;
            } else {
                stale += 1;
            }
            if stale >= REPAIR_STAGNATION_LIMIT {
                stale = 0;
                for _ in 0..2.min(num_blocks) {
                    let w = rng.gen_usize(num_blocks);
                    if pools[w].len() > 1 {
                        let ni = rng.gen_usize(pools[w].len());
                        st.replace_block(&tbl, w, ni, pools[w][ni]);
                    }
                }
                continue;
            }
            let active_viol: Vec<usize> = (0..num_blocks)
                .filter(|&w| viol_blocks[w] > 0 && pools[w].len() > 1)
                .collect();
            let w = if active_viol.is_empty() {
                rng.gen_usize(num_blocks)
            } else {
                active_viol[rng.gen_usize(active_viol.len())]
            };
            if pools[w].len() <= 1 {
                continue;
            }
            let (old_idx, old_mask) = (st.chosen_idx[w], st.chosen[w].mask);
            for (c_idx, t) in &tbl.block_cross[w] {
                st.cov[*c_idx] -= eval_block_cross_contrib(t, old_mask);
            }
            let base_other =
                total_viol.saturating_sub(tbl.local_viol(w, old_mask, &st.chosen, &st.cov));
            let (best_cand, eval_work) =
                tbl.pick_best_move(w, pools, &st, base_other, step, &mut rng);
            st.tabu[w][old_idx] = step + 5;
            st.chosen_idx[w] = best_cand;
            st.chosen[w] = pools[w][best_cand];
            for (c_idx, terms) in &tbl.block_cross[w] {
                st.cov[*c_idx] += eval_block_cross_contrib(terms, st.chosen[w].mask);
            }
            work_acc += eval_work;
            if work_acc >= 4096 {
                crate::work::add(work_acc);
                work_acc = 0;
            }
        }
    }
    if work_acc > 0 {
        crate::work::add(work_acc);
    }
    None
}

fn run_fast_fbbt_fixpoint(prob: &mut MipProblem, budget: Budget) -> bool {
    let (mut lb, mut ub): (Vec<f64>, Vec<f64>) = prob.vars.iter().map(|v| (v.lb, v.ub)).unzip();
    let (mut cols_buf, mut work_acc) = (Vec::new(), 0_u64);
    for _ in 0..FBBT_MAX_PASSES {
        if budget.is_stopped() {
            break;
        }
        let mut changed = false;
        for row in prob
            .rows
            .iter()
            .filter(|r| r.sense != RowSense::Free && !r.cols.is_empty())
        {
            work_acc += row.cols.len() as u64;
            let lhs = match row.sense {
                RowSense::Ge | RowSense::Eq => row.lhs,
                RowSense::Le if row.lhs.is_finite() => row.lhs,
                RowSense::Le | RowSense::Free => f64::NEG_INFINITY,
            };
            let rhs = match row.sense {
                RowSense::Le | RowSense::Eq => row.rhs,
                RowSense::Ge if row.rhs.is_finite() => row.rhs,
                RowSense::Ge | RowSense::Free => f64::INFINITY,
            };
            cols_buf.clear();
            cols_buf.extend(row.cols.iter().map(|c| c.as_usize()));
            let act = compute_row_activity(&cols_buf, &row.vals, &lb, &ub);
            if (rhs.is_finite() && act.inf_min == 0 && act.fin_min > rhs + 1e-6)
                || (lhs.is_finite() && act.inf_max == 0 && act.fin_max < lhs - 1e-6)
            {
                crate::work::add(work_acc);
                return false;
            }
            if (rhs.is_finite() && act.inf_min <= 1) || (lhs.is_finite() && act.inf_max <= 1) {
                for (&j, &a) in cols_buf.iter().zip(&row.vals) {
                    if a != 0.0
                        && let Some((nl, nu)) = implied_var_bounds(
                            prob.vars[j].var_type,
                            act,
                            lhs,
                            rhs,
                            a,
                            lb[j],
                            ub[j],
                        )
                    {
                        lb[j] = nl;
                        ub[j] = nu;
                        changed = true;
                        if lb[j] > ub[j] + 1e-6 {
                            crate::work::add(work_acc);
                            return false;
                        }
                    }
                }
            }
        }
        if work_acc >= 4096 {
            crate::work::add(work_acc);
            work_acc = 0;
        }
        if !changed {
            break;
        }
    }
    if work_acc > 0 {
        crate::work::add(work_acc);
    }
    for (j, var) in prob.vars.iter_mut().enumerate() {
        if lb[j] > ub[j] + 1e-6 {
            return false;
        }
        let mid = f64::midpoint(lb[j], ub[j]);
        var.lb = if lb[j] > ub[j] { mid } else { lb[j] };
        var.ub = if lb[j] > ub[j] { mid } else { ub[j] };
    }
    true
}

#[must_use]
pub(crate) fn lift_block_assignment_to_original(
    prob: &MipProblem,
    model: &CommonTargetModel,
    target: i64,
    chosen_masks: &[BlockPattern],
    toggles: &SolverToggles,
    seed: u64,
    budget: Budget,
) -> Option<Vec<f64>> {
    (chosen_masks.len() == model.blocks.len() && !budget.is_stopped()).then_some(())?;
    let mut residual = prob.clone();
    let fix = |res: &mut MipProblem, col: usize, v: f64| -> Option<()> {
        (v >= res.vars[col].lb - 1e-9 && v <= res.vars[col].ub + 1e-9).then(|| {
            res.vars[col].lb = v;
            res.vars[col].ub = v;
        })
    };
    fix(&mut residual, model.target_col, target as f64)?;
    for (blk, &pat) in model.blocks.iter().zip(chosen_masks) {
        for (loc, &col) in blk.cols.iter().enumerate() {
            fix(&mut residual, col, f64::from(((pat.mask >> loc) & 1) as u8))?;
        }
    }
    run_fast_fbbt_fixpoint(&mut residual, budget).then_some(())?;
    let cand: Vec<f64> = residual
        .vars
        .iter()
        .map(|var| {
            let is_int = is_integer_col(var);
            if (var.ub - var.lb).abs() <= 1e-9 {
                if is_int { var.lb.round() } else { var.lb }
            } else if var.lb <= 0.0 && 0.0 <= var.ub {
                0.0
            } else if var.lb.is_finite() {
                if is_int { var.lb.ceil() } else { var.lb }
            } else if var.ub.is_finite() {
                if is_int { var.ub.floor() } else { var.ub }
            } else {
                0.0
            }
        })
        .collect();
    if verify_original_solution(prob, &cand).is_some() {
        return Some(cand);
    }
    let rem_s = budget.remaining_secs();
    let rem_work = budget
        .work_limit()
        .map_or(Some(LIFT_SUBMIP_WORK_CAP), |lim| {
            let r = lim.saturating_sub(crate::work::current());
            (r > 0).then_some(r.min(LIFT_SUBMIP_WORK_CAP))
        })?;
    (!budget.is_stopped() && (budget.is_deterministic() || rem_s > 0.05)).then_some(())?;
    let mut child_toggles = toggles.without_tree_cuts();
    for c in [
        Component::TargetReform,
        Component::AssignmentPricing,
        Component::SeparatorDecomp,
        Component::BlockProjection,
    ] {
        child_toggles.disable(c);
    }
    let out = solve_mip(
        &residual,
        &SolveConfig {
            time_limit_s: if budget.is_deterministic() {
                60.0
            } else {
                rem_s.min(LIFT_SUBMIP_TIME_CAP_S)
            },
            threads: 1,
            seed: seed.wrapping_add(0x517C_C1B7),
            deterministic: budget.is_deterministic(),
            work_limit: Some(rem_work),
            toggles: child_toggles,
            ..SolveConfig::default()
        },
    );
    crate::work::add(out.stats.work_units);
    let sol = out.solution?;
    verify_original_solution(prob, &sol.values)?;
    Some(sol.values)
}

#[must_use]
pub(crate) fn construct_primal_for_target(
    prob: &MipProblem,
    model: &CommonTargetModel,
    target: i64,
    toggles: &SolverToggles,
    seed: u64,
    budget: Budget,
) -> Option<Vec<f64>> {
    let (mut unfixed, mut fixed) = (
        BTreeMap::<LocalSigKey, (Vec<BlockPattern>, bool)>::new(),
        BTreeMap::<(LocalSigKey, u64, u64), Vec<BlockPattern>>::new(),
    );
    let pools: Vec<Vec<BlockPattern>> = model
        .blocks
        .iter()
        .map(|blk| {
            (!budget.is_stopped()).then_some(())?;
            let (fz, fo) = block_fixed_masks(blk.cols.len(), &blk.fixed_local)?;
            ((fz & fo) == 0).then_some(())?;
            let sig = block_local_sig(blk);
            let make_pool = |z, o| {
                generate_pool_for_spec(blk.cols.len(), &blk.local_le_rows, z, o, target, budget)
            };
            let pool = if fz == 0 && fo == 0 {
                unfixed
                    .entry(sig)
                    .or_insert_with(|| make_pool(0, 0))
                    .0
                    .clone()
            } else if let Some((pats, false)) = unfixed.get(&sig) {
                pats.iter()
                    .copied()
                    .filter(|p| (p.mask & fz) == 0 && (p.mask & fo) == fo)
                    .collect()
            } else {
                fixed
                    .entry((sig, fz, fo))
                    .or_insert_with(|| make_pool(fz, fo).0)
                    .clone()
            };
            (!pool.is_empty()).then_some(pool)
        })
        .collect::<Option<_>>()?;
    let chosen_masks = repair_block_patterns(model, &pools, seed, budget)?;
    lift_block_assignment_to_original(prob, model, target, &chosen_masks, toggles, seed, budget)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pattern_satisfies_local_le_handles_large_i64_cancellation_without_overflow() {
        let big = 5_000_000_000_000_000_000_i64;
        let row = LocalLeRow {
            orig_row: 0,
            sign: 1,
            terms: vec![(0, big), (1, big), (2, -big)],
            rhs: big,
        };
        assert!(pattern_satisfies_local_le(
            0b111,
            std::slice::from_ref(&row)
        ));
        assert!(!pattern_satisfies_local_le(0b011, &[row]));
    }
}

//! Bounded valid local pattern pool generation for primal common-target construction.

use crate::budget::Budget;
use crate::search::target_reform_detect::{LocalLeRow, TargetBlock};
use crate::search::target_reform_enum::BlockPattern;
use std::collections::BTreeMap;

const MAX_PRIMAL_POOL_PER_SIG: usize = 16_384;

struct BacktrackGen<'a> {
    rows: &'a [LocalLeRow],
    var_rows: &'a [Vec<(usize, i64)>],
    order: &'a [usize],
    target: usize,
    max_pool: usize,
    budget: Budget,
    work_acc: u64,
    aborted: bool,
    capped: bool,
    pool: Vec<BlockPattern>,
}

impl BacktrackGen<'_> {
    fn dfs(&mut self, depth: usize, ones: usize, mask: u64, min_act: &mut [i64]) {
        if self.aborted || self.capped {
            return;
        }
        let rem = self.order.len() - depth;
        if ones > self.target || ones + rem < self.target {
            return;
        }
        if depth == self.order.len() {
            if ones == self.target {
                self.pool.push(BlockPattern { mask });
                if self.pool.len() >= self.max_pool {
                    self.capped = true;
                }
            }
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

        if ones < self.target
            && inc
                .iter()
                .all(|&(r, a)| min_act[r].saturating_add(a.max(0)) <= self.rows[r].rhs)
        {
            for &(r, a) in inc {
                min_act[r] += a.max(0);
            }
            self.dfs(depth + 1, ones + 1, mask | (1_u64 << loc), min_act);
            for &(r, a) in inc {
                min_act[r] -= a.max(0);
            }
            if self.aborted || self.capped {
                return;
            }
        }

        if ones + rem > self.target
            && inc.iter().all(|&(r, a)| {
                let d = (-a).max(0);
                d == 0 || min_act[r].saturating_add(d) <= self.rows[r].rhs
            })
        {
            for &(r, a) in inc {
                let d = (-a).max(0);
                if d > 0 {
                    min_act[r] += d;
                }
            }
            self.dfs(depth + 1, ones, mask, min_act);
            for &(r, a) in inc {
                let d = (-a).max(0);
                if d > 0 {
                    min_act[r] -= d;
                }
            }
        }
    }
}

fn generate_pool_for_spec(
    n_w: usize,
    local_le_rows: &[LocalLeRow],
    fixed_zero_mask: u64,
    fixed_one_mask: u64,
    target: i64,
    max_pool: usize,
    budget: Budget,
) -> (Vec<BlockPattern>, bool) {
    if n_w == 0 || n_w > 64 || target < 0 || (fixed_zero_mask & fixed_one_mask) != 0 {
        return (Vec::new(), false);
    }
    let Ok(target_u) = usize::try_from(target) else {
        return (Vec::new(), false);
    };
    let fixed_ones = fixed_one_mask.count_ones() as usize;
    if target_u > n_w || fixed_ones > target_u {
        return (Vec::new(), false);
    }

    let mut min_act = vec![0_i64; local_le_rows.len()];
    let mut var_rows: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n_w];
    for (r_idx, row) in local_le_rows.iter().enumerate() {
        let mut act = 0_i64;
        for &(loc, coeff) in &row.terms {
            let l = usize::from(loc);
            let bit = 1_u64 << l;
            if (fixed_one_mask & bit) != 0 {
                act = act.saturating_add(coeff);
            } else if (fixed_zero_mask & bit) == 0 {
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
        .filter(|&l| {
            let bit = 1_u64 << l;
            (fixed_zero_mask & bit) == 0 && (fixed_one_mask & bit) == 0
        })
        .collect();
    order.sort_unstable_by(|&a, &b| var_rows[b].len().cmp(&var_rows[a].len()).then(a.cmp(&b)));

    let mut bt = BacktrackGen {
        rows: local_le_rows,
        var_rows: &var_rows,
        order: &order,
        target: target_u,
        max_pool,
        budget,
        work_acc: 0,
        aborted: false,
        capped: false,
        pool: Vec::new(),
    };
    bt.dfs(0, fixed_ones, fixed_one_mask, &mut min_act);
    if bt.work_acc > 0 {
        crate::work::add(bt.work_acc);
    }
    (bt.pool, bt.capped)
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

fn block_fixed_masks(block: &TargetBlock) -> (u64, u64) {
    let (mut z, mut o) = (0_u64, 0_u64);
    for fv in &block.fixed_local {
        let bit = 1_u64 << u32::from(fv.local_idx);
        if fv.val == 0 {
            z |= bit;
        } else {
            o |= bit;
        }
    }
    (z, o)
}

/// Generates bounded valid local pattern pools for all blocks at `target`, respecting `fixed_local`.
#[must_use]
pub fn generate_primal_pattern_pools(
    blocks: &[TargetBlock],
    target: i64,
    budget: Budget,
) -> Option<Vec<Vec<BlockPattern>>> {
    let mut unfixed_cache: BTreeMap<LocalSigKey, (Vec<BlockPattern>, bool)> = BTreeMap::new();
    let mut fixed_cache: BTreeMap<(LocalSigKey, u64, u64), Vec<BlockPattern>> = BTreeMap::new();
    let mut pools = Vec::with_capacity(blocks.len());

    for blk in blocks {
        if budget.is_stopped() {
            return None;
        }
        let (fz, fo) = block_fixed_masks(blk);
        if (fz & fo) != 0 {
            return None;
        }
        let sig = block_local_sig(blk);
        if fz == 0 && fo == 0 {
            let entry = unfixed_cache.entry(sig).or_insert_with(|| {
                generate_pool_for_spec(
                    blk.cols.len(),
                    &blk.local_le_rows,
                    0,
                    0,
                    target,
                    MAX_PRIMAL_POOL_PER_SIG,
                    budget,
                )
            });
            if entry.0.is_empty() {
                return None;
            }
            pools.push(entry.0.clone());
        } else {
            let reuse_filtered = unfixed_cache.get(&sig).and_then(|(pats, capped)| {
                (!capped).then(|| {
                    pats.iter()
                        .copied()
                        .filter(|p| (p.mask & fz) == 0 && (p.mask & fo) == fo)
                        .collect::<Vec<_>>()
                })
            });
            let pool = if let Some(filtered) = reuse_filtered {
                filtered
            } else {
                let key = (sig, fz, fo);
                if let Some(cached) = fixed_cache.get(&key) {
                    cached.clone()
                } else {
                    let (gen_pool, _) = generate_pool_for_spec(
                        blk.cols.len(),
                        &blk.local_le_rows,
                        fz,
                        fo,
                        target,
                        MAX_PRIMAL_POOL_PER_SIG,
                        budget,
                    );
                    fixed_cache.insert(key, gen_pool.clone());
                    gen_pool
                }
            };
            if pool.is_empty() {
                return None;
            }
            pools.push(pool);
        }
    }
    Some(pools)
}

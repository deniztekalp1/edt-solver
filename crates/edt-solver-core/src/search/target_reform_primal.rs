//! Primal pattern construction, deterministic single-position repair, and name-free lifting.
//!
//! Strictly primal-only: NEVER emits dual bounds. Every returned full-space solution is verified
//! independently via [`crate::search::heuristics::verify_original_solution`].

#[path = "target_reform_lift.rs"]
mod lift;
#[path = "target_reform_pool.rs"]
mod pool;

pub use lift::lift_block_assignment_to_original;
pub use pool::generate_primal_pattern_pools;

use crate::budget::Budget;
use crate::problem::MipProblem;
use crate::search::target_reform_detect::CommonTargetModel;
use crate::search::target_reform_enum::BlockPattern;
use crate::toggles::SolverToggles;
use std::collections::BTreeMap;

const MAX_EVAL_CANDS_PER_STEP: usize = 4_096;
const REPAIR_RESTARTS: usize = 12;
const REPAIR_MAX_STEPS: usize = 500;
const REPAIR_STAGNATION_LIMIT: usize = 20;

#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
}

#[derive(Debug, Clone)]
struct RepairCrossRow {
    lhs: Option<i64>,
    rhs: Option<i64>,
}

#[derive(Debug, Clone)]
struct FastPairImp {
    block_u: usize,
    block_v: usize,
    u_to_v_mask: [u64; 64],
}

impl FastPairImp {
    fn is_satisfied(&self, mask_u: u64, mask_v: u64) -> bool {
        let mut tmp = mask_u;
        while tmp != 0 {
            let ju = tmp.trailing_zeros() as usize;
            tmp &= tmp - 1;
            if (mask_v & self.u_to_v_mask[ju]) != 0 {
                return true;
            }
        }
        false
    }
}

#[inline]
fn cross_row_viol(row: &RepairCrossRow, val: i64) -> i64 {
    let mut v = 0_i64;
    if let Some(lb) = row.lhs
        && val < lb
    {
        v += lb - val;
    }
    if let Some(ub) = row.rhs
        && val > ub
    {
        v += val - ub;
    }
    v
}

#[inline]
fn eval_block_cross_contrib(terms: &[(u8, i64)], mask: u64) -> i64 {
    let mut acc = 0_i64;
    for &(loc, coeff) in terms {
        if ((mask >> u32::from(loc)) & 1) != 0 {
            acc += coeff;
        }
    }
    acc
}

type CrossExprKey = Vec<(usize, u8, i64)>;
type CrossBoundsPair = (Option<i64>, Option<i64>);
type BlockCrossList = Vec<(usize, Vec<(u8, i64)>)>;

struct RepairData {
    cross_rows: Vec<RepairCrossRow>,
    block_cross: Vec<BlockCrossList>,
    row_blocks: Vec<Vec<usize>>,
    fast_pairs: Vec<FastPairImp>,
    block_pairs: Vec<Vec<usize>>,
}

impl RepairData {
    fn build(model: &CommonTargetModel) -> Self {
        let num_blocks = model.blocks.len();
        let mut merged: BTreeMap<CrossExprKey, CrossBoundsPair> = BTreeMap::new();
        for cr in &model.cross_rows {
            let e = merged.entry(cr.terms.clone()).or_insert((None, None));
            if let Some(lb) = cr.lhs {
                e.0 = Some(e.0.map_or(lb, |p| p.max(lb)));
            }
            if let Some(ub) = cr.rhs {
                e.1 = Some(e.1.map_or(ub, |p| p.min(ub)));
            }
        }
        let mut cross_rows = Vec::with_capacity(merged.len());
        let mut block_cross: Vec<BlockCrossList> = vec![Vec::new(); num_blocks];
        let mut row_blocks: Vec<Vec<usize>> = Vec::with_capacity(merged.len());
        for (terms, (lhs, rhs)) in merged {
            let c_idx = cross_rows.len();
            cross_rows.push(RepairCrossRow { lhs, rhs });
            let mut by_b: BTreeMap<usize, Vec<(u8, i64)>> = BTreeMap::new();
            for (b_id, loc, coeff) in terms {
                by_b.entry(b_id).or_default().push((loc, coeff));
            }
            let mut b_list = Vec::with_capacity(by_b.len());
            for (b_id, b_terms) in by_b {
                b_list.push(b_id);
                block_cross[b_id].push((c_idx, b_terms));
            }
            row_blocks.push(b_list);
        }

        let mut fast_pairs = Vec::with_capacity(model.pair_implications.len());
        let mut block_pairs: Vec<Vec<usize>> = vec![Vec::new(); num_blocks];
        for imp in &model.pair_implications {
            let p_idx = fast_pairs.len();
            let mut u_to_v_mask = [0_u64; 64];
            for &(lu, lv) in &imp.allowed_pairs {
                u_to_v_mask[usize::from(lu)] |= 1_u64 << u32::from(lv);
            }
            fast_pairs.push(FastPairImp {
                block_u: imp.block_u,
                block_v: imp.block_v,
                u_to_v_mask,
            });
            block_pairs[imp.block_u].push(p_idx);
            block_pairs[imp.block_v].push(p_idx);
        }

        Self {
            cross_rows,
            block_cross,
            row_blocks,
            fast_pairs,
            block_pairs,
        }
    }

    fn compute_violations(&self, cov: &[i64], chosen: &[BlockPattern]) -> (i64, Vec<u32>) {
        let mut cross_viol = 0_i64;
        let mut viol_blocks = vec![0_u32; chosen.len()];
        for (c_idx, row) in self.cross_rows.iter().enumerate() {
            let v = cross_row_viol(row, cov[c_idx]);
            if v > 0 {
                cross_viol += v;
                for &b in &self.row_blocks[c_idx] {
                    viol_blocks[b] += 1;
                }
            }
        }
        let mut pair_viol = 0_i64;
        for fp in &self.fast_pairs {
            if !fp.is_satisfied(chosen[fp.block_u].mask, chosen[fp.block_v].mask) {
                pair_viol += 1;
                viol_blocks[fp.block_u] += 2;
                viol_blocks[fp.block_v] += 2;
            }
        }
        (cross_viol + 2 * pair_viol, viol_blocks)
    }
}

struct MoveEvalCtx<'a> {
    data: &'a RepairData,
    pools: &'a [Vec<BlockPattern>],
    chosen_idx: Vec<usize>,
    chosen: Vec<BlockPattern>,
    cov: Vec<i64>,
    tabu_until: Vec<Vec<usize>>,
}

impl MoveEvalCtx<'_> {
    fn perturb(&mut self, rng: &mut SplitMix64) {
        let num_blocks = self.chosen.len();
        for _ in 0..2.min(num_blocks) {
            let w = rng.gen_usize(num_blocks);
            if self.pools[w].len() <= 1 {
                continue;
            }
            let old_mask = self.chosen[w].mask;
            let new_i = rng.gen_usize(self.pools[w].len());
            let new_mask = self.pools[w][new_i].mask;
            for (c_idx, terms) in &self.data.block_cross[w] {
                self.cov[*c_idx] += eval_block_cross_contrib(terms, new_mask)
                    - eval_block_cross_contrib(terms, old_mask);
            }
            self.chosen_idx[w] = new_i;
            self.chosen[w] = self.pools[w][new_i];
        }
    }

    fn pick_best_move(
        &self,
        w: usize,
        old_idx: usize,
        base_other_viol: i64,
        step: usize,
        rng: &mut SplitMix64,
    ) -> (usize, usize) {
        let pool = &self.pools[w];
        let pool_len = pool.len();
        let eval_count = pool_len.min(MAX_EVAL_CANDS_PER_STEP);
        let start_off = if eval_count < pool_len {
            rng.gen_usize(pool_len)
        } else {
            0
        };
        let stride = if eval_count < pool_len {
            (pool_len / eval_count).max(1)
        } else {
            1
        };

        let mut best_score = i64::MAX;
        let mut best_cand = old_idx;
        let mut tie_count = 0usize;

        for k in 0..eval_count {
            let cand_i = (start_off + k * stride) % pool_len;
            if cand_i == old_idx {
                continue;
            }
            let cand_mask = pool[cand_i].mask;
            let mut cv = 0_i64;
            for (c_idx, terms) in &self.data.block_cross[w] {
                let nv = self.cov[*c_idx] + eval_block_cross_contrib(terms, cand_mask);
                cv += cross_row_viol(&self.data.cross_rows[*c_idx], nv);
            }
            let mut pv = 0_i64;
            for &p_idx in &self.data.block_pairs[w] {
                let fp = &self.data.fast_pairs[p_idx];
                let sat = if fp.block_u == w {
                    fp.is_satisfied(cand_mask, self.chosen[fp.block_v].mask)
                } else {
                    fp.is_satisfied(self.chosen[fp.block_u].mask, cand_mask)
                };
                if !sat {
                    pv += 1;
                }
            }
            let cand_total = base_other_viol + cv + 2 * pv;
            let tabu_pen = i64::from(cand_total > 0 && self.tabu_until[w][cand_i] > step);
            let score = cand_total + tabu_pen;
            if score < best_score {
                best_score = score;
                best_cand = cand_i;
                tie_count = 1;
                if cand_total == 0 {
                    break;
                }
            } else if score == best_score {
                tie_count += 1;
                if rng.gen_usize(tie_count) == 0 {
                    best_cand = cand_i;
                }
            }
        }
        (best_cand, eval_count)
    }

    fn apply_step(&mut self, w: usize, total_viol: i64, step: usize, rng: &mut SplitMix64) -> u64 {
        let old_idx = self.chosen_idx[w];
        let old_mask = self.chosen[w].mask;

        let mut old_local_cross = 0_i64;
        for (c_idx, terms) in &self.data.block_cross[w] {
            old_local_cross += cross_row_viol(&self.data.cross_rows[*c_idx], self.cov[*c_idx]);
            self.cov[*c_idx] -= eval_block_cross_contrib(terms, old_mask);
        }
        let mut old_local_pair = 0_i64;
        for &p_idx in &self.data.block_pairs[w] {
            let fp = &self.data.fast_pairs[p_idx];
            if !fp.is_satisfied(self.chosen[fp.block_u].mask, self.chosen[fp.block_v].mask) {
                old_local_pair += 1;
            }
        }
        let base_other_viol = total_viol - (old_local_cross + 2 * old_local_pair);
        let (best_cand, eval_count) = self.pick_best_move(w, old_idx, base_other_viol, step, rng);
        self.tabu_until[w][old_idx] = step + 5;
        self.chosen_idx[w] = best_cand;
        self.chosen[w] = self.pools[w][best_cand];
        for (c_idx, terms) in &self.data.block_cross[w] {
            self.cov[*c_idx] += eval_block_cross_contrib(terms, self.chosen[w].mask);
        }
        (eval_count as u64).max(1)
    }
}

/// Runs deterministic single-position pattern repair to satisfy all cross rows and pair implications.
#[must_use]
pub fn repair_block_patterns(
    model: &CommonTargetModel,
    pools: &[Vec<BlockPattern>],
    seed: u64,
    budget: Budget,
) -> Option<Vec<BlockPattern>> {
    let num_blocks = model.blocks.len();
    if pools.len() != num_blocks || pools.iter().any(Vec::is_empty) {
        return None;
    }
    let data = RepairData::build(model);
    let mut rng = SplitMix64::new(seed ^ 0xA5A5_5A5A_1234_5678);
    let mut work_acc = 0_u64;

    for _restart in 0..REPAIR_RESTARTS {
        if budget.is_stopped() {
            break;
        }
        let chosen_idx: Vec<usize> = (0..num_blocks)
            .map(|w| rng.gen_usize(pools[w].len()))
            .collect();
        let chosen: Vec<BlockPattern> = (0..num_blocks).map(|w| pools[w][chosen_idx[w]]).collect();
        let mut cov = vec![0_i64; data.cross_rows.len()];
        for (w, pat) in chosen.iter().enumerate() {
            for (c_idx, terms) in &data.block_cross[w] {
                cov[*c_idx] += eval_block_cross_contrib(terms, pat.mask);
            }
        }
        let mut state = MoveEvalCtx {
            data: &data,
            pools,
            chosen_idx,
            chosen,
            cov,
            tabu_until: pools.iter().map(|p| vec![0; p.len()]).collect(),
        };

        let mut best_viol = i64::MAX;
        let mut stale_steps = 0usize;
        for step in 1..=REPAIR_MAX_STEPS {
            if step.is_multiple_of(8) && budget.is_stopped() {
                break;
            }
            let (total_viol, viol_blocks) = data.compute_violations(&state.cov, &state.chosen);
            if total_viol == 0 {
                if work_acc > 0 {
                    crate::work::add(work_acc);
                }
                return Some(state.chosen);
            }
            if total_viol < best_viol {
                best_viol = total_viol;
                stale_steps = 0;
            } else {
                stale_steps += 1;
            }
            if stale_steps >= REPAIR_STAGNATION_LIMIT {
                stale_steps = 0;
                state.perturb(&mut rng);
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
            work_acc += state.apply_step(w, total_viol, step, &mut rng);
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

/// Attempts full primal construction + lifting at `target_primal`.
#[must_use]
pub fn construct_primal_for_target(
    prob: &MipProblem,
    model: &CommonTargetModel,
    target_primal: i64,
    toggles: &SolverToggles,
    seed: u64,
    budget: Budget,
) -> Option<Vec<f64>> {
    let pools = generate_primal_pattern_pools(&model.blocks, target_primal, budget)?;
    let chosen_masks = repair_block_patterns(model, &pools, seed, budget)?;
    lift_block_assignment_to_original(
        prob,
        model,
        target_primal,
        &chosen_masks,
        toggles,
        seed,
        budget,
    )
}

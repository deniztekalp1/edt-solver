//! General multi-resource capped-load exact DP pricing (`R >= 1` resources).

use crate::reformulate::Rat128;
use crate::search::assign_pricing_detect::{MachineType, ResourceKind};
use crate::search::assign_pricing_dp::{
    CardSpec, MAX_TOP_K, PricingLimits, PricingOutcome, ScaledPrices, finalize_patterns,
};
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
struct GenEntry<C> {
    cost: C,
    prev_state: usize,
    prev_rank: usize,
    took: bool,
}

fn insert_gen_topk<C: Ord + Copy>(list: &mut Vec<GenEntry<C>>, cand: GenEntry<C>, k: usize) {
    if list.len() == k && cand.cost >= list[k - 1].cost {
        return;
    }
    let pos = list.partition_point(|e| e.cost <= cand.cost);
    if pos < k {
        list.insert(pos, cand);
        if list.len() > k {
            list.pop();
        }
    }
}

fn trace_gen_pattern<C: Copy>(
    layers: &[Vec<Vec<GenEntry<C>>>],
    n: usize,
    mut state: usize,
    mut rank: usize,
) -> Vec<usize> {
    let mut items = Vec::new();
    for item in (0..n).rev() {
        let e = layers[item + 1][state][rank];
        if e.took {
            items.push(item);
        }
        state = e.prev_state;
        rank = e.prev_rank;
    }
    items.reverse();
    items
}

fn step_gen_res_i128(
    mt: &MachineType,
    res_pen: &[i128],
    loads: &[u64],
    item: usize,
) -> Option<(Vec<u64>, i128)> {
    let mut next = Vec::with_capacity(loads.len());
    let mut ov_cost = 0i128;
    for (r_idx, res) in mt.resources.iter().enumerate() {
        let sum = u128::from(loads[r_idx]) + u128::from(res.weights[item]);
        let cap = u128::from(res.cap);
        if res.kind == ResourceKind::Hard {
            if sum > cap {
                return None;
            }
            next.push(sum as u64);
        } else if sum <= cap {
            next.push(sum as u64);
        } else {
            let ov = i128::try_from(sum - cap).ok()?;
            ov_cost += ov * res_pen[r_idx];
            next.push(res.cap);
        }
    }
    Some((next, ov_cost))
}

fn step_gen_res_rat(mt: &MachineType, loads: &[u64], item: usize) -> Option<(Vec<u64>, Rat128)> {
    let mut next = Vec::with_capacity(loads.len());
    let mut ov_cost = Rat128::ZERO;
    for res in &mt.resources {
        let r_idx = next.len();
        let sum = u128::from(loads[r_idx]) + u128::from(res.weights[item]);
        let cap = u128::from(res.cap);
        if res.kind == ResourceKind::Hard {
            if sum > cap {
                return None;
            }
            next.push(sum as u64);
        } else if sum <= cap {
            next.push(sum as u64);
        } else {
            let ov = i128::try_from(sum - cap).ok()?;
            let add = res.scaled_penalty.checked_mul(Rat128::from_i128(ov))?;
            ov_cost = ov_cost.checked_add(add)?;
            next.push(res.cap);
        }
    }
    Some((next, ov_cost))
}

fn run_general_dp_core<C, F>(
    mt: &MachineType,
    k: usize,
    limits: PricingLimits,
    zero: C,
    step_cost: F,
) -> Option<Vec<Vec<usize>>>
where
    C: Ord + Copy,
    F: Fn(&[u64], usize, C) -> Option<(Vec<u64>, C)>,
{
    let n = mt.allowed_jobs.len();
    let r_cnt = mt.resources.len();
    let card = CardSpec::new(mt.min_card, mt.max_card, n);
    let work_deadline = crate::work::current().saturating_add(limits.work_cap);

    let mut cur_keys: Vec<(Vec<u64>, usize)> = vec![(vec![0u64; r_cnt], 0usize)];
    let mut all_layers: Vec<Vec<Vec<GenEntry<C>>>> = Vec::with_capacity(n + 1);
    all_layers.push(vec![vec![GenEntry {
        cost: zero,
        prev_state: 0,
        prev_rank: 0,
        took: false,
    }]]);

    for item in 0..n {
        let mut next_map: BTreeMap<(Vec<u64>, usize), Vec<GenEntry<C>>> = BTreeMap::new();
        let prev_entries = &all_layers[item];
        for (st_idx, key) in cur_keys.iter().enumerate() {
            let entries = &prev_entries[st_idx];
            crate::work::add(entries.len().max(1) as u64);
            if crate::work::current() >= work_deadline {
                return None;
            }
            let skip_slot = next_map.entry(key.clone()).or_default();
            for (rank, e) in entries.iter().enumerate() {
                insert_gen_topk(
                    skip_slot,
                    GenEntry {
                        cost: e.cost,
                        prev_state: st_idx,
                        prev_rank: rank,
                        took: false,
                    },
                    k,
                );
            }
            if next_map.len() > limits.max_states {
                return None;
            }
            if let Some(nc) = card.next_bucket(key.1) {
                for (rank, e) in entries.iter().enumerate() {
                    if let Some((nl, ncost)) = step_cost(&key.0, item, e.cost) {
                        let slot = next_map.entry((nl, nc)).or_default();
                        insert_gen_topk(
                            slot,
                            GenEntry {
                                cost: ncost,
                                prev_state: st_idx,
                                prev_rank: rank,
                                took: true,
                            },
                            k,
                        );
                        if next_map.len() > limits.max_states {
                            return None;
                        }
                    }
                }
            }
        }
        let mut next_keys = Vec::with_capacity(next_map.len());
        let mut next_entries = Vec::with_capacity(next_map.len());
        for (key, entries) in next_map {
            next_keys.push(key);
            next_entries.push(entries);
        }
        cur_keys = next_keys;
        all_layers.push(next_entries);
    }

    let mut term_best: Vec<(C, usize, usize)> = Vec::new();
    for (st_idx, key) in cur_keys.iter().enumerate() {
        if !card.is_terminal(key.1) {
            continue;
        }
        for (rank, e) in all_layers[n][st_idx].iter().enumerate() {
            term_best.push((e.cost, st_idx, rank));
        }
    }
    term_best.sort_by_key(|&(c, st, r)| (c, st, r));
    term_best.truncate(k);
    Some(
        term_best
            .into_iter()
            .map(|(_, st, r)| trace_gen_pattern(&all_layers, n, st, r))
            .collect(),
    )
}

/// General multi-resource capped-load exact DP pricing oracle (`R >= 1` resources).
///
/// Fails closed returning `None` if state or work limits are exceeded or arithmetic overflows.
#[must_use]
pub fn price_general_capped_dp(
    mt: &MachineType,
    pi: &[Rat128],
    top_k: usize,
    limits: PricingLimits,
) -> Option<PricingOutcome> {
    let k = top_k.clamp(1, MAX_TOP_K);
    let subsets = if let Some(scaled) = ScaledPrices::try_build(mt, pi) {
        run_general_dp_core(mt, k, limits, 0i128, |loads, item, cur_cost| {
            let (nl, ov) = step_gen_res_i128(mt, &scaled.res_pen, loads, item)?;
            Some((nl, cur_cost + scaled.item_rc[item] + ov))
        })?
    } else {
        let mut item_rc = Vec::with_capacity(mt.allowed_jobs.len());
        for aj in &mt.allowed_jobs {
            item_rc.push(aj.direct_cost.checked_sub(*pi.get(aj.job_idx)?)?);
        }
        run_general_dp_core(mt, k, limits, Rat128::ZERO, |loads, item, cur_cost| {
            let (nl, ov) = step_gen_res_rat(mt, loads, item)?;
            let next_c = cur_cost.checked_add(item_rc[item])?.checked_add(ov)?;
            Some((nl, next_c))
        })?
    };
    finalize_patterns(mt, pi, subsets, k, false)
}

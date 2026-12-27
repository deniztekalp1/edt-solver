//! Constructive packing, bounded iterative DFS repair, bipartite physical-bin matching,
//! and direct physical-bin placement fallback for the pre-LP packing incumbent heuristic.

use crate::budget::Budget;
use crate::search::packing_heur::{PackingConfig, PackingModel, canonical_f64_bits};
use std::collections::BTreeSet;

pub(super) struct Pack {
    pub(super) load: f64,
    pub(super) items: Vec<usize>,
}

struct DfsFrame {
    cands: Vec<usize>,
    next_cand: usize,
    placed: Option<(usize, f64)>,
}

struct MatchingWork {
    match_bin: Vec<Option<usize>>,
    match_pack: Vec<Option<usize>>,
    visited_bin: Vec<usize>,
    prev_pack_for_bin: Vec<usize>,
    queue: Vec<usize>,
    stamp: usize,
}

#[inline]
fn neumaier_sum(vals: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for v in vals {
        let t = sum + v;
        if sum.abs() >= v.abs() {
            comp += (sum - t) + v;
        } else {
            comp += (v - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

pub(super) fn anonymous_bfd(model: &PackingModel, budget: Budget) -> Option<Vec<Pack>> {
    let mut order: Vec<usize> = (0..model.num_items).collect();
    order.sort_by(|&a, &b| {
        model.item_weight[b]
            .total_cmp(&model.item_weight[a])
            .then_with(|| a.cmp(&b))
    });
    crate::work::add(order.len() as u64);

    let cap = model.capacity;
    let cap_ulp = (f64::from_bits(cap.to_bits().saturating_add(1)) - cap).max(0.0);
    let mut packs: Vec<Pack> = Vec::new();
    let mut by_load: BTreeSet<(u64, usize)> = BTreeSet::new();

    for (step, &item) in order.iter().enumerate() {
        crate::work::add(8);
        if step.is_multiple_of(64) && budget.is_time_exceeded() {
            return None;
        }
        let w = model.item_weight[item];
        let upper = ((cap - w).max(0.0) + cap_ulp).min(cap);
        let upper_bits = canonical_f64_bits(upper);

        let mut best_load_bits: Option<u64> = None;
        for &(load_bits, _) in by_load.range(..=(upper_bits, usize::MAX)).rev() {
            crate::work::add(1);
            if f64::from_bits(load_bits) + w <= cap {
                best_load_bits = Some(load_bits);
                break;
            }
        }

        if let Some(target_bits) = best_load_bits
            && let Some(&(old_bits, pack_idx)) = by_load
                .range((target_bits, 0)..=(target_bits, usize::MAX))
                .next()
        {
            by_load.remove(&(old_bits, pack_idx));
            packs[pack_idx].load += w;
            packs[pack_idx].items.push(item);
            by_load.insert((canonical_f64_bits(packs[pack_idx].load), pack_idx));
        } else {
            let pack_idx = packs.len();
            packs.push(Pack {
                load: w,
                items: vec![item],
            });
            by_load.insert((canonical_f64_bits(w), pack_idx));
        }
    }
    Some(packs)
}

fn build_dfs_candidates(
    bin_loads: &[f64],
    item_weight: f64,
    capacity: f64,
    scratch: &mut Vec<(u64, usize)>,
) -> Vec<usize> {
    scratch.clear();
    for (b, &load) in bin_loads.iter().enumerate() {
        if load + item_weight <= capacity {
            scratch.push((canonical_f64_bits(load), b));
        }
    }
    scratch.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    scratch.dedup_by_key(|entry| entry.0);
    scratch.iter().map(|&(_, b)| b).collect()
}

fn dfs_repack_into_k_minus_1(
    model: &PackingModel,
    sub_items: &[usize],
    target_bins: usize,
    visits: &mut usize,
    budget: Budget,
    cfg: PackingConfig,
) -> Option<Vec<Pack>> {
    if sub_items.is_empty() || target_bins == 0 {
        return None;
    }
    let mut bin_loads = vec![0.0_f64; target_bins];
    let mut bin_items: Vec<Vec<usize>> = vec![Vec::new(); target_bins];
    let mut cand_scratch: Vec<(u64, usize)> = Vec::with_capacity(target_bins);

    let root_cands = build_dfs_candidates(
        &bin_loads,
        model.item_weight[sub_items[0]],
        model.capacity,
        &mut cand_scratch,
    );
    let mut stack = Vec::with_capacity(sub_items.len());
    stack.push(DfsFrame {
        cands: root_cands,
        next_cand: 0,
        placed: None,
    });

    while !stack.is_empty() {
        let depth = stack.len() - 1;
        let top = &mut stack[depth];
        if let Some((prev_b, prev_load)) = top.placed.take() {
            bin_loads[prev_b] = prev_load;
            bin_items[prev_b].pop();
        }
        if top.next_cand >= top.cands.len() {
            stack.pop();
            continue;
        }
        *visits += 1;
        crate::work::add(1);
        if *visits > cfg.max_dfs_visits || budget.is_time_exceeded() {
            return None;
        }

        let b = top.cands[top.next_cand];
        top.next_cand += 1;
        let item = sub_items[depth];
        let prev_load = bin_loads[b];
        bin_loads[b] = prev_load + model.item_weight[item];
        bin_items[b].push(item);
        top.placed = Some((b, prev_load));

        if depth + 1 == sub_items.len() {
            let repacked = bin_loads
                .into_iter()
                .zip(bin_items)
                .filter(|(_, items)| !items.is_empty())
                .map(|(load, items)| Pack { load, items })
                .collect();
            return Some(repacked);
        }

        let next_w = model.item_weight[sub_items[depth + 1]];
        crate::work::add(target_bins as u64);
        let next_cands =
            build_dfs_candidates(&bin_loads, next_w, model.capacity, &mut cand_scratch);
        stack.push(DfsFrame {
            cands: next_cands,
            next_cand: 0,
            placed: None,
        });
    }
    None
}

pub(super) fn repair_lightest_k(
    model: &PackingModel,
    greedy_packs: &[Pack],
    budget: Budget,
    cfg: PackingConfig,
) -> Option<Vec<Pack>> {
    if greedy_packs.len() <= 1 || cfg.max_repack_k < 2 || cfg.max_dfs_visits == 0 {
        return None;
    }
    let total_w = neumaier_sum(model.item_weight.iter().copied());
    if total_w > ((greedy_packs.len() - 1) as f64) * model.capacity {
        return None;
    }
    if model.item_weight.iter().all(|&w| w > 0.5 * model.capacity) {
        return None;
    }

    let mut order: Vec<usize> = (0..greedy_packs.len()).collect();
    order.sort_by(|&a, &b| {
        greedy_packs[a]
            .load
            .total_cmp(&greedy_packs[b].load)
            .then_with(|| greedy_packs[a].items.cmp(&greedy_packs[b].items))
            .then_with(|| a.cmp(&b))
    });

    let mut visits = 0usize;
    let max_k = cfg.max_repack_k.min(greedy_packs.len());
    for k in 2..=max_k {
        if visits >= cfg.max_dfs_visits || budget.is_time_exceeded() {
            break;
        }
        let mut sub_items = Vec::new();
        for &p in &order[..k] {
            sub_items.extend_from_slice(&greedy_packs[p].items);
        }
        if sub_items.len() > cfg.max_dfs_depth {
            continue;
        }
        let sub_sum = neumaier_sum(sub_items.iter().map(|&i| model.item_weight[i]));
        if sub_sum > ((k - 1) as f64) * model.capacity {
            continue;
        }
        sub_items.sort_by(|&a, &b| {
            model.item_weight[b]
                .total_cmp(&model.item_weight[a])
                .then_with(|| a.cmp(&b))
        });

        if let Some(repacked) =
            dfs_repack_into_k_minus_1(model, &sub_items, k - 1, &mut visits, budget, cfg)
        {
            let mut improved = Vec::with_capacity(greedy_packs.len() - k + repacked.len());
            for &p in &order[k..] {
                improved.push(Pack {
                    load: greedy_packs[p].load,
                    items: greedy_packs[p].items.clone(),
                });
            }
            improved.extend(repacked);
            return Some(improved);
        }
    }
    None
}

fn intersect_pack_domain(
    model: &PackingModel,
    items: &[usize],
    edge_scans: &mut usize,
    budget: Budget,
    cfg: PackingConfig,
) -> Option<Vec<usize>> {
    let first_pos = items
        .iter()
        .enumerate()
        .min_by_key(|&(pos, &item)| (model.eligible_bins[item].len(), pos))
        .map(|(pos, _)| pos)?;
    let seed_edges = &model.eligible_bins[items[first_pos]];
    *edge_scans = edge_scans.saturating_add(seed_edges.len());
    crate::work::add(seed_edges.len() as u64);
    if *edge_scans > cfg.max_matching_edge_scans || budget.is_time_exceeded() {
        return None;
    }
    let mut domain: Vec<usize> = seed_edges.iter().map(|&(b, _)| b).collect();
    let mut next_domain = Vec::with_capacity(domain.len());

    for (pos, &item) in items.iter().enumerate() {
        if pos == first_pos {
            continue;
        }
        let other = &model.eligible_bins[item];
        next_domain.clear();
        let (mut i, mut j) = (0usize, 0usize);
        while i < domain.len() && j < other.len() {
            *edge_scans = edge_scans.saturating_add(1);
            crate::work::add(1);
            if *edge_scans > cfg.max_matching_edge_scans
                || ((*edge_scans).is_multiple_of(256) && budget.is_time_exceeded())
            {
                return None;
            }
            let a = domain[i];
            let b = other[j].0;
            match a.cmp(&b) {
                std::cmp::Ordering::Equal => {
                    next_domain.push(a);
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
            }
        }
        if next_domain.is_empty() {
            return None;
        }
        std::mem::swap(&mut domain, &mut next_domain);
    }
    Some(domain)
}

fn bfs_augment(
    start_pack: usize,
    domains: &[Vec<usize>],
    work: &mut MatchingWork,
    edge_scans: &mut usize,
    budget: Budget,
    cfg: PackingConfig,
) -> bool {
    work.stamp += 1;
    let stamp = work.stamp;
    work.queue.clear();
    work.queue.push(start_pack);
    let mut head = 0usize;
    let mut free_bin: Option<usize> = None;

    while head < work.queue.len() && free_bin.is_none() {
        let p = work.queue[head];
        head += 1;
        for &b in &domains[p] {
            *edge_scans = edge_scans.saturating_add(1);
            crate::work::add(1);
            if *edge_scans > cfg.max_matching_edge_scans
                || ((*edge_scans).is_multiple_of(256) && budget.is_time_exceeded())
            {
                return false;
            }
            if work.visited_bin[b] == stamp {
                continue;
            }
            work.visited_bin[b] = stamp;
            work.prev_pack_for_bin[b] = p;
            match work.match_bin[b] {
                None => {
                    free_bin = Some(b);
                    break;
                }
                Some(next_p) => work.queue.push(next_p),
            }
        }
    }

    let Some(mut cur_b) = free_bin else {
        return false;
    };
    loop {
        let p = work.prev_pack_for_bin[cur_b];
        let old_b = work.match_pack[p];
        work.match_bin[cur_b] = Some(p);
        work.match_pack[p] = Some(cur_b);
        if let Some(prev_b) = old_b {
            cur_b = prev_b;
        } else {
            break;
        }
    }
    true
}

pub(super) fn match_packs_to_bins(
    model: &PackingModel,
    packs: &[Pack],
    edge_scans: &mut usize,
    budget: Budget,
    cfg: PackingConfig,
) -> Option<Vec<usize>> {
    if packs.len() > model.num_bins {
        return None;
    }
    let mut domains = Vec::with_capacity(packs.len());
    for pack in packs {
        domains.push(intersect_pack_domain(
            model,
            &pack.items,
            edge_scans,
            budget,
            cfg,
        )?);
    }

    let mut pack_order: Vec<usize> = (0..packs.len()).collect();
    pack_order.sort_by(|&a, &b| {
        domains[a]
            .len()
            .cmp(&domains[b].len())
            .then_with(|| a.cmp(&b))
    });

    let mut work = MatchingWork {
        match_bin: vec![None; model.num_bins],
        match_pack: vec![None; packs.len()],
        visited_bin: vec![0usize; model.num_bins],
        prev_pack_for_bin: vec![0usize; model.num_bins],
        queue: Vec::with_capacity(packs.len()),
        stamp: 0,
    };

    for &p in &pack_order {
        if !bfs_augment(p, &domains, &mut work, edge_scans, budget, cfg) {
            return None;
        }
    }

    let mut item_bin = vec![0usize; model.num_items];
    for (p, pack) in packs.iter().enumerate() {
        let b = work.match_pack[p]?;
        for &item in &pack.items {
            item_bin[item] = b;
        }
    }
    Some(item_bin)
}

pub(super) fn direct_physical_placement(
    model: &PackingModel,
    budget: Budget,
) -> Option<Vec<usize>> {
    let mut order: Vec<usize> = (0..model.num_items).collect();
    order.sort_by(|&a, &b| {
        model.eligible_bins[a]
            .len()
            .cmp(&model.eligible_bins[b].len())
            .then_with(|| model.item_weight[b].total_cmp(&model.item_weight[a]))
            .then_with(|| a.cmp(&b))
    });
    crate::work::add(order.len() as u64);

    let mut bin_load = vec![0.0_f64; model.num_bins];
    let mut item_bin = vec![0usize; model.num_items];

    for (step, &item) in order.iter().enumerate() {
        if step.is_multiple_of(32) && budget.is_time_exceeded() {
            return None;
        }
        let w = model.item_weight[item];
        let mut best: Option<(usize, f64)> = None;
        for (scan_idx, &(b, _)) in model.eligible_bins[item].iter().enumerate() {
            crate::work::add(1);
            if scan_idx & 255 == 255 && budget.is_time_exceeded() {
                return None;
            }
            let load = bin_load[b];
            if load + w <= model.capacity && best.is_none_or(|(_, best_load)| load > best_load) {
                best = Some((b, load));
            }
        }
        let (chosen_bin, _) = best?;
        bin_load[chosen_bin] += w;
        item_bin[item] = chosen_bin;
    }
    Some(item_bin)
}

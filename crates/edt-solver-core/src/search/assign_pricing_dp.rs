use crate::reformulate::rational::{Rat128, lcm_u128};
use crate::search::assign_pricing_detect::{MachineType, ResourceKind};
use std::collections::BTreeMap;

const INF_I128: i128 = i128::MAX / 4;
const MAX_FAST_CAP: u64 = 50_000;
const MAX_TOP_K: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PricedPattern {
    pub jobs: Vec<usize>,
    pub exact_cost: Rat128,
    pub reduced_cost: Rat128,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PricingOutcome {
    pub best_reduced_cost: Rat128,
    pub patterns: Vec<PricedPattern>,
    pub used_fast_path: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PricingLimits {
    pub max_states: usize,
    pub work_cap: u64,
}

impl Default for PricingLimits {
    fn default() -> Self {
        Self {
            max_states: 250_000,
            work_cap: 20_000_000,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResidualEnumResult {
    Complete(Vec<PricedPattern>),
    Incomplete(Vec<PricedPattern>),
}

impl ResidualEnumResult {
    #[must_use]
    pub fn into_patterns(self) -> Vec<PricedPattern> {
        match self {
            Self::Complete(v) | Self::Incomplete(v) => v,
        }
    }

    #[must_use]
    pub const fn is_complete(&self) -> bool {
        matches!(self, Self::Complete(_))
    }
}

#[derive(Debug, Clone, Copy)]
struct CardSpec {
    min_req: usize,
    max_allowed: usize,
    cap_at_min: bool,
    num_buckets: usize,
}

impl CardSpec {
    fn new(min_req: usize, max_allowed: usize, n_items: usize) -> Self {
        let cap_at_min = max_allowed >= n_items;
        Self {
            min_req,
            max_allowed,
            cap_at_min,
            num_buckets: if cap_at_min { min_req } else { max_allowed } + 1,
        }
    }

    #[inline]
    fn next_bucket(self, c: usize) -> Option<usize> {
        if self.cap_at_min {
            Some((c + 1).min(self.min_req))
        } else {
            (c < self.max_allowed).then_some(c + 1)
        }
    }

    #[inline]
    const fn is_terminal(self, c: usize) -> bool {
        if self.cap_at_min {
            c == self.min_req
        } else {
            c >= self.min_req && c <= self.max_allowed
        }
    }
}

struct ScaledPrices {
    common_den: i128,
    item_rc: Vec<i128>,
    res_pen: Vec<i128>,
}

impl ScaledPrices {
    fn try_build(mt: &MachineType, pi: &[Rat128]) -> Option<Self> {
        let mut lcm_den = 1u128;
        let rc_rats: Vec<Rat128> = mt
            .allowed_jobs
            .iter()
            .map(|aj| {
                let d = aj.direct_cost.checked_sub(*pi.get(aj.job_idx)?)?;
                lcm_den = lcm_u128(lcm_den, u128::try_from(d.den()).ok()?)?;
                Some(d)
            })
            .collect::<Option<_>>()?;
        for res in mt
            .resources
            .iter()
            .filter(|r| r.kind == ResourceKind::Overflow && !r.scaled_penalty.is_zero())
        {
            lcm_den = lcm_u128(lcm_den, u128::try_from(res.scaled_penalty.den()).ok()?)?;
        }
        let common_den = i128::try_from(lcm_den).ok()?;
        let den_rat = Rat128::from_i128(common_den);
        let mut max_abs = 0u128;
        let item_rc: Vec<i128> = rc_rats
            .into_iter()
            .map(|d| {
                let s = d.checked_mul(den_rat)?;
                max_abs = max_abs.checked_add(s.num().unsigned_abs())?;
                (s.den() == 1).then_some(s.num())
            })
            .collect::<Option<_>>()?;
        let res_pen: Vec<i128> = mt
            .resources
            .iter()
            .map(|res| {
                let p_i = if res.kind == ResourceKind::Overflow {
                    let s = res.scaled_penalty.checked_mul(den_rat)?;
                    (s.den() == 1 && s.num() >= 0).then_some(s.num())?
                } else {
                    0
                };
                let sum_w = res
                    .weights
                    .iter()
                    .try_fold(u128::from(res.cap), |acc, &w| {
                        acc.checked_add(u128::from(w))
                    })?;
                max_abs = max_abs.checked_add(p_i.unsigned_abs().checked_mul(sum_w)?)?;
                Some(p_i)
            })
            .collect::<Option<_>>()?;
        (max_abs <= (INF_I128 as u128) / 4).then_some(Self {
            common_den,
            item_rc,
            res_pen,
        })
    }
}

/// Evaluates an exact [`PricedPattern`] in `Rat128` for a sorted slice of local job indices.
#[must_use]
pub fn eval_pattern_exact(
    mt: &MachineType,
    pi: &[Rat128],
    local_indices: &[usize],
) -> Option<PricedPattern> {
    (mt.min_card..=mt.max_card)
        .contains(&local_indices.len())
        .then_some(())?;
    let (mut exact_cost, mut dual_sum, mut jobs) = (
        Rat128::ZERO,
        Rat128::ZERO,
        Vec::with_capacity(local_indices.len()),
    );
    for &pos in local_indices {
        let aj = mt.allowed_jobs.get(pos)?;
        exact_cost = exact_cost.checked_add(aj.direct_cost)?;
        dual_sum = dual_sum.checked_add(*pi.get(aj.job_idx)?)?;
        jobs.push(aj.job_idx);
    }
    for res in &mt.resources {
        let load = local_indices.iter().try_fold(0u128, |acc, &pos| {
            acc.checked_add(u128::from(*res.weights.get(pos)?))
        })?;
        let cap = u128::from(res.cap);
        if load > cap {
            (res.kind != ResourceKind::Hard).then_some(())?;
            let ov = Rat128::from_i128(i128::try_from(load - cap).ok()?);
            exact_cost = exact_cost.checked_add(res.scaled_penalty.checked_mul(ov)?)?;
        }
    }
    Some(PricedPattern {
        jobs,
        exact_cost,
        reduced_cost: exact_cost.checked_sub(dual_sum)?,
    })
}

fn sort_patterns(out: &mut [PricedPattern]) {
    out.sort_by(|a, b| {
        a.reduced_cost
            .cmp(&b.reduced_cost)
            .then_with(|| a.jobs.cmp(&b.jobs))
    });
}

struct FastCollapseSpec {
    rem_res: Option<usize>,
    cap: usize,
    use_collapse: bool,
    min_req: usize,
    item_costs: Vec<i128>,
    const_offset: i128,
    rem_pen: i128,
    rem_hard: bool,
}

#[derive(Clone, Copy)]
enum LoadStep {
    Feasible(usize, i128),
    HardCapExceeded,
    Overflow,
}

impl FastCollapseSpec {
    fn try_build(mt: &MachineType, scaled: &ScaledPrices) -> Option<Self> {
        let n = mt.allowed_jobs.len();
        let (mut collapsed, mut remaining) = (Vec::new(), Vec::new());
        for (r_idx, res) in mt.resources.iter().enumerate() {
            let can_collapse = res.kind == ResourceKind::Overflow
                && (res.scaled_penalty.is_zero() || n < 2 || {
                    let (m1, m2) = res.weights.iter().fold((u64::MAX, u64::MAX), |(a, b), &w| {
                        if w < a { (w, a) } else { (a, b.min(w)) }
                    });
                    u128::from(m1) + u128::from(m2) >= u128::from(res.cap)
                });
            if can_collapse {
                collapsed.push(r_idx);
            } else {
                remaining.push(r_idx);
            }
        }
        (remaining.len() <= 1).then_some(())?;
        let rem_res = remaining.first().copied();
        let cap = match rem_res {
            None => 0usize,
            Some(r) if mt.resources[r].cap <= MAX_FAST_CAP => mt.resources[r].cap as usize,
            Some(_) => return None,
        };
        let use_collapse = !collapsed.is_empty();
        let mut item_costs = scaled.item_rc.clone();
        let mut const_offset = 0i128;
        for &r in &collapsed {
            let p = scaled.res_pen[r];
            const_offset -= p * i128::from(mt.resources[r].cap);
            for (cost, &w) in item_costs.iter_mut().zip(&mt.resources[r].weights) {
                *cost += p * i128::from(w);
            }
        }
        let (rem_pen, rem_hard) = rem_res.map_or((0i128, false), |r| {
            (
                scaled.res_pen[r],
                mt.resources[r].kind == ResourceKind::Hard,
            )
        });
        Some(Self {
            rem_res,
            cap,
            use_collapse,
            min_req: if use_collapse {
                mt.min_card.max(2)
            } else {
                mt.min_card
            },
            item_costs,
            const_offset,
            rem_pen,
            rem_hard,
        })
    }

    #[inline]
    fn step_load(&self, mt: &MachineType, load: usize, item: usize) -> LoadStep {
        let Some(r) = self.rem_res else {
            return LoadStep::Feasible(0, 0);
        };
        let sum = u128::from(load as u64) + u128::from(mt.resources[r].weights[item]);
        let cap = u128::from(self.cap as u64);
        if self.rem_hard && sum > cap {
            LoadStep::HardCapExceeded
        } else if sum <= cap {
            LoadStep::Feasible(sum as usize, 0)
        } else {
            match i128::try_from(sum - cap)
                .ok()
                .and_then(|o| o.checked_mul(self.rem_pen))
            {
                Some(ov) => LoadStep::Feasible(self.cap, ov),
                None => LoadStep::Overflow,
            }
        }
    }
}

#[derive(Clone, Copy)]
struct FastEntry {
    cost: i128,
    prev_state: u32,
    prev_rank: u8,
    took: bool,
}

impl FastEntry {
    const EMPTY: Self = Self {
        cost: INF_I128,
        prev_state: 0,
        prev_rank: 0,
        took: false,
    };
    #[inline]
    const fn new(cost: i128, prev_state: usize, prev_rank: usize, took: bool) -> Self {
        Self {
            cost,
            prev_state: prev_state as u32,
            prev_rank: prev_rank as u8,
            took,
        }
    }
}

#[inline]
fn insert_fast_topk(slots: &mut [FastEntry], cand: FastEntry) {
    let k = slots.len();
    if cand.cost < slots[k - 1].cost {
        let mut pos = k - 1;
        while pos > 0 && cand.cost < slots[pos - 1].cost {
            slots[pos] = slots[pos - 1];
            pos -= 1;
        }
        slots[pos] = cand;
    }
}

fn traceback_topk<C: Ord>(
    n: usize,
    k: usize,
    mut term_best: Vec<(C, usize, usize)>,
    step_back: impl Fn(usize, usize, usize) -> (bool, usize, usize),
) -> Vec<Vec<usize>> {
    term_best.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    term_best.truncate(k);
    term_best
        .into_iter()
        .map(|(_, mut st, mut rank)| {
            let mut items = Vec::new();
            for item in (0..n).rev() {
                let (took, ps, pr) = step_back(item, st, rank);
                if took {
                    items.push(item);
                }
                (st, rank) = (ps, pr);
            }
            items.reverse();
            items
        })
        .collect()
}

fn finalize_patterns(
    mt: &MachineType,
    pi: &[Rat128],
    subsets: Vec<Vec<usize>>,
    top_k: usize,
    used_fast_path: bool,
) -> Option<PricingOutcome> {
    let mut patterns = subsets
        .into_iter()
        .map(|sub| eval_pattern_exact(mt, pi, &sub))
        .collect::<Option<Vec<_>>>()?;
    sort_patterns(&mut patterns);
    patterns.dedup_by(|a, b| a.jobs == b.jobs);
    patterns.truncate(top_k);
    let best_reduced_cost = patterns.first()?.reduced_cost;
    Some(PricingOutcome {
        best_reduced_cost,
        patterns,
        used_fast_path,
    })
}

fn run_fast_1d_dp(
    mt: &MachineType,
    spec: &FastCollapseSpec,
    card: CardSpec,
    k: usize,
    limits: PricingLimits,
) -> Option<Vec<Vec<usize>>> {
    let (n, stride) = (mt.allowed_jobs.len(), card.num_buckets);
    let num_states = (spec.cap + 1).checked_mul(stride)?;
    let layer_len = num_states.checked_mul(k)?;
    (num_states <= limits.max_states
        && (n + 1).checked_mul(layer_len)? <= limits.max_states.saturating_mul(8))
    .then_some(())?;
    let work_deadline = crate::work::current().saturating_add(limits.work_cap);
    let mut layers = vec![vec![FastEntry::EMPTY; layer_len]; n + 1];
    layers[0][0].cost = 0;
    for item in 0..n {
        crate::work::add((num_states * k) as u64);
        (crate::work::current() < work_deadline).then_some(())?;
        let (left, right) = layers.split_at_mut(item + 1);
        let (prev, next, d) = (&left[item], &mut right[0], spec.item_costs[item]);
        for load in 0..=spec.cap {
            let take_step = match spec.step_load(mt, load, item) {
                LoadStep::Feasible(nl, ov) => Some((nl, ov)),
                LoadStep::HardCapExceeded => None,
                LoadStep::Overflow => return None,
            };
            for c in 0..stride {
                let (st, base) = (load * stride + c, (load * stride + c) * k);
                if prev[base].cost >= INF_I128 {
                    continue;
                }
                let next_c =
                    take_step.and_then(|(nl, ov)| card.next_bucket(c).map(|nc| (nl, nc, ov)));
                for (r, &e) in prev[base..base + k].iter().enumerate() {
                    if e.cost >= INF_I128 {
                        break;
                    }
                    insert_fast_topk(
                        &mut next[base..base + k],
                        FastEntry::new(e.cost, st, r, false),
                    );
                    if let Some((nload, nc, ov_cost)) = next_c {
                        let dst = (nload * stride + nc) * k;
                        let cost = e.cost.checked_add(d)?.checked_add(ov_cost)?;
                        insert_fast_topk(
                            &mut next[dst..dst + k],
                            FastEntry::new(cost, st, r, true),
                        );
                    }
                }
            }
        }
    }
    let last = &layers[n];
    let mut term_best = Vec::new();
    for load in 0..=spec.cap {
        for c in (0..stride).filter(|&c| card.is_terminal(c)) {
            let st = load * stride + c;
            for (r, e) in last[st * k..(st + 1) * k].iter().enumerate() {
                if e.cost >= INF_I128 {
                    break;
                }
                term_best.push((e.cost + spec.const_offset, st, r));
            }
        }
    }
    Some(traceback_topk(n, k, term_best, |item, st, rank| {
        let e = layers[item + 1][st * k + rank];
        (e.took, e.prev_state as usize, e.prev_rank as usize)
    }))
}

fn small_collapse_subsets(mt: &MachineType, pi: &[Rat128]) -> Vec<(Rat128, Vec<usize>)> {
    let mut out = Vec::new();
    if mt.min_card == 0
        && let Some(p) = eval_pattern_exact(mt, pi, &[])
    {
        out.push((p.reduced_cost, Vec::new()));
    }
    if mt.min_card <= 1 && mt.max_card >= 1 {
        for pos in 0..mt.allowed_jobs.len() {
            if let Some(p) = eval_pattern_exact(mt, pi, &[pos]) {
                out.push((p.reduced_cost, vec![pos]));
            }
        }
    }
    out
}

/// Fast pricing path using flat 1D DP and automatic saturated-resource collapse.
#[must_use]
pub fn price_fast_path(
    mt: &MachineType,
    pi: &[Rat128],
    top_k: usize,
    limits: PricingLimits,
) -> Option<PricingOutcome> {
    let k = top_k.clamp(1, MAX_TOP_K);
    let n = mt.allowed_jobs.len();
    let scaled = ScaledPrices::try_build(mt, pi)?;
    let spec = FastCollapseSpec::try_build(mt, &scaled)?;
    let mut subsets = Vec::new();
    if spec.use_collapse {
        let mut small = small_collapse_subsets(mt, pi);
        small.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        subsets.extend(small.into_iter().take(k).map(|(_, s)| s));
    }
    if spec.min_req <= mt.max_card && spec.min_req <= n {
        let card = CardSpec::new(spec.min_req, mt.max_card, n);
        subsets.extend(run_fast_1d_dp(mt, &spec, card, k, limits)?);
    }
    finalize_patterns(mt, pi, subsets, k, true)
}

#[derive(Clone, Copy)]
struct GenEntry<C> {
    cost: C,
    prev_state: usize,
    prev_rank: usize,
    took: bool,
}

fn insert_gen_topk<C: Ord + Copy>(list: &mut Vec<GenEntry<C>>, cand: GenEntry<C>, k: usize) {
    if list.len() < k || cand.cost < list[k - 1].cost {
        let pos = list.partition_point(|e| e.cost <= cand.cost);
        if pos < k {
            list.insert(pos, cand);
            list.truncate(k);
        }
    }
}

fn step_multi_res<C: Copy>(
    mt: &MachineType,
    loads: &[u64],
    item: usize,
    zero: C,
    mut add_ov: impl FnMut(C, usize, i128) -> Option<C>,
) -> Option<(Vec<u64>, C)> {
    let (mut next, mut ov_cost) = (Vec::with_capacity(loads.len()), zero);
    for (r_idx, res) in mt.resources.iter().enumerate() {
        let (sum, cap) = (
            u128::from(loads[r_idx]) + u128::from(res.weights[item]),
            u128::from(res.cap),
        );
        if sum <= cap {
            next.push(sum as u64);
        } else if res.kind == ResourceKind::Hard {
            return None;
        } else {
            ov_cost = add_ov(ov_cost, r_idx, i128::try_from(sum - cap).ok()?)?;
            next.push(res.cap);
        }
    }
    Some((next, ov_cost))
}

fn step_multi_res_i128(
    mt: &MachineType,
    res_pen: &[i128],
    loads: &[u64],
    item: usize,
) -> Option<(Vec<u64>, i128)> {
    step_multi_res(mt, loads, item, 0i128, |acc, r, ov| {
        Some(acc + ov * res_pen[r])
    })
}

fn run_general_dp_core<C: Ord + Copy>(
    mt: &MachineType,
    k: usize,
    limits: PricingLimits,
    zero: C,
    step_cost: impl Fn(&[u64], usize, C) -> Option<(Vec<u64>, C)>,
) -> Option<Vec<Vec<usize>>> {
    let n = mt.allowed_jobs.len();
    let card = CardSpec::new(mt.min_card, mt.max_card, n);
    let work_deadline = crate::work::current().saturating_add(limits.work_cap);
    let mut cur_keys = vec![(vec![0u64; mt.resources.len()], 0usize)];
    let mut all_layers = vec![vec![vec![GenEntry {
        cost: zero,
        prev_state: 0,
        prev_rank: 0,
        took: false,
    }]]];

    for item in 0..n {
        let mut next_map: BTreeMap<(Vec<u64>, usize), Vec<GenEntry<C>>> = BTreeMap::new();
        for (st_idx, key) in cur_keys.iter().enumerate() {
            let entries = &all_layers[item][st_idx];
            crate::work::add(entries.len().max(1) as u64);
            (crate::work::current() < work_deadline).then_some(())?;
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
            (next_map.len() <= limits.max_states).then_some(())?;
            if let Some(nc) = card.next_bucket(key.1) {
                for (rank, e) in entries.iter().enumerate() {
                    if let Some((nl, ncost)) = step_cost(&key.0, item, e.cost) {
                        insert_gen_topk(
                            next_map.entry((nl, nc)).or_default(),
                            GenEntry {
                                cost: ncost,
                                prev_state: st_idx,
                                prev_rank: rank,
                                took: true,
                            },
                            k,
                        );
                        (next_map.len() <= limits.max_states).then_some(())?;
                    }
                }
            }
        }
        let (next_keys, next_entries): (Vec<_>, Vec<_>) = next_map.into_iter().unzip();
        cur_keys = next_keys;
        all_layers.push(next_entries);
    }

    let term_best: Vec<(C, usize, usize)> = cur_keys
        .iter()
        .enumerate()
        .filter(|(_, key)| card.is_terminal(key.1))
        .flat_map(|(st_idx, _)| {
            all_layers[n][st_idx]
                .iter()
                .enumerate()
                .map(move |(rank, e)| (e.cost, st_idx, rank))
        })
        .collect();
    Some(traceback_topk(n, k, term_best, |item, st, rank| {
        let e = all_layers[item + 1][st][rank];
        (e.took, e.prev_state, e.prev_rank)
    }))
}

/// General multi-resource capped-load exact DP pricing oracle (`R >= 1` resources).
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
            let (nl, ov) = step_multi_res_i128(mt, &scaled.res_pen, loads, item)?;
            Some((nl, cur_cost + scaled.item_rc[item] + ov))
        })?
    } else {
        let item_rc: Vec<Rat128> = mt
            .allowed_jobs
            .iter()
            .map(|aj| aj.direct_cost.checked_sub(*pi.get(aj.job_idx)?))
            .collect::<Option<_>>()?;
        run_general_dp_core(mt, k, limits, Rat128::ZERO, |loads, item, cur_cost| {
            let (nl, ov) = step_multi_res(mt, loads, item, Rat128::ZERO, |acc, r, ov_i| {
                acc.checked_add(
                    mt.resources[r]
                        .scaled_penalty
                        .checked_mul(Rat128::from_i128(ov_i))?,
                )
            })?;
            Some((nl, cur_cost.checked_add(item_rc[item])?.checked_add(ov)?))
        })?
    };
    finalize_patterns(mt, pi, subsets, k, false)
}

#[must_use]
pub fn price_machine_type(
    mt: &MachineType,
    pi: &[Rat128],
    top_k: usize,
    limits: PricingLimits,
) -> Option<PricingOutcome> {
    price_fast_path(mt, pi, top_k, limits)
        .or_else(|| price_general_capped_dp(mt, pi, top_k, limits))
}

fn compute_thresh_i128(thresh_rat: Rat128, common_den: i128) -> Option<i128> {
    let scaled = thresh_rat.checked_mul(Rat128::from_i128(common_den))?;
    let val = scaled.num() / scaled.den()
        - i128::from(scaled.num() < 0 && scaled.num() % scaled.den() != 0);
    (val < INF_I128 / 2 && val > -INF_I128 / 2).then_some(val)
}

struct EnumParams<'a> {
    mt: &'a MachineType,
    pi: &'a [Rat128],
    card: CardSpec,
    thresh_i: i128,
    thresh_rat: Rat128,
    max_patterns: usize,
    work_deadline: u64,
}

impl EnumParams<'_> {
    fn record_leaf(&self, cur: &[usize], out: &mut Vec<PricedPattern>) -> bool {
        let Some(pat) = eval_pattern_exact(self.mt, self.pi, cur) else {
            return false;
        };
        if pat.reduced_cost <= self.thresh_rat {
            if out.len() >= self.max_patterns {
                return false;
            }
            out.push(pat);
        }
        true
    }
}

fn finish_enum(complete: bool, mut out: Vec<PricedPattern>) -> ResidualEnumResult {
    sort_patterns(&mut out);
    if complete {
        ResidualEnumResult::Complete(out)
    } else {
        ResidualEnumResult::Incomplete(out)
    }
}

fn fast_enum_dfs(
    p: &EnumParams<'_>,
    spec: &FastCollapseSpec,
    suf: &[Vec<i128>],
    (item, load, c, acc): (usize, usize, usize, i128),
    cur: &mut Vec<usize>,
    out: &mut Vec<PricedPattern>,
) -> bool {
    let rem = suf[item][load * p.card.num_buckets + c];
    if rem >= INF_I128 || acc + rem > p.thresh_i {
        return true;
    }
    if crate::work::current() >= p.work_deadline {
        return false;
    }
    if item == p.mt.allowed_jobs.len() {
        return p.record_leaf(cur, out);
    }
    crate::work::add(1);
    if !fast_enum_dfs(p, spec, suf, (item + 1, load, c, acc), cur, out) {
        return false;
    }
    if let Some(nc) = p.card.next_bucket(c) {
        match spec.step_load(p.mt, load, item) {
            LoadStep::Overflow => return false,
            LoadStep::HardCapExceeded => {}
            LoadStep::Feasible(nl, ov) => {
                cur.push(item);
                let ok = fast_enum_dfs(
                    p,
                    spec,
                    suf,
                    (item + 1, nl, nc, acc + spec.item_costs[item] + ov),
                    cur,
                    out,
                );
                cur.pop();
                return ok;
            }
        }
    }
    true
}

fn try_enum_fast_path(
    mt: &MachineType,
    pi: &[Rat128],
    scaled: &ScaledPrices,
    thresh_rat: Rat128,
    max_patterns: usize,
    limits: PricingLimits,
) -> Option<ResidualEnumResult> {
    let (n, thresh_i, spec) = (
        mt.allowed_jobs.len(),
        compute_thresh_i128(thresh_rat, scaled.common_den)?,
        FastCollapseSpec::try_build(mt, scaled)?,
    );
    let mut out = Vec::new();
    if spec.use_collapse {
        for (rc, sub) in small_collapse_subsets(mt, pi) {
            if rc <= thresh_rat
                && let Some(pat) = eval_pattern_exact(mt, pi, &sub)
            {
                if out.len() >= max_patterns {
                    return Some(ResidualEnumResult::Incomplete(out));
                }
                out.push(pat);
            }
        }
    }
    if spec.min_req > mt.max_card || spec.min_req > n {
        return Some(finish_enum(true, out));
    }
    let card = CardSpec::new(spec.min_req, mt.max_card, n);
    let stride = card.num_buckets;
    let num_states = (spec.cap + 1).checked_mul(stride)?;
    (num_states <= limits.max_states
        && (n + 1).checked_mul(num_states)? <= limits.max_states.saturating_mul(4))
    .then_some(())?;
    let work_deadline = crate::work::current().saturating_add(limits.work_cap);
    let mut suf = vec![vec![INF_I128; num_states]; n + 1];
    for load in 0..=spec.cap {
        for c in (0..stride).filter(|&c| card.is_terminal(c)) {
            suf[n][load * stride + c] = spec.const_offset;
        }
    }
    for i in (0..n).rev() {
        crate::work::add(num_states as u64);
        if crate::work::current() >= work_deadline {
            return Some(ResidualEnumResult::Incomplete(out));
        }
        let (d, (left, right)) = (spec.item_costs[i], suf.split_at_mut(i + 1));
        let (cur_row, nxt_row) = (&mut left[i], &right[0]);
        for load in 0..=spec.cap {
            let step = match spec.step_load(mt, load, i) {
                LoadStep::Feasible(nl, ov) => Some((nl, ov)),
                LoadStep::HardCapExceeded => None,
                LoadStep::Overflow => return Some(ResidualEnumResult::Incomplete(out)),
            };
            for c in 0..stride {
                let mut best = nxt_row[load * stride + c];
                if let Some((nl, ov)) = step
                    && let Some(nc) = card.next_bucket(c)
                    && nxt_row[nl * stride + nc] < INF_I128
                {
                    best = best.min(d + ov + nxt_row[nl * stride + nc]);
                }
                cur_row[load * stride + c] = best;
            }
        }
    }
    let p = EnumParams {
        mt,
        pi,
        card,
        thresh_i,
        thresh_rat,
        max_patterns,
        work_deadline,
    };
    let ok = fast_enum_dfs(
        &p,
        &spec,
        &suf,
        (0, 0, 0, 0),
        &mut Vec::with_capacity(n),
        &mut out,
    );
    Some(finish_enum(ok, out))
}

type GenStateKey = (Vec<u64>, usize);

fn gen_enum_dfs(
    p: &EnumParams<'_>,
    scaled: &ScaledPrices,
    layers: &[BTreeMap<GenStateKey, i128>],
    (item, key, acc): (usize, &GenStateKey, i128),
    cur: &mut Vec<usize>,
    out: &mut Vec<PricedPattern>,
) -> bool {
    let Some(&rem) = layers[item].get(key) else {
        return true;
    };
    if rem >= INF_I128 || acc + rem > p.thresh_i {
        return true;
    }
    if crate::work::current() >= p.work_deadline {
        return false;
    }
    if item == p.mt.allowed_jobs.len() {
        return p.record_leaf(cur, out);
    }
    crate::work::add(1);
    if !gen_enum_dfs(p, scaled, layers, (item + 1, key, acc), cur, out) {
        return false;
    }
    if let Some(nc) = p.card.next_bucket(key.1)
        && let Some((nl, ov)) = step_multi_res_i128(p.mt, &scaled.res_pen, &key.0, item)
    {
        cur.push(item);
        let ok = gen_enum_dfs(
            p,
            scaled,
            layers,
            (item + 1, &(nl, nc), acc + scaled.item_rc[item] + ov),
            cur,
            out,
        );
        cur.pop();
        return ok;
    }
    true
}

fn enum_general_path(
    mt: &MachineType,
    pi: &[Rat128],
    scaled: &ScaledPrices,
    thresh_rat: Rat128,
    max_patterns: usize,
    limits: PricingLimits,
) -> ResidualEnumResult {
    let Some(thresh_i) = compute_thresh_i128(thresh_rat, scaled.common_den) else {
        return ResidualEnumResult::Incomplete(Vec::new());
    };
    let (n, card) = (
        mt.allowed_jobs.len(),
        CardSpec::new(mt.min_card, mt.max_card, mt.allowed_jobs.len()),
    );
    let work_deadline = crate::work::current().saturating_add(limits.work_cap);
    let init_key: GenStateKey = (vec![0u64; mt.resources.len()], 0);
    let mut layers = vec![BTreeMap::from([(init_key.clone(), INF_I128)])];
    for item in 0..n {
        let mut next = BTreeMap::new();
        for key in layers[item].keys() {
            crate::work::add(1);
            if crate::work::current() >= work_deadline {
                return ResidualEnumResult::Incomplete(Vec::new());
            }
            next.entry(key.clone()).or_insert(INF_I128);
            if let Some(nc) = card.next_bucket(key.1)
                && let Some((nl, _)) = step_multi_res_i128(mt, &scaled.res_pen, &key.0, item)
            {
                next.entry((nl, nc)).or_insert(INF_I128);
            }
            if next.len() > limits.max_states {
                return ResidualEnumResult::Incomplete(Vec::new());
            }
        }
        layers.push(next);
    }
    for (k, v) in &mut layers[n] {
        *v = if card.is_terminal(k.1) { 0 } else { INF_I128 };
    }
    for item in (0..n).rev() {
        let (left, right) = layers.split_at_mut(item + 1);
        let (cur_l, nxt_l) = (&mut left[item], &right[0]);
        for (key, val) in cur_l.iter_mut() {
            crate::work::add(1);
            if crate::work::current() >= work_deadline {
                return ResidualEnumResult::Incomplete(Vec::new());
            }
            let mut best = nxt_l.get(key).copied().unwrap_or(INF_I128);
            if let Some(nc) = card.next_bucket(key.1)
                && let Some((nl, ov)) = step_multi_res_i128(mt, &scaled.res_pen, &key.0, item)
                && let Some(&nv) = nxt_l.get(&(nl, nc))
                && nv < INF_I128
            {
                best = best.min(scaled.item_rc[item] + ov + nv);
            }
            *val = best;
        }
    }
    let p = EnumParams {
        mt,
        pi,
        card,
        thresh_i,
        thresh_rat,
        max_patterns,
        work_deadline,
    };
    let mut out = Vec::new();
    let ok = gen_enum_dfs(
        &p,
        scaled,
        &layers,
        (0, &init_key, 0),
        &mut Vec::with_capacity(n),
        &mut out,
    );
    finish_enum(ok, out)
}

/// Enumerates all feasible patterns `S` for `mt` satisfying `rc_t(S) - rc_star <= gap`.
#[must_use]
pub fn enumerate_residual_patterns(
    mt: &MachineType,
    pi: &[Rat128],
    rc_star: Rat128,
    gap: Rat128,
    max_patterns: usize,
    limits: PricingLimits,
) -> ResidualEnumResult {
    if gap.is_negative() {
        return ResidualEnumResult::Complete(Vec::new());
    }
    let (Some(thresh_rat), Some(scaled)) =
        (rc_star.checked_add(gap), ScaledPrices::try_build(mt, pi))
    else {
        return ResidualEnumResult::Incomplete(Vec::new());
    };
    try_enum_fast_path(mt, pi, &scaled, thresh_rat, max_patterns, limits)
        .unwrap_or_else(|| enum_general_path(mt, pi, &scaled, thresh_rat, max_patterns, limits))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::assign_pricing_detect::{AllowedJob, ScaledResource};

    fn sample_two_res_type(sat_first: bool) -> MachineType {
        MachineType {
            type_id: 0,
            multiplicity: 2,
            min_card: 1,
            max_card: 5,
            allowed_jobs: (0..5)
                .map(|j| AllowedJob {
                    job_idx: j,
                    direct_cost: Rat128::new((j as i128) + 1, 2).unwrap_or(Rat128::ZERO),
                })
                .collect(),
            resources: vec![
                ScaledResource {
                    kind: ResourceKind::Overflow,
                    cap: if sat_first { 6 } else { 12 },
                    scaled_penalty: Rat128::new(3, 2).unwrap_or(Rat128::ONE),
                    weights: vec![3, 4, 5, 3, 4],
                },
                ScaledResource {
                    kind: ResourceKind::Overflow,
                    cap: 9,
                    scaled_penalty: Rat128::ONE,
                    weights: vec![2, 5, 4, 6, 3],
                },
            ],
            physical_machines: Vec::new(),
        }
    }

    #[test]
    fn fast_general_and_residual_enum_agree_with_exhaustive() {
        let pi = vec![
            Rat128::new(5, 2).unwrap_or(Rat128::ZERO),
            Rat128::new(7, 2).unwrap_or(Rat128::ZERO),
            Rat128::new(-1, 2).unwrap_or(Rat128::ZERO),
            Rat128::from_i64(4),
            Rat128::new(3, 2).unwrap_or(Rat128::ZERO),
        ];
        for sat in [true, false] {
            let mt = sample_two_res_type(sat);
            let mut brute: Vec<PricedPattern> = (1usize..(1usize << 5))
                .filter_map(|mask| {
                    let sub: Vec<usize> = (0..5).filter(|&i| (mask & (1 << i)) != 0).collect();
                    eval_pattern_exact(&mt, &pi, &sub)
                })
                .collect();
            sort_patterns(&mut brute);
            let brute_rcs: Vec<Rat128> = brute.iter().take(3).map(|p| p.reduced_cost).collect();
            let general = price_general_capped_dp(&mt, &pi, 3, PricingLimits::default());
            assert!(general.is_some());
            if let Some(g) = general {
                assert_eq!(
                    g.patterns
                        .iter()
                        .map(|p| p.reduced_cost)
                        .collect::<Vec<_>>(),
                    brute_rcs
                );
            }
            let fast = price_fast_path(&mt, &pi, 3, PricingLimits::default());
            assert_eq!(fast.is_some(), sat);
            if let Some(f) = fast {
                assert_eq!(
                    f.patterns
                        .iter()
                        .map(|p| p.reduced_cost)
                        .collect::<Vec<_>>(),
                    brute_rcs
                );
            }
            let (gap, rc_star) = (Rat128::from_i64(4), brute[0].reduced_cost);
            let expected: Vec<PricedPattern> = brute
                .into_iter()
                .filter(|p| p.reduced_cost <= rc_star.checked_add(gap).unwrap_or(rc_star))
                .collect();
            assert_eq!(
                enumerate_residual_patterns(&mt, &pi, rc_star, gap, 100, PricingLimits::default()),
                ResidualEnumResult::Complete(expected)
            );
        }
    }
}

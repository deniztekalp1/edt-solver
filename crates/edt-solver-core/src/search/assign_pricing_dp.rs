//! Dual-path exact rational pricing oracle for assignment-with-resources machine types.

#[path = "assign_pricing_dp_gen.rs"]
mod gen_dp;
#[path = "assign_pricing_enum.rs"]
mod resid_enum;

pub use gen_dp::price_general_capped_dp;
pub use resid_enum::{ResidualEnumResult, enumerate_residual_patterns};

use crate::reformulate::Rat128;
use crate::search::assign_pricing_detect::{MachineType, ResourceKind};

pub(super) const INF_I128: i128 = i128::MAX / 4;
pub(super) const MAX_FAST_CAP: u64 = 50_000;
pub(super) const MAX_TOP_K: usize = 16;

/// A single feasible machine configuration with exact cost and reduced cost.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PricedPattern {
    pub jobs: Vec<usize>,
    pub exact_cost: Rat128,
    pub reduced_cost: Rat128,
}

/// Output of exact pricing for one [`MachineType`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PricingOutcome {
    pub best_reduced_cost: Rat128,
    pub patterns: Vec<PricedPattern>,
    pub used_fast_path: bool,
}

/// Deterministic state and work limits for exact pricing and residual enumeration.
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

#[derive(Debug, Clone, Copy)]
pub(super) struct CardSpec {
    pub(super) min_req: usize,
    pub(super) max_allowed: usize,
    pub(super) cap_at_min: bool,
    pub(super) num_buckets: usize,
}

impl CardSpec {
    pub(super) fn new(min_req: usize, max_allowed: usize, n_items: usize) -> Self {
        if max_allowed >= n_items {
            Self {
                min_req,
                max_allowed,
                cap_at_min: true,
                num_buckets: min_req + 1,
            }
        } else {
            Self {
                min_req,
                max_allowed,
                cap_at_min: false,
                num_buckets: max_allowed + 1,
            }
        }
    }

    #[inline]
    pub(super) fn next_bucket(self, c: usize) -> Option<usize> {
        if self.cap_at_min {
            Some((c + 1).min(self.min_req))
        } else if c < self.max_allowed {
            Some(c + 1)
        } else {
            None
        }
    }

    #[inline]
    pub(super) const fn is_terminal(self, c: usize) -> bool {
        if self.cap_at_min {
            c == self.min_req
        } else {
            c >= self.min_req && c <= self.max_allowed
        }
    }
}

pub(super) struct ScaledPrices {
    pub(super) common_den: i128,
    pub(super) item_rc: Vec<i128>,
    pub(super) res_pen: Vec<i128>,
}

const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm_u128(a: u128, b: u128) -> Option<u128> {
    if a == 0 || b == 0 {
        return Some(0);
    }
    (a / gcd_u128(a, b)).checked_mul(b)
}

impl ScaledPrices {
    pub(super) fn try_build(mt: &MachineType, pi: &[Rat128]) -> Option<Self> {
        let mut lcm_den = 1u128;
        let mut rc_rats = Vec::with_capacity(mt.allowed_jobs.len());
        for aj in &mt.allowed_jobs {
            let pj = *pi.get(aj.job_idx)?;
            let d = aj.direct_cost.checked_sub(pj)?;
            lcm_den = lcm_u128(lcm_den, u128::try_from(d.den()).ok()?)?;
            rc_rats.push(d);
        }
        for res in &mt.resources {
            if res.kind == ResourceKind::Overflow && !res.scaled_penalty.is_zero() {
                lcm_den = lcm_u128(lcm_den, u128::try_from(res.scaled_penalty.den()).ok()?)?;
            }
        }
        let common_den = i128::try_from(lcm_den).ok()?;
        let den_rat = Rat128::from_i128(common_den);
        let mut item_rc = Vec::with_capacity(rc_rats.len());
        let mut max_abs = 0u128;
        for d in rc_rats {
            let s = d.checked_mul(den_rat)?;
            if s.den() != 1 {
                return None;
            }
            item_rc.push(s.num());
            max_abs = max_abs.checked_add(s.num().unsigned_abs())?;
        }
        let mut res_pen = Vec::with_capacity(mt.resources.len());
        for res in &mt.resources {
            let p_i = if res.kind == ResourceKind::Overflow {
                let s = res.scaled_penalty.checked_mul(den_rat)?;
                if s.den() != 1 || s.num() < 0 {
                    return None;
                }
                s.num()
            } else {
                0
            };
            res_pen.push(p_i);
            let p_u = p_i.unsigned_abs();
            let mut sum_w = u128::from(res.cap);
            for &w in &res.weights {
                sum_w = sum_w.checked_add(u128::from(w))?;
            }
            max_abs = max_abs.checked_add(p_u.checked_mul(sum_w)?)?;
        }
        if max_abs > (INF_I128 as u128) / 4 {
            return None;
        }
        Some(Self {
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
    let k = local_indices.len();
    if k < mt.min_card || k > mt.max_card {
        return None;
    }
    let mut exact_cost = Rat128::ZERO;
    let mut dual_sum = Rat128::ZERO;
    let mut jobs = Vec::with_capacity(k);
    for &pos in local_indices {
        let aj = mt.allowed_jobs.get(pos)?;
        exact_cost = exact_cost.checked_add(aj.direct_cost)?;
        dual_sum = dual_sum.checked_add(*pi.get(aj.job_idx)?)?;
        jobs.push(aj.job_idx);
    }
    for res in &mt.resources {
        let mut load = 0u128;
        for &pos in local_indices {
            load = load.checked_add(u128::from(*res.weights.get(pos)?))?;
        }
        let cap = u128::from(res.cap);
        if load > cap {
            if res.kind == ResourceKind::Hard {
                return None;
            }
            let ov = i128::try_from(load - cap).ok()?;
            let ov_cost = res.scaled_penalty.checked_mul(Rat128::from_i128(ov))?;
            exact_cost = exact_cost.checked_add(ov_cost)?;
        }
    }
    let reduced_cost = exact_cost.checked_sub(dual_sum)?;
    Some(PricedPattern {
        jobs,
        exact_cost,
        reduced_cost,
    })
}

pub(super) fn find_collapsed_resources(mt: &MachineType) -> (Vec<usize>, Vec<usize>) {
    let n = mt.allowed_jobs.len();
    let mut collapsed = Vec::new();
    let mut remaining = Vec::new();
    for (r_idx, res) in mt.resources.iter().enumerate() {
        if res.kind != ResourceKind::Overflow {
            remaining.push(r_idx);
            continue;
        }
        if res.scaled_penalty.is_zero() || n < 2 {
            collapsed.push(r_idx);
            continue;
        }
        let (mut m1, mut m2) = (u64::MAX, u64::MAX);
        for &w in &res.weights {
            if w < m1 {
                m2 = m1;
                m1 = w;
            } else if w < m2 {
                m2 = w;
            }
        }
        if u128::from(m1) + u128::from(m2) >= u128::from(res.cap) {
            collapsed.push(r_idx);
        } else {
            remaining.push(r_idx);
        }
    }
    (collapsed, remaining)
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
}

#[inline]
fn insert_fast_topk(slots: &mut [FastEntry], cand: FastEntry) {
    let k = slots.len();
    if cand.cost >= slots[k - 1].cost {
        return;
    }
    let mut pos = k - 1;
    while pos > 0 && cand.cost < slots[pos - 1].cost {
        slots[pos] = slots[pos - 1];
        pos -= 1;
    }
    slots[pos] = cand;
}

fn trace_fast_pattern(
    layers: &[Vec<FastEntry>],
    k: usize,
    n: usize,
    mut state: usize,
    mut rank: usize,
) -> Vec<usize> {
    let mut items = Vec::new();
    for item in (0..n).rev() {
        let e = layers[item + 1][state * k + rank];
        if e.took {
            items.push(item);
        }
        state = e.prev_state as usize;
        rank = e.prev_rank as usize;
    }
    items.reverse();
    items
}

struct FastDpSpec<'a> {
    mt: &'a MachineType,
    rem_res: Option<usize>,
    cap: usize,
    card: CardSpec,
    item_costs: &'a [i128],
    const_offset: i128,
    rem_pen: i128,
    rem_hard: bool,
    k: usize,
}

fn step_fast_1d_layer(
    spec: &FastDpSpec<'_>,
    item: usize,
    prev: &[FastEntry],
    next: &mut [FastEntry],
) {
    let stride = spec.card.num_buckets;
    let w = spec
        .rem_res
        .map_or(0usize, |r| spec.mt.resources[r].weights[item] as usize);
    let d = spec.item_costs[item];
    for load in 0..=spec.cap {
        let take_ok = !spec.rem_hard || load.saturating_add(w) <= spec.cap;
        let (nload, ov_cost) = if spec.rem_res.is_none() {
            (0usize, 0i128)
        } else {
            let sum = load.saturating_add(w);
            if sum <= spec.cap {
                (sum, 0i128)
            } else {
                (spec.cap, ((sum - spec.cap) as i128) * spec.rem_pen)
            }
        };
        for c in 0..stride {
            let st = load * stride + c;
            let base = st * spec.k;
            if prev[base].cost >= INF_I128 {
                continue;
            }
            let next_c = take_ok.then(|| spec.card.next_bucket(c)).flatten();
            for r in 0..spec.k {
                let e = prev[base + r];
                if e.cost >= INF_I128 {
                    break;
                }
                insert_fast_topk(
                    &mut next[base..base + spec.k],
                    FastEntry {
                        cost: e.cost,
                        prev_state: st as u32,
                        prev_rank: r as u8,
                        took: false,
                    },
                );
                if let Some(nc) = next_c {
                    let dst = (nload * stride + nc) * spec.k;
                    insert_fast_topk(
                        &mut next[dst..dst + spec.k],
                        FastEntry {
                            cost: e.cost + d + ov_cost,
                            prev_state: st as u32,
                            prev_rank: r as u8,
                            took: true,
                        },
                    );
                }
            }
        }
    }
}

fn run_fast_1d_dp(spec: &FastDpSpec<'_>, limits: PricingLimits) -> Option<Vec<Vec<usize>>> {
    let n = spec.mt.allowed_jobs.len();
    let stride = spec.card.num_buckets;
    let num_states = (spec.cap + 1).checked_mul(stride)?;
    let layer_len = num_states.checked_mul(spec.k)?;
    if num_states > limits.max_states
        || (n + 1).checked_mul(layer_len)? > limits.max_states.saturating_mul(8)
    {
        return None;
    }

    let work_deadline = crate::work::current().saturating_add(limits.work_cap);
    let mut layers = vec![vec![FastEntry::EMPTY; layer_len]; n + 1];
    layers[0][0] = FastEntry {
        cost: 0,
        prev_state: 0,
        prev_rank: 0,
        took: false,
    };

    for item in 0..n {
        crate::work::add((num_states * spec.k) as u64);
        if crate::work::current() >= work_deadline {
            return None;
        }
        let (left, right) = layers.split_at_mut(item + 1);
        step_fast_1d_layer(spec, item, &left[item], &mut right[0]);
    }

    let mut term_best: Vec<(i128, usize, usize)> = Vec::new();
    let last = &layers[n];
    for load in 0..=spec.cap {
        for c in 0..stride {
            if !spec.card.is_terminal(c) {
                continue;
            }
            let st = load * stride + c;
            for r in 0..spec.k {
                let e = last[st * spec.k + r];
                if e.cost >= INF_I128 {
                    break;
                }
                term_best.push((e.cost + spec.const_offset, st, r));
            }
        }
    }
    term_best.sort_by_key(|&(cost, st, r)| (cost, st, r));
    term_best.truncate(spec.k);
    Some(
        term_best
            .into_iter()
            .map(|(_, st, r)| trace_fast_pattern(&layers, spec.k, n, st, r))
            .collect(),
    )
}

pub(super) fn finalize_patterns(
    mt: &MachineType,
    pi: &[Rat128],
    subsets: Vec<Vec<usize>>,
    top_k: usize,
    used_fast_path: bool,
) -> Option<PricingOutcome> {
    let mut patterns = Vec::with_capacity(subsets.len());
    for sub in subsets {
        patterns.push(eval_pattern_exact(mt, pi, &sub)?);
    }
    patterns.sort_by(|a, b| {
        a.reduced_cost
            .cmp(&b.reduced_cost)
            .then_with(|| a.jobs.cmp(&b.jobs))
    });
    patterns.dedup_by(|a, b| a.jobs == b.jobs);
    patterns.truncate(top_k);
    let best_reduced_cost = patterns.first()?.reduced_cost;
    Some(PricingOutcome {
        best_reduced_cost,
        patterns,
        used_fast_path,
    })
}

/// Fast pricing path using flat 1D DP and automatic saturated-resource collapse.
///
/// Returns `None` if the machine type has `>= 2` uncollapsed resources, exceeds `MAX_FAST_CAP`,
/// overflows safe `i128` scaling, or hits `limits`.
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
    let (collapsed, remaining) = find_collapsed_resources(mt);
    if remaining.len() > 1 {
        return None;
    }
    let rem_res = remaining.first().copied();
    let cap = match rem_res {
        None => 0usize,
        Some(r) => {
            if mt.resources[r].cap > MAX_FAST_CAP {
                return None;
            }
            mt.resources[r].cap as usize
        }
    };

    let use_collapse = !collapsed.is_empty();
    let mut subsets: Vec<Vec<usize>> = Vec::new();
    if use_collapse {
        if mt.min_card == 0 && eval_pattern_exact(mt, pi, &[]).is_some() {
            subsets.push(Vec::new());
        }
        if mt.min_card <= 1 && mt.max_card >= 1 {
            let mut singles: Vec<(Rat128, usize)> = Vec::new();
            for pos in 0..n {
                if let Some(p) = eval_pattern_exact(mt, pi, &[pos]) {
                    singles.push((p.reduced_cost, pos));
                }
            }
            singles.sort_by_key(|&(rc, pos)| (rc, pos));
            for (_, pos) in singles.into_iter().take(k) {
                subsets.push(vec![pos]);
            }
        }
    }

    let min_req = if use_collapse {
        mt.min_card.max(2)
    } else {
        mt.min_card
    };
    if min_req <= mt.max_card && min_req <= n {
        let mut item_costs = scaled.item_rc;
        let mut const_offset = 0i128;
        for &r in &collapsed {
            let p = scaled.res_pen[r];
            const_offset -= p * i128::from(mt.resources[r].cap);
            for (i, cost) in item_costs.iter_mut().enumerate() {
                *cost += p * i128::from(mt.resources[r].weights[i]);
            }
        }
        let (rem_pen, rem_hard) = match rem_res {
            None => (0i128, false),
            Some(r) => (
                scaled.res_pen[r],
                mt.resources[r].kind == ResourceKind::Hard,
            ),
        };
        let spec = FastDpSpec {
            mt,
            rem_res,
            cap,
            card: CardSpec::new(min_req, mt.max_card, n),
            item_costs: &item_costs,
            const_offset,
            rem_pen,
            rem_hard,
            k,
        };
        subsets.extend(run_fast_1d_dp(&spec, limits)?);
    }

    finalize_patterns(mt, pi, subsets, k, true)
}

/// Unified exact pricing oracle: tries [`price_fast_path`] first, falling back to
/// [`price_general_capped_dp`] for arbitrary multi-resource machine types.
#[must_use]
pub fn price_machine_type(
    mt: &MachineType,
    pi: &[Rat128],
    top_k: usize,
    limits: PricingLimits,
) -> Option<PricingOutcome> {
    if let Some(fast) = price_fast_path(mt, pi, top_k, limits) {
        return Some(fast);
    }
    price_general_capped_dp(mt, pi, top_k, limits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::assign_pricing_detect::{AllowedJob, ScaledResource};

    fn sample_two_res_type(sat_first: bool) -> MachineType {
        let allowed_jobs: Vec<AllowedJob> = (0..5)
            .map(|j| AllowedJob {
                job_idx: j,
                direct_cost: Rat128::new((j as i128) + 1, 2).unwrap_or(Rat128::ZERO),
            })
            .collect();
        let r0 = ScaledResource {
            kind: ResourceKind::Overflow,
            cap: if sat_first { 6 } else { 12 },
            scaled_penalty: Rat128::new(3, 2).unwrap_or(Rat128::ONE),
            weights: vec![3, 4, 5, 3, 4],
        };
        let r1 = ScaledResource {
            kind: ResourceKind::Overflow,
            cap: 9,
            scaled_penalty: Rat128::ONE,
            weights: vec![2, 5, 4, 6, 3],
        };
        MachineType {
            type_id: 0,
            multiplicity: 2,
            min_card: 1,
            max_card: 5,
            allowed_jobs,
            resources: vec![r0, r1],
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
            let mut brute = Vec::new();
            for mask in 1usize..(1usize << 5) {
                let sub: Vec<usize> = (0..5).filter(|&i| (mask & (1 << i)) != 0).collect();
                if let Some(p) = eval_pattern_exact(&mt, &pi, &sub) {
                    brute.push(p);
                }
            }
            brute.sort_by(|a, b| {
                a.reduced_cost
                    .cmp(&b.reduced_cost)
                    .then_with(|| a.jobs.cmp(&b.jobs))
            });

            let general = price_general_capped_dp(&mt, &pi, 3, PricingLimits::default());
            assert!(general.is_some());
            if let Some(g) = general {
                let gen_rcs: Vec<Rat128> = g.patterns.iter().map(|p| p.reduced_cost).collect();
                let brute_rcs: Vec<Rat128> = brute.iter().take(3).map(|p| p.reduced_cost).collect();
                assert_eq!(gen_rcs, brute_rcs);
            }

            let fast = price_fast_path(&mt, &pi, 3, PricingLimits::default());
            assert_eq!(fast.is_some(), sat);
            if let Some(f) = fast {
                let fast_rcs: Vec<Rat128> = f.patterns.iter().map(|p| p.reduced_cost).collect();
                let brute_rcs: Vec<Rat128> = brute.iter().take(3).map(|p| p.reduced_cost).collect();
                assert_eq!(fast_rcs, brute_rcs);
            }

            let gap = Rat128::from_i64(4);
            let rc_star = brute[0].reduced_cost;
            let expected: Vec<PricedPattern> = brute
                .into_iter()
                .filter(|p| p.reduced_cost <= rc_star.checked_add(gap).unwrap_or(rc_star))
                .collect();
            let res =
                enumerate_residual_patterns(&mt, &pi, rc_star, gap, 100, PricingLimits::default());
            assert_eq!(res, ResidualEnumResult::Complete(expected));
        }
    }
}

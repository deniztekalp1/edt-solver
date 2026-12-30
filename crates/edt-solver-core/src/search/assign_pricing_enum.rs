use crate::reformulate::Rat128;
use crate::search::assign_pricing_detect::{MachineType, ResourceKind};
use crate::search::assign_pricing_dp::{
    CardSpec, INF_I128, MAX_FAST_CAP, PricedPattern, PricingLimits, ScaledPrices,
    eval_pattern_exact, find_collapsed_resources,
};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResidualEnumResult {
    /// Exhaustively enumerated every feasible pattern with `rc(S) - rc* <= gap`.
    Complete(Vec<PricedPattern>),
    /// Hit pattern cap, state cap, work cap, or arithmetic overflow; proof cannot transfer.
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

fn floor_i128(r: Rat128) -> i128 {
    let mut q = r.num() / r.den();
    if r.num() < 0 && r.num() % r.den() != 0 {
        q -= 1;
    }
    q
}

fn compute_thresh_i128(thresh_rat: Rat128, common_den: i128) -> Option<i128> {
    let scaled = thresh_rat.checked_mul(Rat128::from_i128(common_den))?;
    let val = floor_i128(scaled);
    (val < INF_I128 / 2 && val > -INF_I128 / 2).then_some(val)
}

fn collect_small_card_patterns(
    mt: &MachineType,
    pi: &[Rat128],
    thresh: Rat128,
    max_patterns: usize,
    out: &mut Vec<PricedPattern>,
) -> bool {
    if mt.min_card == 0
        && let Some(p) = eval_pattern_exact(mt, pi, &[])
        && p.reduced_cost <= thresh
    {
        if out.len() >= max_patterns {
            return false;
        }
        out.push(p);
    }
    if mt.min_card <= 1 && mt.max_card >= 1 {
        for pos in 0..mt.allowed_jobs.len() {
            if let Some(p) = eval_pattern_exact(mt, pi, &[pos])
                && p.reduced_cost <= thresh
            {
                if out.len() >= max_patterns {
                    return false;
                }
                out.push(p);
            }
        }
    }
    true
}

struct FastEnumEnv<'a> {
    mt: &'a MachineType,
    pi: &'a [Rat128],
    rem_res: Option<usize>,
    cap: usize,
    card: CardSpec,
    item_costs: &'a [i128],
    rem_pen: i128,
    rem_hard: bool,
    thresh_i: i128,
    thresh_rat: Rat128,
    max_patterns: usize,
    work_deadline: u64,
    suf: Vec<Vec<i128>>,
}

impl FastEnumEnv<'_> {
    fn dfs(
        &self,
        item: usize,
        load: usize,
        c: usize,
        acc: i128,
        cur: &mut Vec<usize>,
        out: &mut Vec<PricedPattern>,
    ) -> bool {
        let n = self.mt.allowed_jobs.len();
        let stride = self.card.num_buckets;
        let rem = self.suf[item][load * stride + c];
        if rem >= INF_I128 || acc + rem > self.thresh_i {
            return true;
        }
        if crate::work::current() >= self.work_deadline {
            return false;
        }
        if item == n {
            let Some(pat) = eval_pattern_exact(self.mt, self.pi, cur) else {
                return false;
            };
            if pat.reduced_cost <= self.thresh_rat {
                if out.len() >= self.max_patterns {
                    return false;
                }
                out.push(pat);
            }
            return true;
        }
        crate::work::add(1);
        if !self.dfs(item + 1, load, c, acc, cur, out) {
            return false;
        }
        if let Some(nc) = self.card.next_bucket(c) {
            let (nload, ov_cost, ok) = match self.rem_res {
                None => (0usize, 0i128, true),
                Some(r_idx) => {
                    let sum_u128 = u128::from(load as u64)
                        + u128::from(self.mt.resources[r_idx].weights[item]);
                    let cap_u128 = u128::from(self.cap as u64);
                    if self.rem_hard {
                        (sum_u128 as usize, 0i128, sum_u128 <= cap_u128)
                    } else if sum_u128 <= cap_u128 {
                        (sum_u128 as usize, 0i128, true)
                    } else {
                        let Some(ov) = i128::try_from(sum_u128 - cap_u128)
                            .ok()
                            .and_then(|o| o.checked_mul(self.rem_pen))
                        else {
                            return false;
                        };
                        (self.cap, ov, true)
                    }
                }
            };
            if ok {
                cur.push(item);
                let cont = self.dfs(
                    item + 1,
                    nload,
                    nc,
                    acc + self.item_costs[item] + ov_cost,
                    cur,
                    out,
                );
                cur.pop();
                if !cont {
                    return false;
                }
            }
        }
        true
    }
}

struct FastSufBuild<'a> {
    mt: &'a MachineType,
    rem_res: Option<usize>,
    cap: usize,
    card: CardSpec,
    item_costs: &'a [i128],
    const_offset: i128,
    rem_pen: i128,
    rem_hard: bool,
    work_deadline: u64,
}

fn build_fast_suffix_table(spec: &FastSufBuild<'_>) -> Option<Vec<Vec<i128>>> {
    let n = spec.mt.allowed_jobs.len();
    let stride = spec.card.num_buckets;
    let num_states = (spec.cap + 1) * stride;
    let mut suf = vec![vec![INF_I128; num_states]; n + 1];
    for load in 0..=spec.cap {
        for c in 0..stride {
            if spec.card.is_terminal(c) {
                suf[n][load * stride + c] = spec.const_offset;
            }
        }
    }
    for i in (0..n).rev() {
        crate::work::add(num_states as u64);
        if crate::work::current() >= spec.work_deadline {
            return None;
        }
        let w = spec
            .rem_res
            .map_or(0u64, |r| spec.mt.resources[r].weights[i]);
        let cap_u128 = u128::from(spec.cap as u64);
        let d = spec.item_costs[i];
        let (left, right) = suf.split_at_mut(i + 1);
        let (cur_row, nxt_row) = (&mut left[i], &right[0]);
        for load in 0..=spec.cap {
            let sum_u128 = u128::from(load as u64) + u128::from(w);
            let take_ok = !spec.rem_hard || sum_u128 <= cap_u128;
            let (nload, ov_cost) = if spec.rem_res.is_none() {
                (0usize, 0i128)
            } else if sum_u128 <= cap_u128 {
                (sum_u128 as usize, 0i128)
            } else {
                let ov = i128::try_from(sum_u128 - cap_u128)
                    .ok()
                    .and_then(|o| o.checked_mul(spec.rem_pen))?;
                (spec.cap, ov)
            };
            for c in 0..stride {
                let mut best = nxt_row[load * stride + c];
                if take_ok && let Some(nc) = spec.card.next_bucket(c) {
                    let sub = nxt_row[nload * stride + nc];
                    if sub < INF_I128 {
                        best = best.min(d + ov_cost + sub);
                    }
                }
                cur_row[load * stride + c] = best;
            }
        }
    }
    Some(suf)
}

fn try_enum_fast_path(
    mt: &MachineType,
    pi: &[Rat128],
    scaled: &ScaledPrices,
    thresh_rat: Rat128,
    max_patterns: usize,
    limits: PricingLimits,
) -> Option<ResidualEnumResult> {
    let n = mt.allowed_jobs.len();
    let thresh_i = compute_thresh_i128(thresh_rat, scaled.common_den)?;
    let (collapsed, remaining) = find_collapsed_resources(mt);
    if remaining.len() > 1 {
        return None;
    }
    let rem_res = remaining.first().copied();
    let cap = match rem_res {
        None => 0usize,
        Some(r) if mt.resources[r].cap <= MAX_FAST_CAP => mt.resources[r].cap as usize,
        Some(_) => return None,
    };
    let use_collapse = !collapsed.is_empty();
    let min_req = if use_collapse {
        mt.min_card.max(2)
    } else {
        mt.min_card
    };
    let mut out = Vec::new();
    if use_collapse && !collect_small_card_patterns(mt, pi, thresh_rat, max_patterns, &mut out) {
        return Some(ResidualEnumResult::Incomplete(out));
    }
    if min_req > mt.max_card || min_req > n {
        out.sort_by(|a, b| {
            a.reduced_cost
                .cmp(&b.reduced_cost)
                .then_with(|| a.jobs.cmp(&b.jobs))
        });
        return Some(ResidualEnumResult::Complete(out));
    }

    let card = CardSpec::new(min_req, mt.max_card, n);
    let num_states = (cap + 1).checked_mul(card.num_buckets)?;
    if num_states > limits.max_states
        || (n + 1).checked_mul(num_states)? > limits.max_states.saturating_mul(4)
    {
        return None;
    }

    let mut item_costs = scaled.item_rc.clone();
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
    let work_deadline = crate::work::current().saturating_add(limits.work_cap);
    let Some(suf) = build_fast_suffix_table(&FastSufBuild {
        mt,
        rem_res,
        cap,
        card,
        item_costs: &item_costs,
        const_offset,
        rem_pen,
        rem_hard,
        work_deadline,
    }) else {
        return Some(ResidualEnumResult::Incomplete(out));
    };

    let env = FastEnumEnv {
        mt,
        pi,
        rem_res,
        cap,
        card,
        item_costs: &item_costs,
        rem_pen,
        rem_hard,
        thresh_i,
        thresh_rat,
        max_patterns,
        work_deadline,
        suf,
    };
    let mut cur = Vec::with_capacity(n);
    let complete = env.dfs(0, 0, 0, 0, &mut cur, &mut out);
    out.sort_by(|a, b| {
        a.reduced_cost
            .cmp(&b.reduced_cost)
            .then_with(|| a.jobs.cmp(&b.jobs))
    });
    Some(if complete {
        ResidualEnumResult::Complete(out)
    } else {
        ResidualEnumResult::Incomplete(out)
    })
}

type GenStateKey = (Vec<u64>, usize);

struct GenLayer {
    states: Vec<GenStateKey>,
    index: BTreeMap<GenStateKey, usize>,
    suf: Vec<i128>,
}

struct GenEnumEnv<'a> {
    mt: &'a MachineType,
    pi: &'a [Rat128],
    scaled: &'a ScaledPrices,
    card: CardSpec,
    layers: Vec<GenLayer>,
    thresh_i: i128,
    thresh_rat: Rat128,
    max_patterns: usize,
    work_deadline: u64,
}

impl GenEnumEnv<'_> {
    fn dfs(
        &self,
        item: usize,
        state_idx: usize,
        acc: i128,
        cur: &mut Vec<usize>,
        out: &mut Vec<PricedPattern>,
    ) -> bool {
        let rem = self.layers[item].suf[state_idx];
        if rem >= INF_I128 || acc + rem > self.thresh_i {
            return true;
        }
        if crate::work::current() >= self.work_deadline {
            return false;
        }
        let n = self.mt.allowed_jobs.len();
        if item == n {
            let Some(pat) = eval_pattern_exact(self.mt, self.pi, cur) else {
                return false;
            };
            if pat.reduced_cost <= self.thresh_rat {
                if out.len() >= self.max_patterns {
                    return false;
                }
                out.push(pat);
            }
            return true;
        }
        crate::work::add(1);
        let key = &self.layers[item].states[state_idx];
        if let Some(&skip_idx) = self.layers[item + 1].index.get(key)
            && !self.dfs(item + 1, skip_idx, acc, cur, out)
        {
            return false;
        }
        if let Some(nc) = self.card.next_bucket(key.1)
            && let Some((next_loads, ov_cost)) = step_multi_res(self.mt, self.scaled, &key.0, item)
            && let Some(&take_idx) = self.layers[item + 1].index.get(&(next_loads, nc))
        {
            cur.push(item);
            let cont = self.dfs(
                item + 1,
                take_idx,
                acc + self.scaled.item_rc[item] + ov_cost,
                cur,
                out,
            );
            cur.pop();
            if !cont {
                return false;
            }
        }
        true
    }
}

fn step_multi_res(
    mt: &MachineType,
    scaled: &ScaledPrices,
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
            ov_cost += ov * scaled.res_pen[r_idx];
            next.push(res.cap);
        }
    }
    Some((next, ov_cost))
}

fn build_gen_layers(
    mt: &MachineType,
    scaled: &ScaledPrices,
    card: CardSpec,
    limits: PricingLimits,
    work_deadline: u64,
) -> Option<Vec<GenLayer>> {
    let n = mt.allowed_jobs.len();
    let mut layers: Vec<GenLayer> = Vec::with_capacity(n + 1);
    let init_key: GenStateKey = (vec![0u64; mt.resources.len()], 0usize);
    let mut init_idx = BTreeMap::new();
    init_idx.insert(init_key.clone(), 0);
    layers.push(GenLayer {
        states: vec![init_key],
        index: init_idx,
        suf: Vec::new(),
    });
    for item in 0..n {
        let mut next_index: BTreeMap<GenStateKey, usize> = BTreeMap::new();
        let mut next_states: Vec<GenStateKey> = Vec::new();
        let mut insert_key = |k: GenStateKey| -> bool {
            if !next_index.contains_key(&k) {
                if next_states.len() >= limits.max_states {
                    return false;
                }
                let id = next_states.len();
                next_index.insert(k.clone(), id);
                next_states.push(k);
            }
            true
        };
        for key in &layers[item].states {
            crate::work::add(1);
            if crate::work::current() >= work_deadline || !insert_key(key.clone()) {
                return None;
            }
            if let Some(nc) = card.next_bucket(key.1)
                && let Some((nl, _)) = step_multi_res(mt, scaled, &key.0, item)
                && !insert_key((nl, nc))
            {
                return None;
            }
        }
        layers.push(GenLayer {
            states: next_states,
            index: next_index,
            suf: Vec::new(),
        });
    }
    Some(layers)
}

fn fill_gen_suffix(
    mt: &MachineType,
    scaled: &ScaledPrices,
    card: CardSpec,
    layers: &mut [GenLayer],
    work_deadline: u64,
) -> bool {
    let n = mt.allowed_jobs.len();
    layers[n].suf = layers[n]
        .states
        .iter()
        .map(|k| if card.is_terminal(k.1) { 0 } else { INF_I128 })
        .collect();
    for item in (0..n).rev() {
        let (left, right) = layers.split_at_mut(item + 1);
        let (cur_l, nxt_l) = (&mut left[item], &right[0]);
        let mut suf = vec![INF_I128; cur_l.states.len()];
        for (s_idx, key) in cur_l.states.iter().enumerate() {
            crate::work::add(1);
            if crate::work::current() >= work_deadline {
                return false;
            }
            let mut best = nxt_l.index.get(key).map_or(INF_I128, |&ni| nxt_l.suf[ni]);
            if let Some(nc) = card.next_bucket(key.1)
                && let Some((nl, ov_cost)) = step_multi_res(mt, scaled, &key.0, item)
                && let Some(&ni) = nxt_l.index.get(&(nl, nc))
            {
                let sub = nxt_l.suf[ni];
                if sub < INF_I128 {
                    best = best.min(scaled.item_rc[item] + ov_cost + sub);
                }
            }
            suf[s_idx] = best;
        }
        cur_l.suf = suf;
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
    let n = mt.allowed_jobs.len();
    let card = CardSpec::new(mt.min_card, mt.max_card, n);
    let work_deadline = crate::work::current().saturating_add(limits.work_cap);
    let Some(mut layers) = build_gen_layers(mt, scaled, card, limits, work_deadline) else {
        return ResidualEnumResult::Incomplete(Vec::new());
    };
    if !fill_gen_suffix(mt, scaled, card, &mut layers, work_deadline) {
        return ResidualEnumResult::Incomplete(Vec::new());
    }
    let env = GenEnumEnv {
        mt,
        pi,
        scaled,
        card,
        layers,
        thresh_i,
        thresh_rat,
        max_patterns,
        work_deadline,
    };
    let mut cur = Vec::with_capacity(n);
    let mut out = Vec::new();
    let complete = env.dfs(0, 0, 0, &mut cur, &mut out);
    out.sort_by(|a, b| {
        a.reduced_cost
            .cmp(&b.reduced_cost)
            .then_with(|| a.jobs.cmp(&b.jobs))
    });
    if complete {
        ResidualEnumResult::Complete(out)
    } else {
        ResidualEnumResult::Incomplete(out)
    }
}

/// Enumerates all feasible patterns `S` for `mt` satisfying `rc_t(S) - rc_star <= gap`
/// in exact `Rat128` arithmetic, stopping cleanly on `max_patterns` or `limits`.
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
    let Some(thresh_rat) = rc_star.checked_add(gap) else {
        return ResidualEnumResult::Incomplete(Vec::new());
    };
    let Some(scaled) = ScaledPrices::try_build(mt, pi) else {
        return ResidualEnumResult::Incomplete(Vec::new());
    };
    if let Some(res) = try_enum_fast_path(mt, pi, &scaled, thresh_rat, max_patterns, limits) {
        return res;
    }
    enum_general_path(mt, pi, &scaled, thresh_rat, max_patterns, limits)
}

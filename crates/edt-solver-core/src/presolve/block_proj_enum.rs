//! Exact `Rat128` complete block enumeration with partial activity bound pruning.

use crate::budget::Budget;
use crate::presolve::block_proj::discover::{CandidateBlock, DiscoveryContext, EligibleVar};
use crate::presolve::block_proj::{
    BlockEnumResult, BlockProjectionConfig, CompleteBlockTable, IncompleteConfigPool,
    ProjectedConfig,
};
use crate::problem::{MipProblem, RowSense};
use crate::reformulate::Rat128;
use std::cmp::Reverse;
use std::collections::BTreeMap;

struct LocalRowRat {
    coeffs: Vec<Rat128>,
    lhs: Option<Rat128>,
    rhs: Option<Rat128>,
    suf_min: Vec<Rat128>,
    suf_max: Vec<Rat128>,
}

struct ExtRowRat {
    row_id: usize,
    terms: Vec<(usize, Rat128)>,
}

struct EnumModel {
    d: usize,
    order_to_local: Vec<usize>,
    lbs: Vec<i64>,
    ubs: Vec<i64>,
    objs: Vec<Rat128>,
    local_rows: Vec<LocalRowRat>,
    ext_rows: Vec<ExtRowRat>,
    ext_row_coeffs_local: Vec<(usize, Vec<(usize, Rat128)>)>,
}

type ExtContrib = Vec<(usize, Rat128)>;
type ConfigMap = BTreeMap<ExtContrib, (Rat128, Vec<i64>)>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum AbortReason {
    None,
    Incomplete,
    Unsupported,
}

struct DfsState<'a> {
    model: &'a EnumModel,
    cfg: &'a BlockProjectionConfig,
    budget: Budget,
    band: Rat128,
    work_used: &'a mut u64,
    terminal_nodes: usize,
    total_steps: usize,
    max_steps: usize,
    assign_ord: Vec<i64>,
    cur_act: Vec<Rat128>,
    configs: ConfigMap,
    abort: AbortReason,
}

fn build_local_rows(
    problem: &MipProblem,
    cand: &CandidateBlock,
    col_to_local: &BTreeMap<usize, usize>,
    local_to_order: &[usize],
    lbs: &[i64],
    ubs: &[i64],
) -> Option<Vec<LocalRowRat>> {
    let d = lbs.len();
    let mut local_rows = Vec::with_capacity(cand.local_rows.len());
    for &r in &cand.local_rows {
        let row = &problem.rows[r];
        if row.sense == RowSense::Free {
            continue;
        }
        let lhs = if row.lhs.is_finite() {
            Some(Rat128::from_f64_exact(row.lhs)?)
        } else {
            None
        };
        let rhs = if row.rhs.is_finite() {
            Some(Rat128::from_f64_exact(row.rhs)?)
        } else {
            None
        };
        let mut coeffs = vec![Rat128::ZERO; d];
        for (&c, &a) in row.cols.iter().zip(row.vals.iter()) {
            if a == 0.0 {
                continue;
            }
            let lj = *col_to_local.get(&c.as_usize())?;
            let ord_pos = local_to_order[lj];
            let coeff = Rat128::from_f64_exact(a)?;
            coeffs[ord_pos] = coeffs[ord_pos].checked_add(coeff)?;
        }
        let mut suf_min = vec![Rat128::ZERO; d + 1];
        let mut suf_max = vec![Rat128::ZERO; d + 1];
        for pos in (0..d).rev() {
            let t_lb = coeffs[pos].checked_mul_i64(lbs[pos])?;
            let t_ub = coeffs[pos].checked_mul_i64(ubs[pos])?;
            let (lo, hi) = if t_lb <= t_ub {
                (t_lb, t_ub)
            } else {
                (t_ub, t_lb)
            };
            suf_min[pos] = suf_min[pos + 1].checked_add(lo)?;
            suf_max[pos] = suf_max[pos + 1].checked_add(hi)?;
        }
        local_rows.push(LocalRowRat {
            coeffs,
            lhs,
            rhs,
            suf_min,
            suf_max,
        });
    }
    Some(local_rows)
}

fn build_enum_model(
    problem: &MipProblem,
    cand: &CandidateBlock,
    eligible: &[Option<EligibleVar>],
) -> Option<EnumModel> {
    let d = cand.block_cols.len();
    let mut local_deg = vec![0usize; d];
    let mut col_to_local: BTreeMap<usize, usize> = BTreeMap::new();
    let mut evs = Vec::with_capacity(d);
    for (local_j, &orig_c) in cand.block_cols.iter().enumerate() {
        col_to_local.insert(orig_c, local_j);
        evs.push(eligible[orig_c]?);
    }
    for &r in &cand.local_rows {
        let row = &problem.rows[r];
        for (&c, &a) in row.cols.iter().zip(row.vals.iter()) {
            if a != 0.0
                && let Some(&lj) = col_to_local.get(&c.as_usize())
            {
                local_deg[lj] += 1;
            }
        }
    }

    let mut order_to_local: Vec<usize> = (0..d).collect();
    order_to_local.sort_unstable_by_key(|&lj| {
        (
            evs[lj].dom_size,
            Reverse(local_deg[lj]),
            cand.block_cols[lj],
        )
    });
    let mut local_to_order = vec![0usize; d];
    for (ord_pos, &lj) in order_to_local.iter().enumerate() {
        local_to_order[lj] = ord_pos;
    }

    let lbs: Vec<i64> = order_to_local.iter().map(|&lj| evs[lj].lb).collect();
    let ubs: Vec<i64> = order_to_local.iter().map(|&lj| evs[lj].ub).collect();
    let objs: Vec<Rat128> = order_to_local.iter().map(|&lj| evs[lj].min_obj).collect();
    let local_rows = build_local_rows(problem, cand, &col_to_local, &local_to_order, &lbs, &ubs)?;

    let mut ext_rows = Vec::with_capacity(cand.ext_rows.len());
    let mut ext_row_coeffs_local = Vec::with_capacity(cand.ext_rows.len());
    for &r in &cand.ext_rows {
        let row = &problem.rows[r];
        let mut ord_terms = Vec::new();
        let mut loc_terms = Vec::new();
        for (&c, &a) in row.cols.iter().zip(row.vals.iter()) {
            if a == 0.0 {
                continue;
            }
            if let Some(&lj) = col_to_local.get(&c.as_usize()) {
                let coeff = Rat128::from_f64_exact(a)?;
                ord_terms.push((local_to_order[lj], coeff));
                loc_terms.push((lj, coeff));
            }
        }
        if !ord_terms.is_empty() {
            ord_terms.sort_unstable_by_key(|&(pos, _)| pos);
            loc_terms.sort_unstable_by_key(|&(lj, _)| lj);
            ext_rows.push(ExtRowRat {
                row_id: r,
                terms: ord_terms,
            });
            ext_row_coeffs_local.push((r, loc_terms));
        }
    }

    Some(EnumModel {
        d,
        order_to_local,
        lbs,
        ubs,
        objs,
        local_rows,
        ext_rows,
        ext_row_coeffs_local,
    })
}

impl DfsState<'_> {
    fn check_limits(&mut self) -> bool {
        self.total_steps += 1;
        *self.work_used = self.work_used.saturating_add(1);
        if *self.work_used > self.cfg.max_work_units
            || self.terminal_nodes > self.cfg.max_domain_size
            || self.total_steps > self.max_steps
            || (self.total_steps.is_multiple_of(256) && self.budget.is_time_exceeded())
        {
            self.abort = AbortReason::Incomplete;
            return false;
        }
        true
    }

    fn can_prune_partial(&mut self, pos: usize) -> bool {
        for (r_idx, row) in self.model.local_rows.iter().enumerate() {
            let act = self.cur_act[r_idx];
            if let Some(lhs) = row.lhs {
                let Some(max_pos) = act.checked_add(row.suf_max[pos]) else {
                    self.abort = AbortReason::Unsupported;
                    return true;
                };
                let Some(lhs_lo) = lhs.checked_sub(self.band) else {
                    self.abort = AbortReason::Unsupported;
                    return true;
                };
                if max_pos <= lhs_lo {
                    self.terminal_nodes += 1;
                    return true;
                }
            }
            if let Some(rhs) = row.rhs {
                let Some(min_pos) = act.checked_add(row.suf_min[pos]) else {
                    self.abort = AbortReason::Unsupported;
                    return true;
                };
                let Some(rhs_hi) = rhs.checked_add(self.band) else {
                    self.abort = AbortReason::Unsupported;
                    return true;
                };
                if min_pos >= rhs_hi {
                    self.terminal_nodes += 1;
                    return true;
                }
            }
        }
        false
    }

    fn evaluate_leaf(&mut self) {
        self.terminal_nodes += 1;
        if self.terminal_nodes > self.cfg.max_domain_size {
            self.abort = AbortReason::Incomplete;
            return;
        }
        for (r_idx, row) in self.model.local_rows.iter().enumerate() {
            let act = self.cur_act[r_idx];
            if let Some(lhs) = row.lhs
                && act < lhs
            {
                let Some(lhs_lo) = lhs.checked_sub(self.band) else {
                    self.abort = AbortReason::Unsupported;
                    return;
                };
                if act > lhs_lo {
                    self.abort = AbortReason::Unsupported;
                }
                return;
            }
            if let Some(rhs) = row.rhs
                && act > rhs
            {
                let Some(rhs_hi) = rhs.checked_add(self.band) else {
                    self.abort = AbortReason::Unsupported;
                    return;
                };
                if act < rhs_hi {
                    self.abort = AbortReason::Unsupported;
                }
                return;
            }
        }

        let mut cost = Rat128::ZERO;
        for pos in 0..self.model.d {
            let Some(term) = self.model.objs[pos].checked_mul_i64(self.assign_ord[pos]) else {
                self.abort = AbortReason::Unsupported;
                return;
            };
            let Some(next) = cost.checked_add(term) else {
                self.abort = AbortReason::Unsupported;
                return;
            };
            cost = next;
        }

        let mut ext_contrib = Vec::with_capacity(self.model.ext_rows.len());
        for er in &self.model.ext_rows {
            let mut acc = Rat128::ZERO;
            for &(pos, coeff) in &er.terms {
                let Some(term) = coeff.checked_mul_i64(self.assign_ord[pos]) else {
                    self.abort = AbortReason::Unsupported;
                    return;
                };
                let Some(next) = acc.checked_add(term) else {
                    self.abort = AbortReason::Unsupported;
                    return;
                };
                acc = next;
            }
            if !acc.is_zero() {
                ext_contrib.push((er.row_id, acc));
            }
        }

        let mut witness = vec![0i64; self.model.d];
        for (ord_pos, &lj) in self.model.order_to_local.iter().enumerate() {
            witness[lj] = self.assign_ord[ord_pos];
        }

        if let Some((best_cost, best_wit)) = self.configs.get_mut(&ext_contrib) {
            if cost < *best_cost || (cost == *best_cost && witness < *best_wit) {
                *best_cost = cost;
                *best_wit = witness;
            }
        } else {
            if self.configs.len() >= self.cfg.max_configs_per_block {
                self.abort = AbortReason::Incomplete;
                return;
            }
            self.configs.insert(ext_contrib, (cost, witness));
        }
    }

    fn dfs(&mut self, pos: usize) {
        if self.abort != AbortReason::None || !self.check_limits() {
            return;
        }
        if pos == self.model.d {
            self.evaluate_leaf();
            return;
        }
        if self.can_prune_partial(pos) {
            return;
        }
        let lb = self.model.lbs[pos];
        let ub = self.model.ubs[pos];
        for val in lb..=ub {
            if self.abort != AbortReason::None {
                return;
            }
            self.assign_ord[pos] = val;
            let mut ok = true;
            for (r_idx, row) in self.model.local_rows.iter().enumerate() {
                let coeff = row.coeffs[pos];
                if !coeff.is_zero() {
                    if let Some(delta) = coeff.checked_mul_i64(val)
                        && let Some(next) = self.cur_act[r_idx].checked_add(delta)
                    {
                        self.cur_act[r_idx] = next;
                    } else {
                        self.abort = AbortReason::Unsupported;
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                self.dfs(pos + 1);
            }
            for (r_idx, row) in self.model.local_rows.iter().enumerate() {
                let coeff = row.coeffs[pos];
                if !coeff.is_zero()
                    && let Some(delta) = coeff.checked_mul_i64(val)
                    && let Some(prev) = self.cur_act[r_idx].checked_sub(delta)
                {
                    self.cur_act[r_idx] = prev;
                }
            }
            if !ok {
                return;
            }
        }
    }
}

pub(super) fn enumerate_candidate_block(
    problem: &MipProblem,
    cand: &CandidateBlock,
    eligible: &[Option<EligibleVar>],
    cfg: &BlockProjectionConfig,
    budget: Budget,
    work_used: &mut u64,
) -> BlockEnumResult {
    if cand.block_cols.is_empty() || cand.block_cols.len() > cfg.max_block_vars {
        return BlockEnumResult::Unsupported;
    }
    for &c in &cand.block_cols {
        if let Some(ev) = eligible[c]
            && ev.dom_size == 0
        {
            return BlockEnumResult::InfeasibleBlock;
        }
    }
    let Some(model) = build_enum_model(problem, cand, eligible) else {
        return BlockEnumResult::Unsupported;
    };
    let Some(band) = Rat128::new(1, 100_000) else {
        return BlockEnumResult::Unsupported;
    };
    let max_steps = cfg
        .max_domain_size
        .saturating_mul(model.d.saturating_add(2))
        .max(cfg.max_domain_size);
    let mut state = DfsState {
        model: &model,
        cfg,
        budget,
        band,
        work_used,
        terminal_nodes: 0,
        total_steps: 0,
        max_steps,
        assign_ord: vec![0i64; model.d],
        cur_act: vec![Rat128::ZERO; model.local_rows.len()],
        configs: BTreeMap::new(),
        abort: AbortReason::None,
    };
    state.dfs(0);
    crate::work::add((state.total_steps as u64).max(1));

    match state.abort {
        AbortReason::Unsupported => BlockEnumResult::Unsupported,
        AbortReason::Incomplete => {
            let partial_configs = state
                .configs
                .into_iter()
                .map(|(ext_contrib, (min_cost, _))| ProjectedConfig {
                    ext_contrib,
                    min_cost,
                })
                .collect();
            BlockEnumResult::Incomplete(IncompleteConfigPool {
                block_cols: cand.block_cols.clone(),
                partial_configs,
            })
        }
        AbortReason::None => {
            if state.configs.is_empty() {
                return BlockEnumResult::InfeasibleBlock;
            }
            let mut configs = Vec::with_capacity(state.configs.len());
            let mut witnesses = Vec::with_capacity(state.configs.len());
            for (ext_contrib, (min_cost, wit)) in state.configs {
                configs.push(ProjectedConfig {
                    ext_contrib,
                    min_cost,
                });
                witnesses.push(wit);
            }
            BlockEnumResult::Complete(CompleteBlockTable {
                block_cols: cand.block_cols.clone(),
                ext_rows: cand.ext_rows.clone(),
                configs,
                witnesses,
                local_rows: cand.local_rows.clone(),
                ext_row_coeffs: model.ext_row_coeffs_local,
            })
        }
    }
}

/// Enumerates a single explicitly given column set on `problem`.
#[must_use]
pub fn enumerate_block_complete(
    problem: &MipProblem,
    block_cols: &[usize],
    cfg: &BlockProjectionConfig,
    budget: Budget,
) -> BlockEnumResult {
    let Some(ctx) = DiscoveryContext::build(problem, cfg, budget) else {
        return BlockEnumResult::Unsupported;
    };
    let n = problem.num_vars();
    let mut cols = block_cols.to_vec();
    cols.sort_unstable();
    cols.dedup();
    if cols.is_empty() || cols.iter().any(|&c| c >= n || ctx.eligible[c].is_none()) {
        return BlockEnumResult::Unsupported;
    }
    let mut in_block = vec![false; n];
    for &c in &cols {
        in_block[c] = true;
    }
    let mut touched = Vec::new();
    for &c in &cols {
        touched.extend_from_slice(&ctx.col_rows[c]);
    }
    touched.sort_unstable();
    touched.dedup();
    let mut local_rows = Vec::new();
    let mut ext_rows = Vec::new();
    for r in touched {
        if ctx.row_bad[r] {
            return BlockEnumResult::Unsupported;
        }
        if ctx.row_cols[r].iter().all(|&c| in_block[c]) {
            local_rows.push(r);
        } else {
            ext_rows.push(r);
        }
    }
    let cand = CandidateBlock {
        block_cols: cols,
        local_rows,
        ext_rows,
    };
    let mut work_used = 0u64;
    enumerate_candidate_block(problem, &cand, &ctx.eligible, cfg, budget, &mut work_used)
}

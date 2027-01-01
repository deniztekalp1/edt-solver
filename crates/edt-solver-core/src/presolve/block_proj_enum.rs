//! Candidate integer-block discovery and exact rational DFS enumeration for block projection.

use crate::budget::Budget;
use crate::presolve::block_proj::{
    BlockEnumResult, BlockProjectionConfig, CompleteBlockTable, IncompleteConfigPool,
    ProjectedConfig,
};
use crate::problem::{MipProblem, ObjSense, RowSense, VarType};
use crate::reformulate::Rat128;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy)]
pub(super) struct EligibleVar {
    pub(super) lb: i64,
    pub(super) ub: i64,
    pub(super) dom_size: usize,
    pub(super) min_obj: Rat128,
}

#[derive(Debug, Clone)]
pub(super) struct CandidateBlock {
    pub(super) block_cols: Vec<usize>,
    pub(super) local_rows: Vec<usize>,
    pub(super) ext_rows: Vec<usize>,
}

pub(super) struct DiscoveryContext {
    pub(super) eligible: Vec<Option<EligibleVar>>,
    pub(super) row_cols: Vec<Vec<usize>>,
    pub(super) col_rows: Vec<Vec<usize>>,
    pub(super) row_bad: Vec<bool>,
}

fn quick_var_int_eligible(var: &crate::problem::Variable, max_var_domain: usize) -> bool {
    if !matches!(var.var_type, VarType::Binary | VarType::Integer)
        || !var.lb.is_finite()
        || !var.ub.is_finite()
        || !var.obj.is_finite()
    {
        return false;
    }
    let (lo, hi) = if var.var_type == VarType::Binary {
        (var.lb.max(0.0).ceil(), var.ub.min(1.0).floor())
    } else {
        (var.lb.ceil(), var.ub.floor())
    };
    lo > hi || (hi - lo) + 1.0 <= max_var_domain as f64
}

pub(super) fn passes_cheap_screen(
    problem: &MipProblem,
    cfg: &BlockProjectionConfig,
    budget: Budget,
) -> bool {
    let (n, m) = (problem.num_vars(), problem.num_rows());
    if n < 2 || m == 0 {
        crate::work::add(1);
        return false;
    }
    let mut small_int_rows = 0usize;
    let mut scanned_work = 1u64;
    for (r, row) in problem.rows.iter().enumerate() {
        if r.is_multiple_of(4096) && budget.is_time_exceeded() {
            crate::work::add(scanned_work);
            return false;
        }
        scanned_work += 1;
        if row.sense == RowSense::Free
            || row.cols.is_empty()
            || row.cols.len() != row.vals.len()
            || row.cols.len() > cfg.max_block_vars
        {
            continue;
        }
        scanned_work += row.cols.len() as u64;
        if row.cols.iter().all(|c| {
            c.as_usize() < n
                && quick_var_int_eligible(&problem.vars[c.as_usize()], cfg.max_var_domain)
        }) {
            small_int_rows += 1;
            if small_int_rows >= 2 {
                crate::work::add(scanned_work);
                return true;
            }
        }
    }
    crate::work::add(scanned_work);
    small_int_rows == 1 && m <= 4 && n <= cfg.max_block_vars
}

fn exact_var_int_bounds(var_type: VarType, lb: f64, ub: f64) -> Option<(i64, i64)> {
    if !matches!(var_type, VarType::Binary | VarType::Integer) || !lb.is_finite() || !ub.is_finite()
    {
        return None;
    }
    let mut lo = Rat128::from_f64_exact(lb)?.ceil_i64()?;
    let mut hi = Rat128::from_f64_exact(ub)?.floor_i64()?;
    if var_type == VarType::Binary {
        lo = lo.max(0);
        hi = hi.min(1);
    }
    Some((lo, hi))
}

impl DiscoveryContext {
    pub(super) fn build(
        problem: &MipProblem,
        cfg: &BlockProjectionConfig,
        budget: Budget,
    ) -> Option<Self> {
        let (n, m) = (problem.num_vars(), problem.num_rows());
        let mut eligible = vec![None; n];
        for (j, var) in problem.vars.iter().enumerate() {
            if j.is_multiple_of(4096) && budget.is_time_exceeded() {
                return None;
            }
            let Some((lb, ub)) = exact_var_int_bounds(var.var_type, var.lb, var.ub) else {
                continue;
            };
            if lb > ub {
                eligible[j] = Some(EligibleVar {
                    lb,
                    ub,
                    dom_size: 0,
                    min_obj: Rat128::ZERO,
                });
                continue;
            }
            let Ok(dom_size) = usize::try_from(i128::from(ub.checked_sub(lb)?) + 1) else {
                continue;
            };
            if dom_size > cfg.max_var_domain {
                continue;
            }
            let min_obj_f = match problem.obj_sense {
                ObjSense::Minimize => var.obj,
                ObjSense::Maximize => -var.obj,
            };
            if let Some(min_obj) = Rat128::from_f64_exact(min_obj_f) {
                eligible[j] = Some(EligibleVar {
                    lb,
                    ub,
                    dom_size,
                    min_obj,
                });
            }
        }

        let mut row_cols = vec![Vec::new(); m];
        let mut col_rows = vec![Vec::new(); n];
        let mut row_bad = vec![false; m];
        let mut col_stamp = vec![usize::MAX; n];

        for (r, row) in problem.rows.iter().enumerate() {
            if r.is_multiple_of(4096) && budget.is_time_exceeded() {
                return None;
            }
            if row.sense == RowSense::Free {
                continue;
            }
            if row.cols.len() != row.vals.len() || row.lhs.is_nan() || row.rhs.is_nan() {
                row_bad[r] = true;
                continue;
            }
            crate::work::add((row.cols.len() + 1) as u64);
            let mut cols = Vec::with_capacity(row.cols.len());
            for (&c, &a) in row.cols.iter().zip(row.vals.iter()) {
                let j = c.as_usize();
                if j >= n || !a.is_finite() || (a != 0.0 && col_stamp[j] == r) {
                    row_bad[r] = true;
                    break;
                }
                if a != 0.0 {
                    col_stamp[j] = r;
                    cols.push(j);
                }
            }
            if !row_bad[r] {
                cols.sort_unstable();
                for &j in &cols {
                    col_rows[j].push(r);
                }
                row_cols[r] = cols;
            }
        }
        Some(Self {
            eligible,
            row_cols,
            col_rows,
            row_bad,
        })
    }
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn components_from_rows(rows: &[usize], row_cols: &[Vec<usize>], n: usize) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..n).collect();
    let mut touched = vec![false; n];
    for &r in rows {
        let cols = &row_cols[r];
        if let Some(&first) = cols.first() {
            touched[first] = true;
            for &c in &cols[1..] {
                touched[c] = true;
                let (ra, rb) = (uf_find(&mut parent, first), uf_find(&mut parent, c));
                if ra != rb {
                    parent[ra.max(rb)] = ra.min(rb);
                }
            }
        }
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (j, &is_touched) in touched.iter().enumerate() {
        if is_touched {
            groups.entry(uf_find(&mut parent, j)).or_default().push(j);
        }
    }
    groups.into_values().collect()
}

type RowSigKey = (
    u8,
    Option<Rat128>,
    Option<Rat128>,
    Vec<(Rat128, bool, i64, i64, Rat128)>,
);

fn opt_rat(v: f64) -> Result<Option<Rat128>, ()> {
    if v.is_finite() {
        Rat128::from_f64_exact(v).map(Some).ok_or(())
    } else {
        Ok(None)
    }
}

fn row_signature(problem: &MipProblem, ctx: &DiscoveryContext, r: usize) -> Option<RowSigKey> {
    let row = &problem.rows[r];
    let sense_tag = match row.sense {
        RowSense::Le => 0,
        RowSense::Ge => 1,
        RowSense::Eq => 2,
        RowSense::Free => return None,
    };
    let lhs = opt_rat(row.lhs).ok()?;
    let rhs = opt_rat(row.rhs).ok()?;
    let mut terms = Vec::with_capacity(row.cols.len());
    for (&c, &a) in row.cols.iter().zip(row.vals.iter()) {
        if a == 0.0 {
            continue;
        }
        let j = c.as_usize();
        let ev = ctx.eligible[j]?;
        terms.push((
            Rat128::from_f64_exact(a)?,
            problem.vars[j].var_type == VarType::Binary,
            ev.lb,
            ev.ub,
            ev.min_obj,
        ));
    }
    terms.sort_unstable();
    Some((sense_tag, lhs, rhs, terms))
}

fn decompose_oversized_by_signature(
    problem: &MipProblem,
    ctx: &DiscoveryContext,
    comp_rows: &[usize],
    used_col: &mut [bool],
    out_blocks: &mut Vec<Vec<usize>>,
) {
    let mut buckets: BTreeMap<RowSigKey, Vec<usize>> = BTreeMap::new();
    for &r in comp_rows {
        if let Some(sig) = row_signature(problem, ctx, r) {
            buckets.entry(sig).or_default().push(r);
        }
    }
    let mut families: Vec<(usize, Vec<usize>)> = Vec::new();
    for rows in buckets.into_values() {
        if rows.len() < 2 {
            continue;
        }
        let mut local_used = Vec::new();
        let mut disjoint_rows = Vec::new();
        for r in rows {
            let cols = &ctx.row_cols[r];
            if !cols.iter().any(|&c| used_col[c] || local_used.contains(&c)) {
                local_used.extend_from_slice(cols);
                disjoint_rows.push(r);
            }
        }
        if disjoint_rows.len() >= 2 {
            families.push((
                disjoint_rows
                    .len()
                    .saturating_mul(ctx.row_cols[disjoint_rows[0]].len()),
                disjoint_rows,
            ));
        }
    }
    families.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (_, rows) in families {
        let kept: Vec<usize> = rows
            .into_iter()
            .filter(|&r| ctx.row_cols[r].iter().all(|&c| !used_col[c]))
            .collect();
        if kept.len() >= 2 {
            for r in kept {
                let cols = ctx.row_cols[r].clone();
                for &c in &cols {
                    used_col[c] = true;
                }
                out_blocks.push(cols);
            }
        }
    }
}

fn decompose_oversized_component(
    problem: &MipProblem,
    ctx: &DiscoveryContext,
    comp: &[usize],
    cand_rows: &[usize],
    max_block_vars: usize,
    used_col: &mut [bool],
    out_blocks: &mut Vec<Vec<usize>>,
) {
    let n = problem.num_vars();
    let mut in_comp = vec![false; n];
    for &c in comp {
        in_comp[c] = true;
    }
    let comp_rows: Vec<usize> = cand_rows
        .iter()
        .copied()
        .filter(|&r| ctx.row_cols[r].iter().all(|&c| in_comp[c]))
        .collect();
    if comp_rows.is_empty() {
        return;
    }
    let mut deg = vec![0usize; n];
    for &r in &comp_rows {
        for &c in &ctx.row_cols[r] {
            deg[c] += 1;
        }
    }
    let peeled_rows: Vec<usize> = comp_rows
        .iter()
        .copied()
        .filter(|&r| ctx.row_cols[r].iter().any(|&c| deg[c] == 1))
        .collect();

    if !peeled_rows.is_empty() && peeled_rows.len() < comp_rows.len() {
        for sc in components_from_rows(&peeled_rows, &ctx.row_cols, n) {
            if sc.len() <= max_block_vars {
                if sc.iter().all(|&c| !used_col[c]) {
                    for &c in &sc {
                        used_col[c] = true;
                    }
                    out_blocks.push(sc);
                }
            } else {
                let mut in_sc = vec![false; n];
                for &c in &sc {
                    in_sc[c] = true;
                }
                let sc_rows: Vec<usize> = peeled_rows
                    .iter()
                    .copied()
                    .filter(|&r| ctx.row_cols[r].iter().all(|&c| in_sc[c]))
                    .collect();
                decompose_oversized_by_signature(problem, ctx, &sc_rows, used_col, out_blocks);
            }
        }
    }
    decompose_oversized_by_signature(problem, ctx, &comp_rows, used_col, out_blocks);
}

fn build_candidate_block(
    ctx: &DiscoveryContext,
    mut block_cols: Vec<usize>,
    col_mark: &mut [u32],
    stamp: u32,
) -> Option<CandidateBlock> {
    block_cols.sort_unstable();
    block_cols.dedup();
    if block_cols.is_empty() {
        return None;
    }
    for &c in &block_cols {
        ctx.eligible.get(c).copied().flatten()?;
        col_mark[c] = stamp;
    }
    let mut touched_rows = Vec::new();
    for &c in &block_cols {
        touched_rows.extend_from_slice(&ctx.col_rows[c]);
    }
    touched_rows.sort_unstable();
    touched_rows.dedup();

    let (mut local_rows, mut ext_rows) = (Vec::new(), Vec::new());
    for r in touched_rows {
        if ctx.row_bad[r] {
            return None;
        }
        if ctx.row_cols[r].iter().all(|&c| col_mark[c] == stamp) {
            local_rows.push(r);
        } else {
            ext_rows.push(r);
        }
    }
    Some(CandidateBlock {
        block_cols,
        local_rows,
        ext_rows,
    })
}

pub(super) fn discover_candidate_blocks(
    problem: &MipProblem,
    ctx: &DiscoveryContext,
    cfg: &BlockProjectionConfig,
    budget: Budget,
) -> Vec<CandidateBlock> {
    let (n, m) = (problem.num_vars(), problem.num_rows());
    if cfg.max_block_vars == 0 || n < 2 || m == 0 || budget.is_time_exceeded() {
        return Vec::new();
    }
    let cand_rows: Vec<usize> = (0..m)
        .filter(|&r| {
            !ctx.row_bad[r]
                && !ctx.row_cols[r].is_empty()
                && ctx.row_cols[r].len() <= cfg.max_block_vars
                && ctx.row_cols[r].iter().all(|&c| ctx.eligible[c].is_some())
        })
        .collect();

    let mut used_col = vec![false; n];
    let mut raw_blocks = Vec::new();
    for comp in components_from_rows(&cand_rows, &ctx.row_cols, n) {
        if budget.is_time_exceeded() {
            return Vec::new();
        }
        if comp.len() <= cfg.max_block_vars {
            for &c in &comp {
                used_col[c] = true;
            }
            raw_blocks.push(comp);
        } else {
            decompose_oversized_component(
                problem,
                ctx,
                &comp,
                &cand_rows,
                cfg.max_block_vars,
                &mut used_col,
                &mut raw_blocks,
            );
        }
    }

    let mut col_mark = vec![0u32; n];
    let mut stamp = 0u32;
    let mut candidates = Vec::with_capacity(raw_blocks.len());
    let mut known_ext_sets = BTreeSet::new();
    for cols in raw_blocks {
        stamp = stamp.wrapping_add(1);
        if let Some(cb) = build_candidate_block(ctx, cols, &mut col_mark, stamp) {
            if !cb.ext_rows.is_empty() {
                known_ext_sets.insert(cb.ext_rows.clone());
            }
            candidates.push(cb);
        }
    }
    if !known_ext_sets.is_empty() {
        for (j, used) in used_col.iter_mut().enumerate() {
            let inc = &ctx.col_rows[j];
            if !*used
                && ctx.eligible[j].is_some()
                && !inc.is_empty()
                && inc.iter().all(|&r| !ctx.row_bad[r])
                && known_ext_sets.contains(inc)
            {
                stamp = stamp.wrapping_add(1);
                if let Some(cb) = build_candidate_block(ctx, vec![j], &mut col_mark, stamp) {
                    *used = true;
                    candidates.push(cb);
                }
            }
        }
    }
    candidates.sort_unstable_by(|a, b| a.block_cols.cmp(&b.block_cols));
    candidates
}

// ---------- Exact rational block DFS enumeration ----------

struct LocalRowRat {
    coeffs: Vec<Rat128>,
    lhs: Option<Rat128>,
    rhs: Option<Rat128>,
    suf_min: Vec<Rat128>,
    suf_max: Vec<Rat128>,
}

struct EnumModel {
    d: usize,
    order_to_local: Vec<usize>,
    lbs: Vec<i64>,
    ubs: Vec<i64>,
    objs: Vec<Rat128>,
    local_rows: Vec<LocalRowRat>,
    ext_rows: Vec<(usize, Vec<(usize, Rat128)>)>,
    ext_row_coeffs_local: Vec<(usize, Vec<(usize, Rat128)>)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AbortReason {
    None,
    Incomplete,
    Unsupported,
}

type ConfigMap = BTreeMap<Vec<(usize, Rat128)>, (Rat128, Vec<i64>)>;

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
        let lhs = opt_rat(row.lhs).ok()?;
        let rhs = opt_rat(row.rhs).ok()?;
        let mut coeffs = vec![Rat128::ZERO; d];
        for (&c, &a) in row.cols.iter().zip(row.vals.iter()) {
            if a != 0.0 {
                let ord_pos = local_to_order[*col_to_local.get(&c.as_usize())?];
                coeffs[ord_pos] = coeffs[ord_pos].checked_add(Rat128::from_f64_exact(a)?)?;
            }
        }
        let (mut suf_min, mut suf_max) = (vec![Rat128::ZERO; d + 1], vec![Rat128::ZERO; d + 1]);
        for pos in (0..d).rev() {
            let (t_lb, t_ub) = (
                coeffs[pos].checked_mul_i64(lbs[pos])?,
                coeffs[pos].checked_mul_i64(ubs[pos])?,
            );
            suf_min[pos] = suf_min[pos + 1].checked_add(t_lb.min(t_ub))?;
            suf_max[pos] = suf_max[pos + 1].checked_add(t_lb.max(t_ub))?;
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
    let mut col_to_local = BTreeMap::new();
    let mut evs = Vec::with_capacity(d);
    for (local_j, &orig_c) in cand.block_cols.iter().enumerate() {
        col_to_local.insert(orig_c, local_j);
        evs.push(eligible[orig_c]?);
    }
    for &r in &cand.local_rows {
        for (&c, &a) in problem.rows[r].cols.iter().zip(&problem.rows[r].vals) {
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
        let mut ord_terms = Vec::new();
        let mut loc_terms = Vec::new();
        for (&c, &a) in problem.rows[r].cols.iter().zip(&problem.rows[r].vals) {
            if a != 0.0
                && let Some(&lj) = col_to_local.get(&c.as_usize())
            {
                let coeff = Rat128::from_f64_exact(a)?;
                ord_terms.push((local_to_order[lj], coeff));
                loc_terms.push((lj, coeff));
            }
        }
        if !ord_terms.is_empty() {
            ord_terms.sort_unstable_by_key(|&(pos, _)| pos);
            loc_terms.sort_unstable_by_key(|&(lj, _)| lj);
            ext_rows.push((r, ord_terms));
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
                let (Some(max_pos), Some(lhs_lo)) = (
                    act.checked_add(row.suf_max[pos]),
                    lhs.checked_sub(self.band),
                ) else {
                    self.abort = AbortReason::Unsupported;
                    return true;
                };
                if max_pos <= lhs_lo {
                    self.terminal_nodes += 1;
                    return true;
                }
            }
            if let Some(rhs) = row.rhs {
                let (Some(min_pos), Some(rhs_hi)) = (
                    act.checked_add(row.suf_min[pos]),
                    rhs.checked_add(self.band),
                ) else {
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
                if lhs.checked_sub(self.band).is_none_or(|lo| act > lo) {
                    self.abort = AbortReason::Unsupported;
                }
                return;
            }
            if let Some(rhs) = row.rhs
                && act > rhs
            {
                if rhs.checked_add(self.band).is_none_or(|hi| act < hi) {
                    self.abort = AbortReason::Unsupported;
                }
                return;
            }
        }

        let Some((cost, ext_contrib)) = self.compute_leaf_signature() else {
            self.abort = AbortReason::Unsupported;
            return;
        };
        let mut witness = vec![0i64; self.model.d];
        for (ord_pos, &lj) in self.model.order_to_local.iter().enumerate() {
            witness[lj] = self.assign_ord[ord_pos];
        }
        if let Some((best_cost, best_wit)) = self.configs.get_mut(&ext_contrib) {
            if cost < *best_cost || (cost == *best_cost && witness < *best_wit) {
                *best_cost = cost;
                *best_wit = witness;
            }
        } else if self.configs.len() >= self.cfg.max_configs_per_block {
            self.abort = AbortReason::Incomplete;
        } else {
            self.configs.insert(ext_contrib, (cost, witness));
        }
    }

    fn compute_leaf_signature(&self) -> Option<(Rat128, Vec<(usize, Rat128)>)> {
        let mut cost = Rat128::ZERO;
        for pos in 0..self.model.d {
            cost = cost.checked_add(self.model.objs[pos].checked_mul_i64(self.assign_ord[pos])?)?;
        }
        let mut ext_contrib = Vec::with_capacity(self.model.ext_rows.len());
        for (row_id, terms) in &self.model.ext_rows {
            let mut acc = Rat128::ZERO;
            for &(pos, coeff) in terms {
                acc = acc.checked_add(coeff.checked_mul_i64(self.assign_ord[pos])?)?;
            }
            if !acc.is_zero() {
                ext_contrib.push((*row_id, acc));
            }
        }
        Some((cost, ext_contrib))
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
        for val in self.model.lbs[pos]..=self.model.ubs[pos] {
            if self.abort != AbortReason::None {
                return;
            }
            self.assign_ord[pos] = val;
            let mut applied = 0usize;
            for (r_idx, row) in self.model.local_rows.iter().enumerate() {
                let coeff = row.coeffs[pos];
                if !coeff.is_zero() {
                    if let Some(next) = coeff
                        .checked_mul_i64(val)
                        .and_then(|d| self.cur_act[r_idx].checked_add(d))
                    {
                        self.cur_act[r_idx] = next;
                    } else {
                        self.abort = AbortReason::Unsupported;
                        break;
                    }
                }
                applied += 1;
            }
            if applied == self.model.local_rows.len() {
                self.dfs(pos + 1);
            }
            for r_idx in 0..applied {
                let coeff = self.model.local_rows[r_idx].coeffs[pos];
                if !coeff.is_zero()
                    && let Some(prev) = coeff
                        .checked_mul_i64(val)
                        .and_then(|d| self.cur_act[r_idx].checked_sub(d))
                {
                    self.cur_act[r_idx] = prev;
                }
            }
            if applied < self.model.local_rows.len() {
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
    if cand
        .block_cols
        .iter()
        .any(|&c| eligible[c].is_some_and(|ev| ev.dom_size == 0))
    {
        return BlockEnumResult::InfeasibleBlock;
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
        AbortReason::Incomplete => BlockEnumResult::Incomplete(IncompleteConfigPool {
            block_cols: cand.block_cols.clone(),
            partial_configs: state
                .configs
                .into_iter()
                .map(|(ext_contrib, (min_cost, _))| ProjectedConfig {
                    ext_contrib,
                    min_cost,
                })
                .collect(),
        }),
        AbortReason::None => {
            if state.configs.is_empty() {
                return BlockEnumResult::InfeasibleBlock;
            }
            let (configs, witnesses) = state
                .configs
                .into_iter()
                .map(|(ext_contrib, (min_cost, wit))| {
                    (
                        ProjectedConfig {
                            ext_contrib,
                            min_cost,
                        },
                        wit,
                    )
                })
                .unzip();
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
    let mut col_mark = vec![0u32; problem.num_vars()];
    let Some(cand) = build_candidate_block(&ctx, block_cols.to_vec(), &mut col_mark, 1) else {
        return BlockEnumResult::Unsupported;
    };
    let mut work_used = 0u64;
    enumerate_candidate_block(problem, &cand, &ctx.eligible, cfg, budget, &mut work_used)
}

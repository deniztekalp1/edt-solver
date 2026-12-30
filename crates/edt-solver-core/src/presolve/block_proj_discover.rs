//! Deterministic discovery of column-disjoint candidate integer blocks.

use crate::budget::Budget;
use crate::presolve::block_proj::BlockProjectionConfig;
use crate::problem::{MipProblem, ObjSense, RowSense, VarType};
use crate::reformulate::Rat128;
use std::collections::BTreeMap;

/// Eligible variable bounds and canonical minimization cost in exact rational form.
#[derive(Debug, Clone, Copy)]
pub(super) struct EligibleVar {
    pub(super) lb: i64,
    pub(super) ub: i64,
    pub(super) dom_size: usize,
    pub(super) min_obj: Rat128,
}

/// Candidate variable block with exact local and external row partitions computed directly from `problem`.
#[derive(Debug, Clone)]
pub(super) struct CandidateBlock {
    pub(super) block_cols: Vec<usize>,
    pub(super) local_rows: Vec<usize>,
    pub(super) ext_rows: Vec<usize>,
}

/// Precomputed incidence and eligibility tables for block discovery.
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

/// Fast O(m) pre-screen rejecting models with fewer than 2 small bounded-integer rows
/// (or a single infeasible bounded-integer row) before allocating incidence tables.
pub(super) fn passes_cheap_screen(
    problem: &MipProblem,
    cfg: &BlockProjectionConfig,
    budget: Budget,
) -> bool {
    let n = problem.num_vars();
    let m = problem.num_rows();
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
    // Single small integer row can still prove direct block infeasibility on tiny problems.
    small_int_rows == 1 && m <= 4 && n <= cfg.max_block_vars
}

fn exact_var_int_bounds(var_type: VarType, lb: f64, ub: f64) -> Option<(i64, i64)> {
    if !matches!(var_type, VarType::Binary | VarType::Integer) || !lb.is_finite() || !ub.is_finite()
    {
        return None;
    }
    let lb_rat = Rat128::from_f64_exact(lb)?;
    let ub_rat = Rat128::from_f64_exact(ub)?;
    let mut lo = lb_rat.ceil_i64()?;
    let mut hi = ub_rat.floor_i64()?;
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
        let n = problem.num_vars();
        let m = problem.num_rows();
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
            let span = ub.checked_sub(lb)?;
            let dom_i128 = i128::from(span) + 1;
            let Ok(dom_size) = usize::try_from(dom_i128) else {
                continue;
            };
            if dom_size > cfg.max_var_domain {
                continue;
            }
            let min_obj_f = match problem.obj_sense {
                ObjSense::Minimize => var.obj,
                ObjSense::Maximize => -var.obj,
            };
            let Some(min_obj) = Rat128::from_f64_exact(min_obj_f) else {
                continue;
            };
            eligible[j] = Some(EligibleVar {
                lb,
                ub,
                dom_size,
                min_obj,
            });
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
                if j >= n || !a.is_finite() {
                    row_bad[r] = true;
                    break;
                }
                if a == 0.0 {
                    continue;
                }
                if col_stamp[j] == r {
                    row_bad[r] = true;
                    break;
                }
                col_stamp[j] = r;
                cols.push(j);
            }
            if row_bad[r] {
                continue;
            }
            cols.sort_unstable();
            for &j in &cols {
                col_rows[j].push(r);
            }
            row_cols[r] = cols;
        }
        Some(Self {
            eligible,
            row_cols,
            col_rows,
            row_bad,
        })
    }
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

fn components_from_rows(rows: &[usize], row_cols: &[Vec<usize>], n: usize) -> Vec<Vec<usize>> {
    let mut uf = UnionFind::new(n);
    let mut touched = vec![false; n];
    for &r in rows {
        let cols = &row_cols[r];
        if let Some(&first) = cols.first() {
            touched[first] = true;
            for &c in &cols[1..] {
                touched[c] = true;
                uf.union(first, c);
            }
        }
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (j, &is_touched) in touched.iter().enumerate() {
        if is_touched {
            groups.entry(uf.find(j)).or_default().push(j);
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

fn row_signature(problem: &MipProblem, ctx: &DiscoveryContext, r: usize) -> Option<RowSigKey> {
    let row = &problem.rows[r];
    let sense_tag = match row.sense {
        RowSense::Le => 0,
        RowSense::Ge => 1,
        RowSense::Eq => 2,
        RowSense::Free => return None,
    };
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
    let mut terms = Vec::with_capacity(row.cols.len());
    for (&c, &a) in row.cols.iter().zip(row.vals.iter()) {
        if a == 0.0 {
            continue;
        }
        let j = c.as_usize();
        let ev = ctx.eligible[j]?;
        let coeff = Rat128::from_f64_exact(a)?;
        let is_bin = problem.vars[j].var_type == VarType::Binary;
        terms.push((coeff, is_bin, ev.lb, ev.ub, ev.min_obj));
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
            if cols.iter().any(|&c| used_col[c] || local_used.contains(&c)) {
                continue;
            }
            local_used.extend_from_slice(cols);
            disjoint_rows.push(r);
        }
        if disjoint_rows.len() >= 2 {
            let width = ctx.row_cols[disjoint_rows[0]].len();
            families.push((disjoint_rows.len().saturating_mul(width), disjoint_rows));
        }
    }
    families.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (_, rows) in families {
        let mut kept = Vec::new();
        for r in rows {
            let cols = &ctx.row_cols[r];
            if cols.iter().any(|&c| used_col[c]) {
                continue;
            }
            kept.push(r);
        }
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
        let sub_comps = components_from_rows(&peeled_rows, &ctx.row_cols, n);
        for sc in sub_comps {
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
        ctx.eligible[c]?;
        col_mark[c] = stamp;
    }
    let mut touched_rows = Vec::new();
    for &c in &block_cols {
        touched_rows.extend_from_slice(&ctx.col_rows[c]);
    }
    touched_rows.sort_unstable();
    touched_rows.dedup();

    let mut local_rows = Vec::new();
    let mut ext_rows = Vec::new();
    for r in touched_rows {
        if ctx.row_bad[r] {
            return None;
        }
        let all_in_block = ctx.row_cols[r].iter().all(|&c| col_mark[c] == stamp);
        if all_in_block {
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

/// Discovers mutually column-disjoint candidate integer blocks and computes exact local/external
/// row partitions directly from `problem`.
pub(super) fn discover_candidate_blocks(
    problem: &MipProblem,
    ctx: &DiscoveryContext,
    cfg: &BlockProjectionConfig,
    budget: Budget,
) -> Vec<CandidateBlock> {
    let n = problem.num_vars();
    let m = problem.num_rows();
    if cfg.max_block_vars == 0 || n < 2 || m == 0 || budget.is_time_exceeded() {
        return Vec::new();
    }

    let mut cand_rows = Vec::new();
    for r in 0..m {
        if ctx.row_bad[r] {
            continue;
        }
        let cols = &ctx.row_cols[r];
        if !cols.is_empty()
            && cols.len() <= cfg.max_block_vars
            && cols.iter().all(|&c| ctx.eligible[c].is_some())
        {
            cand_rows.push(r);
        }
    }

    let comps = components_from_rows(&cand_rows, &ctx.row_cols, n);
    let mut used_col = vec![false; n];
    let mut raw_blocks: Vec<Vec<usize>> = Vec::new();
    for comp in comps {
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
    let mut known_ext_sets = std::collections::BTreeSet::new();
    for cols in raw_blocks {
        stamp = stamp.wrapping_add(1);
        if let Some(cb) = build_candidate_block(ctx, cols, &mut col_mark, stamp) {
            if !cb.ext_rows.is_empty() {
                known_ext_sets.insert(cb.ext_rows.clone());
            }
            candidates.push(cb);
        }
    }

    // Include eligible singleton variables whose exact incident row set matches an existing
    // block's external row set (enables heterogeneous families mixing 1-var and multi-var blocks).
    if !known_ext_sets.is_empty() {
        for j in 0..n {
            if used_col[j] || ctx.eligible[j].is_none() {
                continue;
            }
            let inc = &ctx.col_rows[j];
            if !inc.is_empty()
                && inc.iter().all(|&r| !ctx.row_bad[r])
                && known_ext_sets.contains(inc)
            {
                stamp = stamp.wrapping_add(1);
                if let Some(cb) = build_candidate_block(ctx, vec![j], &mut col_mark, stamp) {
                    used_col[j] = true;
                    candidates.push(cb);
                }
            }
        }
    }

    candidates.sort_unstable_by(|a, b| a.block_cols.cmp(&b.block_cols));
    candidates
}

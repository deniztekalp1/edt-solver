//! Structural detection and exact canonicalization of identical bounded integer blocks.

use crate::budget::Budget;
use crate::problem::{ConstraintRow, MipProblem, RowSense, VarType, Variable};
use crate::reformulate::pattern_enum::{MAX_COEFF_ABS, f64_key};
use std::collections::{BTreeMap, BTreeSet};

pub(super) const MIN_BLOCKS_PER_FAMILY: usize = 4;
const MIN_LOCAL_ROW_NNZ: usize = 2;
const MAX_LOCAL_ROW_NNZ: usize = 12;
const MAX_LOCAL_ROWS_PER_BLOCK: usize = 4;
const MAX_COMPANION_BLOCKS: usize = 8_192;
const MAX_COMPANION_VISITS: usize = 40_000;
const MAX_LOCAL_VARS_PER_BLOCK: usize = 12;
const MAX_VAR_DOMAIN_WIDTH: i64 = 64;
const MAX_INT_BOUND_ABS: f64 = 1e9;
const BOUND_INT_TOL: f64 = 1e-9;

pub(super) struct NormRow {
    pub(super) orig_idx: usize,
    pub(super) sense: RowSense,
    pub(super) lhs: f64,
    pub(super) rhs: f64,
    pub(super) terms: Vec<(usize, f64)>,
    pub(super) valid_numeric: bool,
}

type RowSig = (u64, u64, Vec<(u64, i64, i64, u64, usize)>);

pub(super) struct MatrixView {
    pub(super) rows: Vec<NormRow>,
    pub(super) col_rows: Vec<Vec<(usize, f64)>>,
    pub(super) var_int_bounds: Vec<Option<(i64, i64)>>,
    pub(super) row_sig_id: Vec<Option<usize>>,
    pub(super) sig_groups: Vec<Vec<usize>>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ExtVarSig {
    lb_i: i64,
    ub_i: i64,
    obj_bits: u64,
    ext_incidences: Vec<(usize, u64)>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct CanonLocalRow {
    lhs_bits: u64,
    rhs_bits: u64,
    terms: Vec<(usize, u64)>,
}

pub(super) type BlockKey = (Vec<ExtVarSig>, Vec<CanonLocalRow>);

pub(super) struct CanonBlock {
    pub(super) vars: Vec<usize>,
    pub(super) local_rows: Vec<usize>,
}

impl MatrixView {
    pub(super) fn build(problem: &MipProblem) -> Self {
        let n_vars = problem.num_vars();
        let mut rows = Vec::new();
        let mut col_rows = vec![Vec::new(); n_vars];
        let mut tainted_var = vec![false; n_vars];

        for (orig_idx, row) in problem.rows.iter().enumerate() {
            if row.sense == RowSense::Free || (!row.lhs.is_finite() && !row.rhs.is_finite()) {
                continue;
            }
            let (terms, valid_numeric) = normalize_row_terms(row, n_vars, &mut tainted_var);
            let active_idx = rows.len();
            for &(col, coeff) in &terms {
                col_rows[col].push((active_idx, coeff));
            }
            rows.push(NormRow {
                orig_idx,
                sense: row.sense,
                lhs: row.lhs,
                rhs: row.rhs,
                terms,
                valid_numeric,
            });
        }

        let var_int_bounds = problem
            .vars
            .iter()
            .enumerate()
            .map(|(j, v)| (!tainted_var[j]).then(|| bounded_int_domain(v)).flatten())
            .collect::<Vec<_>>();
        let (row_sig_id, sig_groups) =
            group_candidate_local_rows(problem, &rows, &col_rows, &var_int_bounds);

        Self {
            rows,
            col_rows,
            var_int_bounds,
            row_sig_id,
            sig_groups,
        }
    }
}

fn normalize_row_terms(
    row: &ConstraintRow,
    n_vars: usize,
    tainted_var: &mut [bool],
) -> (Vec<(usize, f64)>, bool) {
    let mut valid_numeric = !row.lhs.is_nan() && !row.rhs.is_nan();
    let mut acc: BTreeMap<usize, f64> = BTreeMap::new();
    for (&c, &a) in row.cols.iter().zip(row.vals.iter()) {
        let col = c.as_usize();
        if col >= n_vars || !a.is_finite() {
            valid_numeric = false;
            if col < n_vars {
                tainted_var[col] = true;
            }
            continue;
        }
        if a != 0.0 {
            *acc.entry(col).or_insert(0.0) += a;
        }
    }
    let mut terms = Vec::with_capacity(acc.len());
    for (col, coeff) in acc {
        if !coeff.is_finite() {
            valid_numeric = false;
            tainted_var[col] = true;
        } else if coeff != 0.0 {
            terms.push((col, coeff));
        }
    }
    if !valid_numeric {
        for &(col, _) in &terms {
            tainted_var[col] = true;
        }
    }
    (terms, valid_numeric)
}

fn bounded_int_domain(var: &Variable) -> Option<(i64, i64)> {
    if !matches!(var.var_type, VarType::Binary | VarType::Integer)
        || !var.lb.is_finite()
        || !var.ub.is_finite()
        || !var.obj.is_finite()
        || var.obj.abs() > MAX_COEFF_ABS
        || var.lb > var.ub + BOUND_INT_TOL
    {
        return None;
    }
    let lb_r = var.lb.round();
    let ub_r = var.ub.round();
    if (var.lb - lb_r).abs() > BOUND_INT_TOL
        || (var.ub - ub_r).abs() > BOUND_INT_TOL
        || lb_r.abs() > MAX_INT_BOUND_ABS
        || ub_r.abs() > MAX_INT_BOUND_ABS
    {
        return None;
    }
    let (lb_i, ub_i) = (lb_r as i64, ub_r as i64);
    let width = ub_i.checked_sub(lb_i)?;
    (0..=MAX_VAR_DOMAIN_WIDTH)
        .contains(&width)
        .then_some((lb_i, ub_i))
}

fn group_candidate_local_rows(
    problem: &MipProblem,
    rows: &[NormRow],
    col_rows: &[Vec<(usize, f64)>],
    var_int_bounds: &[Option<(i64, i64)>],
) -> (Vec<Option<usize>>, Vec<Vec<usize>>) {
    let mut sig_map: BTreeMap<RowSig, usize> = BTreeMap::new();
    let mut sig_groups: Vec<Vec<usize>> = Vec::new();
    let mut row_sig_id = vec![None; rows.len()];

    for (r_idx, row) in rows.iter().enumerate() {
        if !row.valid_numeric
            || !(MIN_LOCAL_ROW_NNZ..=MAX_LOCAL_ROW_NNZ).contains(&row.terms.len())
            || (row.lhs.is_finite() && row.lhs.abs() > MAX_COEFF_ABS)
            || (row.rhs.is_finite() && row.rhs.abs() > MAX_COEFF_ABS)
        {
            continue;
        }
        let mut terms_sig = Vec::with_capacity(row.terms.len());
        let mut all_ok = true;
        for &(col, a) in &row.terms {
            let Some((lb_i, ub_i)) = var_int_bounds[col] else {
                all_ok = false;
                break;
            };
            if a.abs() > MAX_COEFF_ABS {
                all_ok = false;
                break;
            }
            terms_sig.push((
                f64_key(a),
                lb_i,
                ub_i,
                f64_key(problem.vars[col].obj),
                col_rows[col].len(),
            ));
        }
        if !all_ok {
            continue;
        }
        terms_sig.sort_unstable();
        let sig = (f64_key(row.lhs), f64_key(row.rhs), terms_sig);
        let id = *sig_map.entry(sig).or_insert_with(|| {
            let next = sig_groups.len();
            sig_groups.push(Vec::new());
            next
        });
        row_sig_id[r_idx] = Some(id);
        sig_groups[id].push(r_idx);
    }

    (row_sig_id, sig_groups)
}

/// Builds pairwise variable-disjoint candidate blocks from one seed `RowSig` group,
/// absorbing any compatible companion local row groups (up to 4 local rows / 12 vars per block).
pub(super) fn assemble_seed_blocks(
    view: &MatrixView,
    seed_rows: &[usize],
    claimed_vars: &[bool],
    claimed_rows: &[bool],
    budget: Budget,
) -> Vec<(Vec<usize>, Vec<usize>)> {
    if budget.is_time_exceeded() {
        return Vec::new();
    }
    let active_seed: Vec<usize> = seed_rows
        .iter()
        .copied()
        .filter(|&r| !claimed_rows[r] && view.rows[r].terms.iter().all(|&(v, _)| !claimed_vars[v]))
        .collect();
    if active_seed.len() < MIN_BLOCKS_PER_FAMILY {
        return Vec::new();
    }

    let mut var_to_seed: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (pos, &r) in active_seed.iter().enumerate() {
        for &(v, _) in &view.rows[r].terms {
            var_to_seed.entry(v).or_default().push(pos);
        }
    }
    let mut visited = vec![false; active_seed.len()];
    let mut blocks: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    let mut var_to_block: BTreeMap<usize, usize> = BTreeMap::new();

    for start in 0..active_seed.len() {
        if visited[start] {
            continue;
        }
        let mut stack = vec![start];
        visited[start] = true;
        let mut comp_rows = Vec::new();
        let mut comp_vars = BTreeSet::new();
        while let Some(pos) = stack.pop() {
            let r = active_seed[pos];
            comp_rows.push(r);
            for &(v, _) in &view.rows[r].terms {
                if comp_vars.insert(v)
                    && let Some(nbrs) = var_to_seed.get(&v)
                {
                    for &np in nbrs {
                        if !visited[np] {
                            visited[np] = true;
                            stack.push(np);
                        }
                    }
                }
            }
        }
        if (1..=MAX_LOCAL_ROWS_PER_BLOCK).contains(&comp_rows.len())
            && (MIN_LOCAL_ROW_NNZ..=MAX_LOCAL_VARS_PER_BLOCK).contains(&comp_vars.len())
        {
            let b_idx = blocks.len();
            let vars_vec: Vec<usize> = comp_vars.into_iter().collect();
            for &v in &vars_vec {
                var_to_block.insert(v, b_idx);
            }
            blocks.push((comp_rows, vars_vec));
        }
    }
    if blocks.len() < MIN_BLOCKS_PER_FAMILY {
        return Vec::new();
    }

    absorb_companion_rows(
        view,
        &mut blocks,
        &mut var_to_block,
        claimed_vars,
        claimed_rows,
        budget,
    );
    blocks
}

fn absorb_companion_rows(
    view: &MatrixView,
    blocks: &mut [(Vec<usize>, Vec<usize>)],
    var_to_block: &mut BTreeMap<usize, usize>,
    claimed_vars: &[bool],
    claimed_rows: &[bool],
    budget: Budget,
) {
    if blocks.len() > MAX_COMPANION_BLOCKS || budget.is_time_exceeded() {
        return;
    }
    let mut in_blocks: BTreeSet<usize> =
        blocks.iter().flat_map(|(r, _)| r.iter().copied()).collect();
    let mut visits = 0usize;

    for _ in 0..(MAX_LOCAL_ROWS_PER_BLOCK - 1) {
        if budget.is_time_exceeded() {
            return;
        }
        let mut by_sig: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for &v in var_to_block.keys() {
            for &(r, _) in &view.col_rows[v] {
                visits += 1;
                if visits > MAX_COMPANION_VISITS
                    || (visits.trailing_zeros() >= 10 && budget.is_time_exceeded())
                {
                    return;
                }
                if !claimed_rows[r]
                    && !in_blocks.contains(&r)
                    && let Some(sig_id) = view.row_sig_id[r]
                {
                    by_sig.entry(sig_id).or_default().insert(r);
                }
            }
        }
        let mut absorbed = false;
        for (_, cand_rows) in by_sig {
            if let Some(assignments) =
                check_companion_group(view, &cand_rows, blocks, var_to_block, claimed_vars)
            {
                for (r, b_idx) in assignments {
                    in_blocks.insert(r);
                    blocks[b_idx].0.push(r);
                    for &(v, _) in &view.rows[r].terms {
                        if let std::collections::btree_map::Entry::Vacant(e) = var_to_block.entry(v)
                        {
                            e.insert(b_idx);
                            blocks[b_idx].1.push(v);
                        }
                    }
                }
                absorbed = true;
                break;
            }
        }
        if !absorbed {
            break;
        }
    }
}

fn check_companion_group(
    view: &MatrixView,
    cand_rows: &BTreeSet<usize>,
    blocks: &[(Vec<usize>, Vec<usize>)],
    var_to_block: &BTreeMap<usize, usize>,
    claimed_vars: &[bool],
) -> Option<Vec<(usize, usize)>> {
    let mut assignments = Vec::with_capacity(cand_rows.len());
    let mut extra_rows: BTreeMap<usize, usize> = BTreeMap::new();
    let mut extra_vars: BTreeMap<usize, usize> = BTreeMap::new();
    let mut new_var_owner: BTreeMap<usize, usize> = BTreeMap::new();

    for &r in cand_rows {
        let mut target_block: Option<usize> = None;
        for &(v, _) in &view.rows[r].terms {
            if claimed_vars[v] {
                return None;
            }
            if let Some(&b) = var_to_block.get(&v) {
                match target_block {
                    None => target_block = Some(b),
                    Some(prev) if prev != b => return None,
                    Some(_) => {}
                }
            }
        }
        let b_idx = target_block?;
        if blocks[b_idx].0.len() + *extra_rows.get(&b_idx).unwrap_or(&0) + 1
            > MAX_LOCAL_ROWS_PER_BLOCK
        {
            return None;
        }
        *extra_rows.entry(b_idx).or_insert(0) += 1;

        for &(v, _) in &view.rows[r].terms {
            if !var_to_block.contains_key(&v) {
                if let Some(&owner) = new_var_owner.get(&v) {
                    if owner != b_idx {
                        return None;
                    }
                } else {
                    new_var_owner.insert(v, b_idx);
                    if blocks[b_idx].1.len() + *extra_vars.get(&b_idx).unwrap_or(&0) + 1
                        > MAX_LOCAL_VARS_PER_BLOCK
                    {
                        return None;
                    }
                    *extra_vars.entry(b_idx).or_insert(0) += 1;
                }
            }
        }
        assignments.push((r, b_idx));
    }

    Some(assignments)
}

type LocalRefineKey = (u64, u64, usize, u64);

/// Canonicalizes a block's variables and local constraints for bit-exact identical-block grouping.
pub(super) fn canonicalize_block(
    problem: &MipProblem,
    view: &MatrixView,
    block_rows: &[usize],
    block_vars: &[usize],
) -> (BlockKey, CanonBlock) {
    let local_set: BTreeSet<usize> = block_rows.iter().copied().collect();
    let mut var_entries: Vec<(ExtVarSig, Vec<LocalRefineKey>, usize)> =
        Vec::with_capacity(block_vars.len());

    for &v in block_vars {
        let (lb_i, ub_i) = view.var_int_bounds[v].unwrap_or((0, 0));
        let mut ext_incidences = Vec::new();
        let mut local_refine = Vec::new();
        for &(r, a) in &view.col_rows[v] {
            if local_set.contains(&r) {
                let nr = &view.rows[r];
                local_refine.push((f64_key(nr.lhs), f64_key(nr.rhs), nr.terms.len(), f64_key(a)));
            } else {
                ext_incidences.push((r, f64_key(a)));
            }
        }
        local_refine.sort_unstable();
        var_entries.push((
            ExtVarSig {
                lb_i,
                ub_i,
                obj_bits: f64_key(problem.vars[v].obj),
                ext_incidences,
            },
            local_refine,
            v,
        ));
    }
    var_entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut pos_map: BTreeMap<usize, usize> = BTreeMap::new();
    let mut ext_sigs = Vec::with_capacity(var_entries.len());
    let mut ordered_vars = Vec::with_capacity(var_entries.len());
    for (pos, (sig, _, v)) in var_entries.into_iter().enumerate() {
        pos_map.insert(v, pos);
        ext_sigs.push(sig);
        ordered_vars.push(v);
    }

    let mut canon_rows: Vec<CanonLocalRow> = block_rows
        .iter()
        .map(|&r| {
            let nr = &view.rows[r];
            let mut terms: Vec<(usize, u64)> = nr
                .terms
                .iter()
                .filter_map(|&(v, a)| pos_map.get(&v).map(|&p| (p, f64_key(a))))
                .collect();
            terms.sort_unstable();
            CanonLocalRow {
                lhs_bits: f64_key(nr.lhs),
                rhs_bits: f64_key(nr.rhs),
                terms,
            }
        })
        .collect();
    canon_rows.sort_unstable();

    let mut sorted_rows = block_rows.to_vec();
    sorted_rows.sort_unstable();
    (
        (ext_sigs, canon_rows),
        CanonBlock {
            vars: ordered_vars,
            local_rows: sorted_rows,
        },
    )
}

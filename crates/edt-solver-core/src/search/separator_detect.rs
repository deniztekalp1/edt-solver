use crate::budget::Budget;
use crate::problem::{ConstraintRow, MipProblem, RowSense, VarType, Variable};
use crate::reformulate::lattice::to_min_val;
use crate::reformulate::rational::Rat128;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

const MAX_COLORS: usize = 64;
const MAX_CLIQUE_ROW_LEN: usize = 64;
const MAX_DETECT_VERTS: usize = 100_000;
const MAX_DETECT_EDGES: usize = 1_000_000;
const ONE_BITS: u64 = 1.0_f64.to_bits();
const NEG_ONE_BITS: u64 = (-1.0_f64).to_bits();

#[derive(Debug, Clone)]
pub struct ColoringModel {
    pub num_colors: usize,
    pub color_cols: Vec<usize>,
    pub color_cost: Rat128,
    pub num_verts: usize,
    pub x_cols: Vec<Vec<usize>>,
    pub choice_rows: Vec<usize>,
    pub act_rows: Vec<Vec<usize>>,
    pub adj: Vec<Vec<usize>>,
    pub edge_witnesses: Vec<((u32, u32), Vec<usize>)>,
    pub max_raw_clique: usize,
    pub rest_default_vals: Vec<(usize, f64)>,
}

impl ColoringModel {
    #[must_use]
    pub fn find_edge_witnesses(&self, u: usize, v: usize) -> Option<&[usize]> {
        let key = (u.min(v) as u32, u.max(v) as u32);
        self.edge_witnesses
            .binary_search_by_key(&key, |&(e, _)| e)
            .ok()
            .map(|idx| self.edge_witnesses[idx].1.as_slice())
    }
}

#[derive(Debug, Clone)]
pub struct CertVertex {
    pub x_cols: Vec<usize>,
    pub choice_row: usize,
    pub act_rows: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct CertEdge {
    pub u: usize,
    pub v: usize,
    pub conflict_rows: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct NonKColorableCert {
    pub num_colors: usize,
    pub color_cols: Vec<usize>,
    pub color_cost: Rat128,
    pub k: usize,
    pub sub_verts: Vec<CertVertex>,
    pub sub_edges: Vec<CertEdge>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifiedColorBound {
    Infeasible,
    LowerBound {
        min_colors: usize,
        exact_min_bound: Rat128,
    },
}

#[inline]
fn is_one(v: f64) -> bool {
    v.to_bits() == ONE_BITS
}
#[inline]
fn is_neg_one(v: f64) -> bool {
    v.to_bits() == NEG_ONE_BITS
}
#[inline]
fn is_bin_01(v: &Variable) -> bool {
    v.var_type == VarType::Binary && v.lb == 0.0 && is_one(v.ub)
}

#[inline]
fn norm_le(row: &ConstraintRow) -> Option<(f64, f64)> {
    match row.sense {
        RowSense::Le if row.rhs.is_finite() => Some((1.0, row.rhs)),
        RowSense::Ge if row.lhs.is_finite() => Some((-1.0, -row.lhs)),
        RowSense::Le | RowSense::Ge | RowSense::Eq | RowSense::Free => None,
    }
}

#[inline]
fn choice_sign(row: &ConstraintRow, eq_only: bool) -> Option<f64> {
    match row.sense {
        RowSense::Eq if is_one(row.lhs) && is_one(row.rhs) => Some(1.0),
        RowSense::Ge if !eq_only && is_one(row.lhs) => Some(1.0),
        RowSense::Le if !eq_only && is_neg_one(row.rhs) => Some(-1.0),
        RowSense::Eq | RowSense::Ge | RowSense::Le | RowSense::Free => None,
    }
}

#[must_use]
pub fn passes_cheap_screen(reduced: &MipProblem, budget: Budget) -> bool {
    let (n, m) = (reduced.num_vars(), reduced.num_rows());
    if n < 6 || m < 4 || !reduced.obj_offset.is_finite() {
        return false;
    }
    let (mut pos_bin, mut any_nz) = (0usize, false);
    for (idx, var) in reduced.vars.iter().enumerate() {
        if idx.is_multiple_of(256) {
            crate::work::add(256.min((n - idx) as u64));
            if budget.is_stopped() {
                return false;
            }
        }
        any_nz |= var.obj != 0.0;
        pos_bin += usize::from(is_bin_01(var) && to_min_val(reduced.obj_sense, var.obj) > 0.0);
        if pos_bin >= 2 {
            break;
        }
    }
    if pos_bin < 2 && any_nz {
        return false;
    }
    let (mut cat_rows, mut conflict_rows) = (0usize, 0usize);
    for (r_idx, row) in reduced.rows.iter().enumerate() {
        if r_idx.is_multiple_of(128) {
            crate::work::add(128.min((m - r_idx) as u64));
            if budget.is_stopped() {
                return false;
            }
        }
        let len = row.cols.len();
        if cat_rows < 3
            && (2..=MAX_COLORS).contains(&len)
            && len == row.vals.len()
            && choice_sign(row, false).is_some_and(|s| {
                row.cols.iter().zip(&row.vals).all(|(&c, &v)| {
                    c.as_usize() < n
                        && is_one(s * v)
                        && is_bin_01(&reduced.vars[c.as_usize()])
                        && reduced.vars[c.as_usize()].obj == 0.0
                })
            })
        {
            cat_rows += 1;
        } else if conflict_rows < 1
            && len == row.vals.len()
            && (2..=MAX_CLIQUE_ROW_LEN + 1).contains(&len)
            && norm_le(row).is_some_and(|(sign, rhs)| {
                let is_z = rhs == 0.0;
                ((is_z && len >= 3) || (!is_z && is_one(rhs) && len <= MAX_CLIQUE_ROW_LEN))
                    && row
                        .cols
                        .iter()
                        .zip(&row.vals)
                        .try_fold((0usize, 0usize), |(neg, pos), (&c, &rv)| {
                            let v = reduced.vars.get(c.as_usize())?;
                            let a = sign * rv;
                            if is_z && is_neg_one(a) && is_bin_01(v) {
                                Some((neg + 1, pos))
                            } else if is_one(a) && is_bin_01(v) {
                                Some((neg, pos + 1))
                            } else {
                                (a > 0.0 && v.lb >= 0.0).then_some((neg, pos))
                            }
                        })
                        .is_some_and(|(neg, pos)| pos >= 2 && (!is_z || neg == 1))
            })
        {
            conflict_rows += 1;
        }
        if cat_rows >= 3 && conflict_rows >= 1 {
            return true;
        }
    }
    false
}

fn scan_choice_rows(
    reduced: &MipProblem,
    len_range: (usize, usize),
    require_zero_obj: bool,
    blocked: &mut [bool],
    seen: &mut [usize],
    stamp: &mut usize,
    budget: Budget,
) -> Option<Vec<(usize, Vec<usize>)>> {
    let mut out = Vec::new();
    for eq_only in [true, false] {
        for (r_idx, row) in reduced.rows.iter().enumerate() {
            if r_idx.is_multiple_of(128) && budget.is_stopped() {
                return None;
            }
            let len = row.cols.len();
            let Some(sign) = ((len_range.0..=len_range.1).contains(&len) && len == row.vals.len())
                .then(|| choice_sign(row, eq_only))
                .flatten()
            else {
                continue;
            };
            *stamp += 1;
            let cur_stamp = *stamp;
            let cols: Option<Vec<usize>> = row
                .cols
                .iter()
                .zip(&row.vals)
                .map(|(&c, &rv)| {
                    let idx = c.as_usize();
                    let ok = idx < reduced.vars.len()
                        && seen[idx] != cur_stamp
                        && !blocked[idx]
                        && is_one(sign * rv)
                        && is_bin_01(&reduced.vars[idx])
                        && (!require_zero_obj || reduced.vars[idx].obj == 0.0);
                    ok.then(|| {
                        seen[idx] = cur_stamp;
                        idx
                    })
                })
                .collect();
            if let Some(cols) = cols {
                for &col in &cols {
                    blocked[col] = true;
                }
                out.push((r_idx, cols));
            }
        }
    }
    Some(out)
}

struct ExtractedVertices {
    x_cols: Vec<Vec<usize>>,
    choice_rows: Vec<usize>,
    act_rows: Vec<Vec<usize>>,
    col_to_vk: Vec<Option<(u32, u16)>>,
}

fn build_vertices(
    num_vars: usize,
    k_colors: usize,
    cand_choices: Vec<(usize, Vec<usize>)>,
    col_slot: &[u16],
    col_act_row: Option<&[usize]>,
) -> Option<ExtractedVertices> {
    let (mut x_cols, mut choice_rows, mut act_rows, mut col_to_vk) =
        (Vec::new(), Vec::new(), Vec::new(), vec![None; num_vars]);
    for (r_idx, cols) in cand_choices {
        if x_cols.len() >= MAX_DETECT_VERTS {
            break;
        }
        let mut slot_cols = vec![usize::MAX; k_colors];
        let mut slot_acts = if col_act_row.is_some() {
            vec![usize::MAX; k_colors]
        } else {
            Vec::new()
        };
        if cols.iter().all(|&col| {
            let slot = usize::from(col_slot[col]);
            let ok = slot < k_colors && slot_cols[slot] == usize::MAX;
            if ok {
                slot_cols[slot] = col;
                if let Some(acts) = col_act_row {
                    slot_acts[slot] = acts[col];
                }
            }
            ok
        }) {
            let v_id = x_cols.len() as u32;
            for (slot, &col) in slot_cols.iter().enumerate() {
                col_to_vk[col] = Some((v_id, slot as u16));
            }
            x_cols.push(slot_cols);
            choice_rows.push(r_idx);
            if col_act_row.is_some() {
                act_rows.push(slot_acts);
            }
        }
    }
    (x_cols.len() >= 3).then_some(ExtractedVertices {
        x_cols,
        choice_rows,
        act_rows,
        col_to_vk,
    })
}

fn push_clique_edges(
    k_colors: usize,
    slot: u16,
    r_idx: usize,
    mut clique: Vec<u32>,
    raw_edges: &mut Vec<(u32, u32, u16, usize)>,
    cand_cliques: &mut Vec<Vec<u32>>,
) -> bool {
    clique.sort_unstable();
    clique.dedup();
    if !(2..=MAX_CLIQUE_ROW_LEN).contains(&clique.len()) {
        return true;
    }
    let pairs = clique.len() * (clique.len() - 1) / 2;
    if raw_edges.len().saturating_add(pairs) > MAX_DETECT_EDGES.saturating_mul(k_colors) {
        return false;
    }
    for a in 0..clique.len() {
        for b in (a + 1)..clique.len() {
            raw_edges.push((clique[a], clique[b], slot, r_idx));
        }
    }
    if clique.len() >= 3 && slot == 0 {
        cand_cliques.push(clique);
    }
    true
}

fn finalize_coloring_model(
    reduced: &MipProblem,
    color_cols: Vec<usize>,
    color_cost: Rat128,
    k_colors: usize,
    verts: ExtractedVertices,
    mut raw_edges: Vec<(u32, u32, u16, usize)>,
    cand_cliques: &[Vec<u32>],
) -> Option<ColoringModel> {
    let num_verts = verts.x_cols.len();
    raw_edges.sort_unstable();
    let (mut adj, mut edge_witnesses, mut run_start) =
        (vec![Vec::new(); num_verts], Vec::new(), 0usize);
    while run_start < raw_edges.len() {
        let (u, v, _, _) = raw_edges[run_start];
        let (mut run_end, mut per_color, mut covered) =
            (run_start, vec![usize::MAX; k_colors], 0usize);
        while run_end < raw_edges.len() && raw_edges[run_end].0 == u && raw_edges[run_end].1 == v {
            let slot = usize::from(raw_edges[run_end].2);
            if per_color[slot] == usize::MAX {
                per_color[slot] = raw_edges[run_end].3;
                covered += 1;
            }
            run_end += 1;
        }
        if covered == k_colors {
            adj[u as usize].push(v as usize);
            adj[v as usize].push(u as usize);
            edge_witnesses.push(((u, v), per_color));
        }
        run_start = run_end;
    }
    (!edge_witnesses.is_empty()).then_some(())?;
    for nbrs in &mut adj {
        nbrs.sort_unstable();
    }
    let max_raw_clique = cand_cliques
        .iter()
        .filter(|cl| {
            (0..cl.len()).all(|a| {
                ((a + 1)..cl.len()).all(|b| {
                    edge_witnesses
                        .binary_search_by_key(&(cl[a], cl[b]), |&(e, _)| e)
                        .is_ok()
                })
            })
        })
        .map(Vec::len)
        .max()
        .unwrap_or(2)
        .max(2);

    let mut is_color = vec![false; reduced.num_vars()];
    for &c in &color_cols {
        is_color[c] = true;
    }
    let rest_default_vals = reduced
        .vars
        .iter()
        .enumerate()
        .filter(|&(i, _)| !is_color[i] && verts.col_to_vk[i].is_none())
        .map(|(i, var)| {
            let c = to_min_val(reduced.obj_sense, var.obj);
            let val = if c >= 0.0 && var.lb.is_finite() {
                var.lb
            } else if c < 0.0 && var.ub.is_finite() {
                var.ub
            } else {
                0.0_f64.clamp(var.lb, var.ub)
            };
            (i, val)
        })
        .collect();
    Some(ColoringModel {
        num_colors: k_colors,
        color_cols,
        color_cost,
        num_verts,
        x_cols: verts.x_cols,
        choice_rows: verts.choice_rows,
        act_rows: verts.act_rows,
        adj,
        edge_witnesses,
        max_raw_clique,
        rest_default_vals,
    })
}

fn parse_conflict_row(
    reduced: &MipProblem,
    row: &ConstraintRow,
    want_zero_rhs: Option<bool>,
    seen: &mut [usize],
    stamp: &mut usize,
) -> Option<(Option<usize>, Vec<usize>)> {
    let max_len = MAX_CLIQUE_ROW_LEN + usize::from(want_zero_rhs != Some(false));
    let (sign, rhs) = ((2..=max_len).contains(&row.cols.len()) && row.cols.len() == row.vals.len())
        .then(|| norm_le(row))
        .flatten()?;
    let is_zero = rhs == 0.0;
    if want_zero_rhs.is_some_and(|w| w != is_zero) || (!is_zero && !is_one(rhs)) {
        return None;
    }
    *stamp += 1;
    let cur = *stamp;
    let num_vars = reduced.num_vars();
    let (act, pos) = row.cols.iter().zip(&row.vals).try_fold(
        (None, Vec::new()),
        |(mut act, mut pos), (&c, &rv)| {
            let idx = c.as_usize();
            (idx < num_vars && seen[idx] != cur).then_some(())?;
            seen[idx] = cur;
            let v = sign * rv;
            if is_zero && is_neg_one(v) {
                (act.replace(idx).is_none() && is_bin_01(&reduced.vars[idx])).then_some((act, pos))
            } else if is_one(v) && is_bin_01(&reduced.vars[idx]) {
                pos.push(idx);
                Some((act, pos))
            } else {
                (v > 0.0 && reduced.vars[idx].lb >= 0.0).then_some((act, pos))
            }
        },
    )?;
    ((!is_zero || act.is_some()) && !pos.is_empty()).then_some((act, pos))
}

type RawEdgeList = Vec<(u32, u32, u16, usize)>;
type ActRec = (usize, usize, Vec<usize>);

fn push_row_cliques_by_slot(
    k_colors: usize,
    r_idx: usize,
    cols: &[usize],
    col_to_vk: &[Option<(u32, u16)>],
    raw_edges: &mut RawEdgeList,
    cand_cliques: &mut Vec<Vec<u32>>,
) -> bool {
    let mut by_slot: BTreeMap<u16, Vec<u32>> = BTreeMap::new();
    for &c in cols {
        if let Some((v, s)) = col_to_vk[c] {
            by_slot.entry(s).or_default().push(v);
        }
    }
    by_slot
        .into_iter()
        .all(|(slot, cl)| push_clique_edges(k_colors, slot, r_idx, cl, raw_edges, cand_cliques))
}

fn propagate_fixed_k_slots(
    num_vars: usize,
    k_colors: usize,
    cand_choices: &[(usize, Vec<usize>)],
    var_to_cand: &[Option<usize>],
    le1_rows: &[(usize, Vec<usize>)],
    col_to_le1: &[Vec<usize>],
) -> Vec<u16> {
    let (mut col_slot, mut queue) = (vec![u16::MAX; num_vars], VecDeque::new());
    for (_, cols) in cand_choices {
        if cols.iter().any(|&c| col_slot[c] != u16::MAX) {
            continue;
        }
        for (slot, &c) in cols.iter().enumerate() {
            col_slot[c] = slot as u16;
            queue.push_back(c);
        }
        while let Some(c) = queue.pop_front() {
            let slot = col_slot[c];
            if slot >= k_colors as u16 {
                continue;
            }
            for &li in &col_to_le1[c] {
                for &o in le1_rows[li]
                    .1
                    .iter()
                    .filter(|&&o| o != c && var_to_cand[o] != var_to_cand[c])
                {
                    if col_slot[o] == u16::MAX {
                        col_slot[o] = slot;
                        queue.push_back(o);
                    } else if col_slot[o] != slot {
                        col_slot[o] = u16::MAX - 1;
                    }
                }
            }
        }
    }
    col_slot
}

fn extract_fixed_k_coloring_model(reduced: &MipProblem, budget: Budget) -> Option<ColoringModel> {
    let num_vars = reduced.num_vars();
    let (mut seen, mut stamp, mut claimed) =
        (vec![0usize; num_vars], 0usize, vec![false; num_vars]);
    let all_choices = scan_choice_rows(
        reduced,
        (2, MAX_COLORS),
        false,
        &mut claimed,
        &mut seen,
        &mut stamp,
        budget,
    )?;
    let mut by_len: BTreeMap<usize, Vec<(usize, Vec<usize>)>> = BTreeMap::new();
    for (r_idx, cols) in all_choices {
        by_len.entry(cols.len()).or_default().push((r_idx, cols));
    }
    let (k_colors, mut cand_choices) = by_len
        .into_iter()
        .filter(|(_, rows)| rows.len() >= 3)
        .max_by_key(|&(k_len, ref rows)| (rows.len(), std::cmp::Reverse(k_len)))?;
    cand_choices.sort_unstable_by_key(|&(r, _)| r);

    let mut var_to_cand = vec![None; num_vars];
    for (ci, (_, cols)) in cand_choices.iter().enumerate() {
        for &c in cols {
            var_to_cand[c] = Some(ci);
        }
    }
    let (mut le1_rows, mut col_to_le1) = (Vec::new(), vec![Vec::new(); num_vars]);
    for (r_idx, row) in reduced.rows.iter().enumerate() {
        if r_idx.is_multiple_of(128) && budget.is_stopped() {
            return None;
        }
        if let Some((_, mut cols)) =
            parse_conflict_row(reduced, row, Some(false), &mut seen, &mut stamp)
        {
            cols.retain(|&c| var_to_cand[c].is_some());
            if cols.len() >= 2 {
                for &c in &cols {
                    col_to_le1[c].push(le1_rows.len());
                }
                le1_rows.push((r_idx, cols));
            }
        }
    }
    (!le1_rows.is_empty()).then_some(())?;

    let col_slot = propagate_fixed_k_slots(
        num_vars,
        k_colors,
        &cand_choices,
        &var_to_cand,
        &le1_rows,
        &col_to_le1,
    );
    let verts = build_vertices(num_vars, k_colors, cand_choices, &col_slot, None)?;
    let (mut raw_edges, mut cand_cliques) = (Vec::new(), Vec::new());
    for (r_idx, cols) in le1_rows {
        push_row_cliques_by_slot(
            k_colors,
            r_idx,
            &cols,
            &verts.col_to_vk,
            &mut raw_edges,
            &mut cand_cliques,
        )
        .then_some(())?;
    }
    finalize_coloring_model(
        reduced,
        Vec::new(),
        Rat128::ONE,
        k_colors,
        verts,
        raw_edges,
        &cand_cliques,
    )
}

fn select_color_group(reduced: &MipProblem, act_recs: &[ActRec]) -> Option<(Rat128, Vec<usize>)> {
    let mut col_hits: BTreeMap<usize, usize> = BTreeMap::new();
    for &(_, act_col, _) in act_recs {
        *col_hits.entry(act_col).or_insert(0) += 1;
    }
    let mut by_cost: BTreeMap<Rat128, (usize, Vec<usize>)> = BTreeMap::new();
    for (col, hits) in col_hits {
        if let Some(rc) =
            Rat128::from_f64_exact(to_min_val(reduced.obj_sense, reduced.vars[col].obj))
                .filter(|r| r.is_positive())
        {
            let e = by_cost.entry(rc).or_insert_with(|| (0, Vec::new()));
            e.0 += hits;
            e.1.push(col);
        }
    }
    by_cost
        .into_iter()
        .filter_map(|(cost, (hits, mut cols))| {
            (2..=MAX_COLORS).contains(&cols.len()).then(|| {
                cols.sort_unstable();
                (hits, cols.len(), std::cmp::Reverse(cols[0]), cost, cols)
            })
        })
        .max_by_key(|&(h, l, c0, _, _)| (h, l, c0))
        .map(|(_, _, _, cost, cols)| (cost, cols))
}

fn collect_var_k_edges(
    reduced: &MipProblem,
    act_recs: &[ActRec],
    col_to_cslot: &[Option<u16>],
    col_to_vk: &[Option<(u32, u16)>],
    k_colors: usize,
    seen_stamp: (&mut [usize], &mut usize),
    budget: Budget,
) -> Option<(RawEdgeList, Vec<Vec<u32>>)> {
    let (seen, stamp) = seen_stamp;
    let (mut raw_edges, mut cand_cliques) = (Vec::new(), Vec::new());
    for &(r_idx, act_col, ref pos_cols) in act_recs {
        if let Some(slot) = col_to_cslot[act_col] {
            let cl: Vec<u32> = pos_cols
                .iter()
                .filter_map(|&c| col_to_vk[c].filter(|&(_, s)| s == slot).map(|(v, _)| v))
                .collect();
            push_clique_edges(k_colors, slot, r_idx, cl, &mut raw_edges, &mut cand_cliques)
                .then_some(())?;
        }
    }
    for (r_idx, row) in reduced.rows.iter().enumerate() {
        crate::work::add(row.cols.len().max(1) as u64);
        if r_idx.is_multiple_of(128) && budget.is_stopped() {
            return None;
        }
        if let Some((_, pos_cols)) = parse_conflict_row(reduced, row, Some(false), seen, stamp) {
            push_row_cliques_by_slot(
                k_colors,
                r_idx,
                &pos_cols,
                col_to_vk,
                &mut raw_edges,
                &mut cand_cliques,
            )
            .then_some(())?;
        }
    }
    crate::work::add(raw_edges.len() as u64);
    (!budget.is_stopped()).then_some((raw_edges, cand_cliques))
}

#[must_use]
pub fn extract_coloring_model(reduced: &MipProblem, budget: Budget) -> Option<ColoringModel> {
    let num_vars = reduced.num_vars();
    (num_vars >= 6 && reduced.num_rows() >= 4 && reduced.obj_offset.is_finite()).then_some(())?;
    let (mut seen, mut stamp, mut act_recs) = (vec![0usize; num_vars], 0usize, Vec::new());
    for (r_idx, row) in reduced.rows.iter().enumerate() {
        crate::work::add(row.cols.len().max(1) as u64);
        if r_idx.is_multiple_of(128) && budget.is_stopped() {
            return None;
        }
        if let Some((Some(act_col), pos_cols)) =
            parse_conflict_row(reduced, row, Some(true), &mut seen, &mut stamp)
        {
            act_recs.push((r_idx, act_col, pos_cols));
        }
    }
    let Some((color_cost, color_cols)) = select_color_group(reduced, &act_recs) else {
        return extract_fixed_k_coloring_model(reduced, budget);
    };
    let k_colors = color_cols.len();
    let (mut blocked, mut col_to_cslot) = (vec![false; num_vars], vec![None; num_vars]);
    for (slot, &c) in color_cols.iter().enumerate() {
        blocked[c] = true;
        col_to_cslot[c] = Some(slot as u16);
    }
    let mut cand_choices = scan_choice_rows(
        reduced,
        (k_colors, k_colors),
        true,
        &mut blocked,
        &mut seen,
        &mut stamp,
        budget,
    )?;
    cand_choices.sort_unstable_by_key(|&(r, _)| r);
    let mut claimed = vec![false; num_vars];
    for (_, cols) in &cand_choices {
        for &c in cols {
            claimed[c] = true;
        }
    }
    let (mut col_slot, mut col_act_row) = (vec![u16::MAX; num_vars], vec![usize::MAX; num_vars]);
    for &(r_idx, act_col, ref pos_cols) in &act_recs {
        if let Some(slot) = col_to_cslot[act_col] {
            for &c in pos_cols.iter().filter(|&&c| claimed[c]) {
                if col_slot[c] == u16::MAX {
                    col_slot[c] = slot;
                    col_act_row[c] = r_idx;
                } else if col_slot[c] != slot {
                    col_slot[c] = u16::MAX - 1;
                }
            }
        }
    }
    let verts = build_vertices(
        num_vars,
        k_colors,
        cand_choices,
        &col_slot,
        Some(&col_act_row),
    )?;
    let (raw_edges, cand_cliques) = collect_var_k_edges(
        reduced,
        &act_recs,
        &col_to_cslot,
        &verts.col_to_vk,
        k_colors,
        (&mut seen, &mut stamp),
        budget,
    )?;
    finalize_coloring_model(
        reduced,
        color_cols,
        color_cost,
        k_colors,
        verts,
        raw_edges,
        &cand_cliques,
    )
}

fn row_no_dup(row: &ConstraintRow, num_vars: usize) -> bool {
    let mut seen = BTreeSet::new();
    row.cols.len() == row.vals.len()
        && row
            .cols
            .iter()
            .zip(&row.vals)
            .all(|(&c, &v)| c.as_usize() < num_vars && v.is_finite() && seen.insert(c.as_usize()))
}

fn row_proves_le_pattern(
    row: &ConstraintRow,
    reduced: &MipProblem,
    c_col: Option<usize>,
    pos_cols: &[usize],
    allow_rhs_one: bool,
) -> bool {
    if !row_no_dup(row, reduced.num_vars()) {
        return false;
    }
    let cands = match row.sense {
        RowSense::Le => [(1.0, row.rhs), (0.0, f64::NAN)],
        RowSense::Ge => [(-1.0, -row.lhs), (0.0, f64::NAN)],
        RowSense::Eq => [(1.0, row.rhs), (-1.0, -row.lhs)],
        RowSense::Free => return false,
    };
    cands.into_iter().any(|(sign, rhs)| {
        let need_c = rhs == 0.0;
        sign != 0.0
            && ((need_c && c_col.is_some()) || (!need_c && allow_rhs_one && is_one(rhs)))
            && row.cols.iter().zip(&row.vals).try_fold(
                (!need_c, 0usize),
                |(saw_c, matched), (&c, &rv)| {
                    let (idx, val) = (c.as_usize(), sign * rv);
                    if need_c && Some(idx) == c_col && is_neg_one(val) {
                        Some((true, matched))
                    } else if pos_cols.contains(&idx) && is_one(val) {
                        Some((saw_c, matched + 1))
                    } else {
                        (val > 0.0 && reduced.vars[idx].lb >= 0.0).then_some((saw_c, matched))
                    }
                },
            ) == Some((true, pos_cols.len()))
    })
}

fn replay_is_non_k_colorable(
    adj: &[Vec<usize>],
    k_colors: usize,
    max_visits: usize,
    budget: Budget,
) -> bool {
    let n = adj.len();
    if n == 0 || k_colors == 0 || k_colors > 64 {
        return false;
    }
    let mut color = vec![usize::MAX; n];
    let pick_next = |col: &[usize]| -> Option<usize> {
        (0..n).filter(|&v| col[v] == usize::MAX).max_by_key(|&v| {
            let mask = adj[v]
                .iter()
                .filter(|&&nb| col[nb] < 64)
                .fold(0u64, |m, &nb| m | (1u64 << col[nb]));
            (mask.count_ones(), adj[v].len(), std::cmp::Reverse(v))
        })
    };
    let Some(first) = pick_next(&color) else {
        return false;
    };
    let (mut stack, mut visits) = (vec![(first, 0usize, 0usize)], 0usize);
    while let Some((vert, mut cur_c, used)) = stack.pop() {
        color[vert] = usize::MAX;
        while cur_c < (used + 1).min(k_colors) {
            let conflict = adj[vert].iter().any(|&nb| color[nb] == cur_c);
            cur_c += 1;
            if conflict {
                continue;
            }
            visits += 1;
            if visits.is_multiple_of(64) {
                crate::work::add(64);
                if budget.is_stopped() {
                    return false;
                }
            }
            if visits > max_visits {
                return false;
            }
            color[vert] = cur_c - 1;
            let Some(next_v) = pick_next(&color) else {
                return false;
            };
            stack.push((vert, cur_c, used));
            stack.push((next_v, 0, used.max(cur_c)));
            break;
        }
    }
    true
}

fn verify_cert_graph(
    reduced: &MipProblem,
    cert: &NonKColorableCert,
    color_set: &BTreeSet<usize>,
) -> Option<Vec<Vec<usize>>> {
    let (num_vars, num_rows, k_colors) = (reduced.num_vars(), reduced.num_rows(), cert.num_colors);
    let fixed_feas = cert.color_cols.is_empty();
    let mut used_x = BTreeSet::new();
    for vert in &cert.sub_verts {
        let choice_ok = vert.x_cols.len() == k_colors
            && (fixed_feas || vert.act_rows.len() == k_colors)
            && vert.choice_row < num_rows
            && {
                let row = &reduced.rows[vert.choice_row];
                let expected: BTreeSet<usize> = vert.x_cols.iter().copied().collect();
                row.cols.len() == k_colors
                    && expected.len() == k_colors
                    && row_no_dup(row, num_vars)
                    && choice_sign(row, false).is_some_and(|s| {
                        row.cols
                            .iter()
                            .zip(&row.vals)
                            .all(|(&c, &v)| expected.contains(&c.as_usize()) && is_one(s * v))
                    })
            };
        choice_ok.then_some(())?;
        for (slot, &x_col) in vert.x_cols.iter().enumerate() {
            (x_col < num_vars
                && !color_set.contains(&x_col)
                && used_x.insert(x_col)
                && is_bin_01(&reduced.vars[x_col])
                && (fixed_feas
                    || (vert.act_rows[slot] < num_rows
                        && row_proves_le_pattern(
                            &reduced.rows[vert.act_rows[slot]],
                            reduced,
                            Some(cert.color_cols[slot]),
                            &[x_col],
                            false,
                        ))))
            .then_some(())?;
        }
    }
    let mut h_adj = vec![Vec::new(); cert.sub_verts.len()];
    for edge in &cert.sub_edges {
        (edge.u < edge.v && edge.v < cert.sub_verts.len() && edge.conflict_rows.len() == k_colors)
            .then_some(())?;
        for (slot, &r_idx) in edge.conflict_rows.iter().enumerate() {
            let (xu, xv) = (
                cert.sub_verts[edge.u].x_cols[slot],
                cert.sub_verts[edge.v].x_cols[slot],
            );
            (r_idx < num_rows
                && xu != xv
                && row_proves_le_pattern(
                    &reduced.rows[r_idx],
                    reduced,
                    cert.color_cols.get(slot).copied(),
                    &[xu, xv],
                    true,
                ))
            .then_some(())?;
        }
        h_adj[edge.u].push(edge.v);
        h_adj[edge.v].push(edge.u);
    }
    for nbrs in &mut h_adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }
    Some(h_adj)
}

#[must_use]
pub fn verify_non_k_colorable_certificate(
    reduced: &MipProblem,
    cert: &NonKColorableCert,
    max_replay_visits: usize,
    budget: Budget,
) -> Option<VerifiedColorBound> {
    let (num_vars, k_colors) = (reduced.num_vars(), cert.num_colors);
    let fixed_feas = cert.color_cols.is_empty();
    (k_colors >= 2
        && (1..=k_colors).contains(&cert.k)
        && cert.sub_verts.len() > cert.k
        && (!fixed_feas || cert.k == k_colors)
        && (fixed_feas || (cert.color_cols.len() == k_colors && cert.color_cost.is_positive())))
    .then_some(())?;

    let mut color_set = BTreeSet::new();
    for &c_col in &cert.color_cols {
        (c_col < num_vars
            && color_set.insert(c_col)
            && is_bin_01(&reduced.vars[c_col])
            && Rat128::from_f64_exact(to_min_val(reduced.obj_sense, reduced.vars[c_col].obj))?
                >= cert.color_cost)
            .then_some(())?;
    }
    let h_adj = verify_cert_graph(reduced, cert, &color_set)?;
    replay_is_non_k_colorable(&h_adj, cert.k, max_replay_visits, budget).then_some(())?;
    let min_colors = cert.k + 1;
    if min_colors > k_colors {
        return Some(VerifiedColorBound::Infeasible);
    }
    let off_min = Rat128::from_f64_exact(to_min_val(reduced.obj_sense, reduced.obj_offset))?;
    let other_min = reduced
        .vars
        .iter()
        .enumerate()
        .try_fold(Rat128::ZERO, |sum, (idx, var)| {
            let c = to_min_val(reduced.obj_sense, var.obj);
            if color_set.contains(&idx) || c == 0.0 {
                return Some(sum);
            }
            let b = if c > 0.0 { var.lb } else { var.ub };
            b.is_finite()
                .then(|| {
                    sum.checked_add(
                        Rat128::from_f64_exact(c)?.checked_mul(Rat128::from_f64_exact(b)?)?,
                    )
                })
                .flatten()
        })?;
    let exact_min_bound = off_min
        .checked_add(
            cert.color_cost
                .checked_mul_i64(i64::try_from(min_colors).ok()?)?,
        )?
        .checked_add(other_min)?;
    Some(VerifiedColorBound::LowerBound {
        min_colors,
        exact_min_bound,
    })
}

//! Primal-exact binary clique table, contradiction fixing, clique merging/subsumption,
//! equivalence substitution, and clique-based VUB row aggregation.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::state::{
    PassResult, PresolveState, is_sorted_subset, lit_neg, lit_pos, next_stamp,
};
use crate::presolve::{BOUND_TOL, MAX_EXPORTED_BINARY_CONFLICTS};
use crate::problem::VarType;

const MAX_CLIQUE_LEN: usize = 512;
const MAX_PAIRWISE_CLIQUE_LEN: usize = 32;
const MAX_MERGE_CLIQUE_LEN: usize = 64;
const MAX_ADJ_DEG: usize = 256;
const MAX_CLIQUE_EDGES: usize = 500_000;
const MAX_CLIQUE_WORK: usize = 4_000_000;
const MAX_VUB_MERGE_LEN: usize = 256;

#[inline]
pub(super) const fn lit_var(lit: usize) -> usize {
    lit >> 1
}

#[inline]
pub(super) const fn lit_is_neg(lit: usize) -> bool {
    (lit & 1) == 1
}

#[inline]
pub(super) fn is_unfixed_bin01(st: &PresolveState<'_>, j: usize) -> bool {
    !st.substituted[j]
        && !st.is_fixed(j)
        && st.var_types[j] == VarType::Binary
        && st.lb[j].abs() <= BOUND_TOL
        && (st.ub[j] - 1.0).abs() <= BOUND_TOL
}

#[inline]
fn clique_sig(lits: &[usize]) -> u64 {
    lits.iter().fold(0u64, |acc, &l| acc | (1u64 << (l & 63)))
}

struct CliqueRow {
    row: usize,
    can_modify: bool,
    sig: u64,
    lits: Vec<usize>,
}

struct CliqueTable {
    cliques: Vec<CliqueRow>,
    lit_to_cliques: Vec<Vec<usize>>,
    adj: Vec<Vec<usize>>,
}

/// Pass Q (primal-exact): Builds a binary clique table, fixes contradictions, substitutes
/// clique equivalences, merges/subsumes redundant clique rows, and aggregates VUB rows.
pub(super) fn run_clique_presolve(st: &mut PresolveState<'_>, budget: Budget) -> PassResult {
    if st.num_vars() < 2 || st.active_rows.is_empty() {
        return PassResult::Unchanged;
    }
    let Some(mut table) = build_clique_table(st, budget) else {
        return PassResult::Unchanged;
    };
    if table.cliques.is_empty() && st.orig_conflicts.is_empty() {
        return PassResult::Unchanged;
    }

    let mut changed = false;
    if !fix_clique_contradictions(st, &table).fold(&mut changed) {
        return PassResult::Infeasible;
    }
    if !budget.is_time_exceeded() && substitute_clique_equivalences(st, &table, budget) {
        changed = true;
    }
    if changed {
        export_clique_conflicts(st, &table);
        return PassResult::Changed;
    }

    if !budget.is_time_exceeded() && subsume_clique_rows(st, &table, budget) {
        changed = true;
    }
    if !budget.is_time_exceeded() && merge_small_cliques(st, &mut table, budget) {
        changed = true;
    }
    if !budget.is_time_exceeded() && aggregate_vub_rows_over_cliques(st, &table, budget) {
        changed = true;
    }
    export_clique_conflicts(st, &table);
    PassResult::from_bool(changed)
}

fn export_clique_conflicts(st: &mut PresolveState<'_>, table: &CliqueTable) {
    st.clique_conflicts.clear();
    for (l1, nbrs) in table.adj.iter().enumerate() {
        let c0 = lit_var(l1);
        if st.clique_conflicts.len() >= MAX_EXPORTED_BINARY_CONFLICTS || !is_unfixed_bin01(st, c0) {
            continue;
        }
        let v0 = !lit_is_neg(l1);
        for &l2 in nbrs {
            let c1 = lit_var(l2);
            if c0 < c1 && is_unfixed_bin01(st, c1) {
                st.clique_conflicts.push((c0, v0, c1, !lit_is_neg(l2)));
                if st.clique_conflicts.len() >= MAX_EXPORTED_BINARY_CONFLICTS {
                    return;
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RowSide {
    UpperLe,
    LowerGe,
}

struct CliqueBuilder {
    cliques: Vec<CliqueRow>,
    lit_to_cliques: Vec<Vec<usize>>,
    adj: Vec<Vec<usize>>,
    edge_budget: usize,
}

impl CliqueBuilder {
    fn add_edge(&mut self, l1: usize, l2: usize) {
        if self.edge_budget > 0
            && lit_var(l1) != lit_var(l2)
            && self.adj[l1].len() < MAX_ADJ_DEG
            && self.adj[l2].len() < MAX_ADJ_DEG
        {
            self.adj[l1].push(l2);
            self.adj[l2].push(l1);
            self.edge_budget -= 1;
        }
    }

    fn extract_side(&mut self, st: &PresolveState<'_>, i: usize, side: RowSide, can_modify: bool) {
        let (raw_rhs, sign) = match side {
            RowSide::LowerGe => (-st.row_lhs[i], -1.0),
            RowSide::UpperLe => (st.row_rhs[i], 1.0),
        };
        let (mut shift, mut terms) = (0.0_f64, Vec::new());
        for (&j, &a_raw) in st.row_cols[i].iter().zip(&st.row_vals[i]) {
            if a_raw.abs() <= 1e-13 || st.substituted[j] {
                continue;
            }
            let a = sign * a_raw;
            if st.is_fixed(j) {
                shift += a * st.fixed_val(j);
                continue;
            }
            if !is_unfixed_bin01(st, j) || terms.len() >= MAX_CLIQUE_LEN {
                return;
            }
            if a > 0.0 {
                terms.push((a, lit_pos(j)));
            } else {
                shift += a;
                terms.push((-a, lit_neg(j)));
            }
        }
        let eff_rhs = raw_rhs - shift;
        if terms.len() < 2 || eff_rhs <= 1e-9 || !eff_rhs.is_finite() {
            return;
        }

        let tol = 1e-7 * (1.0 + eff_rhs.abs());
        if terms.iter().all(|&(c, _)| (c - eff_rhs).abs() <= tol) {
            let mut lits: Vec<usize> = terms.iter().map(|&(_, l)| l).collect();
            lits.sort_unstable();
            lits.dedup();
            if lits.len() < 2 {
                return;
            }
            let sig = clique_sig(&lits);
            let c_idx = self.cliques.len();
            for &l in &lits {
                self.lit_to_cliques[l].push(c_idx);
            }
            if lits.len() <= MAX_PAIRWISE_CLIQUE_LEN && self.edge_budget > 0 {
                for p in 0..lits.len() {
                    for q in (p + 1)..lits.len() {
                        self.add_edge(lits[p], lits[q]);
                    }
                }
            }
            self.cliques.push(CliqueRow {
                row: i,
                can_modify,
                sig,
                lits,
            });
        } else if terms.len() <= MAX_PAIRWISE_CLIQUE_LEN && self.edge_budget > 0 {
            terms.sort_by(|a, b| b.0.total_cmp(&a.0));
            if terms[0].0 + terms[1].0 <= eff_rhs + 1e-7 {
                return;
            }
            for p in 0..terms.len() {
                if self.edge_budget == 0 {
                    break;
                }
                for q in (p + 1)..terms.len() {
                    if terms[p].0 + terms[q].0 <= eff_rhs + 1e-7 {
                        break;
                    }
                    self.add_edge(terms[p].1, terms[q].1);
                }
            }
        }
    }
}

fn build_clique_table(st: &PresolveState<'_>, budget: Budget) -> Option<CliqueTable> {
    let num_lits = 2 * st.num_vars();
    let mut b = CliqueBuilder {
        cliques: Vec::new(),
        lit_to_cliques: vec![Vec::new(); num_lits],
        adj: vec![Vec::new(); num_lits],
        edge_budget: MAX_CLIQUE_EDGES,
    };
    for &(c0, v0, c1, v1) in &st.orig_conflicts {
        if is_unfixed_bin01(st, c0) && is_unfixed_bin01(st, c1) {
            b.add_edge(
                if v0 { lit_pos(c0) } else { lit_neg(c0) },
                if v1 { lit_pos(c1) } else { lit_neg(c1) },
            );
        }
    }
    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return None;
        }
        if !st.active_rows[i] {
            continue;
        }
        let (is_eq, has_rhs, has_lhs) = (
            st.is_eq_row(i, 1e-11),
            st.row_rhs[i].is_finite(),
            st.row_lhs[i].is_finite(),
        );
        if has_rhs {
            b.extract_side(st, i, RowSide::UpperLe, !has_lhs && !is_eq);
        }
        if has_lhs && !is_eq {
            b.extract_side(st, i, RowSide::LowerGe, !has_rhs);
        }
    }
    for list in &mut b.adj {
        if list.len() > 1 {
            list.sort_unstable();
            list.dedup();
        }
    }
    Some(CliqueTable {
        cliques: b.cliques,
        lit_to_cliques: b.lit_to_cliques,
        adj: b.adj,
    })
}

fn fix_clique_contradictions(st: &mut PresolveState<'_>, table: &CliqueTable) -> PassResult {
    let (mut clique_stamp, mut stamp, mut changed) = (vec![0u32; table.cliques.len()], 0u32, false);
    for (lit, nbrs) in table.adj.iter().enumerate() {
        let col = lit_var(lit);
        if nbrs.len() < 2 || st.is_fixed(col) || st.substituted[col] {
            continue;
        }
        let mut contra = nbrs.windows(2).any(|w| (w[0] ^ 1) == w[1]);
        if !contra && !table.cliques.is_empty() {
            let st_id = next_stamp(&mut stamp, &mut clique_stamp);
            'clq_chk: for &u in nbrs {
                for &cid in &table.lit_to_cliques[u ^ 1] {
                    if clique_stamp[cid] == st_id {
                        contra = true;
                        break 'clq_chk;
                    }
                    clique_stamp[cid] = st_id;
                }
            }
        }
        if !contra && nbrs.len() <= 16 {
            contra = (0..nbrs.len()).any(|p| {
                nbrs[(p + 1)..]
                    .iter()
                    .any(|&u2| table.adj[nbrs[p] ^ 1].binary_search(&(u2 ^ 1)).is_ok())
            });
        }
        if !contra {
            continue;
        }
        let (nl, nu) = if lit_is_neg(lit) {
            (1.0, st.ub[col])
        } else {
            (st.lb[col], 0.0)
        };
        if nl > nu + BOUND_TOL {
            return PassResult::Infeasible;
        }
        if let Some(dbg) = st.debug_sol.as_ref() {
            dbg.check_var_bound(ColIdx(col as u32), nl, nu, "presolve_clique_contra");
        }
        st.lb[col] = nl;
        st.ub[col] = nu;
        st.stats.bounds_tightened += 1;
        changed = true;
    }
    PassResult::from_bool(changed)
}

fn lits_conflict(l1: usize, l2: usize, table: &CliqueTable) -> bool {
    if lit_var(l1) == lit_var(l2) {
        return false;
    }
    if table.adj[l1].binary_search(&l2).is_ok() {
        return true;
    }
    let (a, b) = if table.lit_to_cliques[l1].len() <= table.lit_to_cliques[l2].len() {
        (&table.lit_to_cliques[l1], &table.lit_to_cliques[l2])
    } else {
        (&table.lit_to_cliques[l2], &table.lit_to_cliques[l1])
    };
    let mut ib = 0usize;
    for &ca in a {
        while ib < b.len() && b[ib] < ca {
            ib += 1;
        }
        if ib < b.len() && b[ib] == ca {
            return true;
        }
    }
    false
}

fn subsume_clique_rows(st: &mut PresolveState<'_>, table: &CliqueTable, budget: Budget) -> bool {
    let (mut changed, mut work) = (false, 0usize);
    let mut sub_order: Vec<usize> = (0..table.cliques.len())
        .filter(|&c| table.cliques[c].can_modify)
        .collect();
    sub_order.sort_by_key(|&c| (table.cliques[c].lits.len(), table.cliques[c].row));

    for c1 in sub_order {
        if work >= MAX_CLIQUE_WORK / 2 || budget.is_time_exceeded() {
            break;
        }
        let r1 = table.cliques[c1].row;
        if !st.active_rows[r1] {
            continue;
        }
        let (sig1, l1) = (table.cliques[c1].sig, &table.cliques[c1].lits);
        let Some(&piv_l) = l1.iter().min_by_key(|&&l| table.lit_to_cliques[l].len()) else {
            continue;
        };
        let subsumed = table.lit_to_cliques[piv_l].iter().any(|&c2| {
            let r2 = table.cliques[c2].row;
            let l2 = &table.cliques[c2].lits;
            if c2 == c1
                || !st.active_rows[r2]
                || l2.len() < l1.len()
                || (l2.len() == l1.len() && table.cliques[c2].can_modify && r2 > r1)
            {
                return false;
            }
            work += 1;
            (table.cliques[c2].sig & sig1) == sig1 && {
                work += l1.len();
                is_sorted_subset(l1, l2)
            }
        });
        if subsumed {
            st.active_rows[r1] = false;
            st.stats.rows_removed += 1;
            changed = true;
        }
    }
    changed
}

fn commit_merged_clique(
    st: &mut PresolveState<'_>,
    table: &mut CliqueTable,
    c1: usize,
    merged: Vec<usize>,
    merged_sig: u64,
    to_drop: &[usize],
) {
    let r1 = table.cliques[c1].row;
    let (mut cols, mut vals, mut rhs) = (
        Vec::with_capacity(merged.len()),
        Vec::with_capacity(merged.len()),
        1.0_f64,
    );
    for &l in &merged {
        cols.push(lit_var(l));
        if lit_is_neg(l) {
            vals.push(-1.0);
            rhs -= 1.0;
        } else {
            vals.push(1.0);
        }
    }
    st.row_cols[r1] = cols;
    st.row_vals[r1] = vals;
    st.row_lhs[r1] = f64::NEG_INFINITY;
    st.row_rhs[r1] = rhs;
    st.check_row_paranoia(r1, "presolve_clique_merge_le", "presolve_clique_merge_ge");
    for &r_sub in to_drop {
        if st.active_rows[r_sub] {
            st.active_rows[r_sub] = false;
            st.stats.rows_removed += 1;
        }
    }
    for &l in &merged {
        if table.cliques[c1].lits.binary_search(&l).is_err() {
            let list = &mut table.lit_to_cliques[l];
            if let Err(pos) = list.binary_search(&c1) {
                list.insert(pos, c1);
            }
        }
    }
    table.cliques[c1].lits = merged;
    table.cliques[c1].sig = merged_sig;
}

fn merge_small_cliques(
    st: &mut PresolveState<'_>,
    table: &mut CliqueTable,
    budget: Budget,
) -> bool {
    let (mut changed, mut work) = (false, 0usize);
    let mut merge_order: Vec<usize> = (0..table.cliques.len())
        .filter(|&c| {
            table.cliques[c].can_modify
                && st.active_rows[table.cliques[c].row]
                && table.cliques[c].lits.len() <= MAX_PAIRWISE_CLIQUE_LEN
        })
        .collect();
    merge_order.sort_by(|&a, &b| {
        table.cliques[b]
            .lits
            .len()
            .cmp(&table.cliques[a].lits.len())
            .then_with(|| table.cliques[a].row.cmp(&table.cliques[b].row))
    });

    for c1 in merge_order {
        if work >= MAX_CLIQUE_WORK || budget.is_time_exceeded() {
            break;
        }
        let r1 = table.cliques[c1].row;
        if !st.active_rows[r1] {
            continue;
        }
        let mut merged = table.cliques[c1].lits.clone();
        let Some(&seed_l) = merged.iter().min_by_key(|&&l| table.adj[l].len()) else {
            continue;
        };
        for &cand in &table.adj[seed_l].clone() {
            if merged.len() >= MAX_MERGE_CLIQUE_LEN || work >= MAX_CLIQUE_WORK {
                break;
            }
            let cand_col = lit_var(cand);
            if is_unfixed_bin01(st, cand_col) && !merged.iter().any(|&m_l| lit_var(m_l) == cand_col)
            {
                work += merged.len();
                if merged.iter().all(|&m_l| lits_conflict(cand, m_l, table)) {
                    merged.push(cand);
                }
            }
        }
        if merged.len() <= table.cliques[c1].lits.len() {
            continue;
        }
        merged.sort_unstable();
        let merged_sig = clique_sig(&merged);

        let mut to_drop = Vec::new();
        for &l in &merged {
            for &c_sub in &table.lit_to_cliques[l] {
                let r_sub = table.cliques[c_sub].row;
                let sub_lits = &table.cliques[c_sub].lits;
                if c_sub != c1
                    && table.cliques[c_sub].can_modify
                    && st.active_rows[r_sub]
                    && sub_lits.len() <= merged.len()
                    && (merged_sig & table.cliques[c_sub].sig) == table.cliques[c_sub].sig
                {
                    work += sub_lits.len();
                    if is_sorted_subset(sub_lits, &merged) {
                        to_drop.push(r_sub);
                    }
                }
            }
        }
        to_drop.sort_unstable();
        to_drop.dedup();
        if !to_drop.is_empty() {
            commit_merged_clique(st, table, c1, merged, merged_sig, &to_drop);
            changed = true;
        }
    }
    changed
}

// ---------- Clique-based VUB aggregation & equivalence substitution ----------

struct VubRow {
    row: usize,
    z_col: usize,
    z_pos: bool,
    rhs_q: i64,
    base_rhs: f64,
    lit: usize,
    coeff: f64,
}

fn aggregate_vub_rows_over_cliques(
    st: &mut PresolveState<'_>,
    table: &CliqueTable,
    budget: Budget,
) -> bool {
    let mut vubs = Vec::new();
    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return false;
        }
        if let Some(v) = extract_vub_row(st, i) {
            vubs.push(v);
        }
    }
    if vubs.len() < 2 {
        return false;
    }
    vubs.sort_by_key(|v| (v.z_col, v.z_pos, v.rhs_q, v.row));

    let (mut changed, mut start) = (false, 0usize);
    while start < vubs.len() && !budget.is_time_exceeded() {
        let key = (vubs[start].z_col, vubs[start].z_pos, vubs[start].rhs_q);
        let mut end = start + 1;
        while end < vubs.len() && (vubs[end].z_col, vubs[end].z_pos, vubs[end].rhs_q) == key {
            end += 1;
        }
        if end - start >= 2 && merge_vub_group(st, &vubs[start..end], table) {
            changed = true;
        }
        start = end;
    }
    changed
}

fn extract_vub_row(st: &PresolveState<'_>, i: usize) -> Option<VubRow> {
    let (has_lhs, has_rhs) = (st.row_lhs[i].is_finite(), st.row_rhs[i].is_finite());
    if !st.active_rows[i] || has_lhs == has_rhs {
        return None;
    }
    let (sign, raw_rhs) = if has_lhs {
        (-1.0, -st.row_lhs[i])
    } else {
        (1.0, st.row_rhs[i])
    };
    let (mut unfixed, mut cnt, mut shift) = ([(0usize, 0.0_f64); 2], 0usize, 0.0_f64);
    for (&j, &a_raw) in st.row_cols[i].iter().zip(&st.row_vals[i]) {
        if a_raw.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        let a = sign * a_raw;
        if st.is_fixed(j) {
            shift += a * st.fixed_val(j);
        } else if cnt >= 2 {
            return None;
        } else {
            unfixed[cnt] = (j, a);
            cnt += 1;
        }
    }
    if cnt != 2 || unfixed[0].0 == unfixed[1].0 {
        return None;
    }
    let ((c0, a0), (c1, a1)) = (unfixed[0], unfixed[1]);
    let (b0, b1) = (is_unfixed_bin01(st, c0), is_unfixed_bin01(st, c1));
    if b0 == b1 {
        return None;
    }
    let (z_col, a_z, b_col, a_b) = if b0 {
        (c1, a1, c0, a0)
    } else {
        (c0, a0, c1, a1)
    };
    let scale = a_z.abs();
    if scale < 1e-6 || !scale.is_finite() {
        return None;
    }
    let (ab_norm, rhs_norm) = (a_b / scale, (raw_rhs - shift) / scale);
    if !ab_norm.is_finite()
        || !rhs_norm.is_finite()
        || !(1e-6..=1e9).contains(&ab_norm.abs())
        || rhs_norm.abs() > 1e12
    {
        return None;
    }
    let (lit, coeff, base_rhs) = if ab_norm > 0.0 {
        (lit_pos(b_col), ab_norm, rhs_norm)
    } else {
        (lit_neg(b_col), -ab_norm, rhs_norm - ab_norm)
    };
    (base_rhs.is_finite() && base_rhs.abs() <= 1e12).then_some(VubRow {
        row: i,
        z_col,
        z_pos: a_z > 0.0,
        rhs_q: (base_rhs.clamp(-1e12, 1e12) * 1e4).round() as i64,
        base_rhs,
        lit,
        coeff,
    })
}

fn merge_vub_group(st: &mut PresolveState<'_>, group: &[VubRow], table: &CliqueTable) -> bool {
    let (mut used, mut changed, mut clique_hits) = (vec![false; group.len()], false, Vec::new());
    for (idx, v) in group.iter().enumerate() {
        if st.active_rows[v.row] {
            clique_hits.extend(table.lit_to_cliques[v.lit].iter().map(|&cid| (cid, idx)));
        } else {
            used[idx] = true;
        }
    }
    clique_hits.sort_unstable();

    let (mut buckets, mut s) = (Vec::new(), 0usize);
    while s < clique_hits.len() {
        let mut e = s + 1;
        while e < clique_hits.len() && clique_hits[e].0 == clique_hits[s].0 {
            e += 1;
        }
        if e - s >= 2 {
            buckets.push((e - s, s));
        }
        s = e;
    }
    buckets.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    for (len, start_idx) in buckets {
        let (mut picked, mut ref_rhs) = (Vec::new(), 0.0_f64);
        for &(_, g_idx) in &clique_hits[start_idx..start_idx + len] {
            if used[g_idx] || picked.len() >= MAX_VUB_MERGE_LEN {
                continue;
            }
            let v = &group[g_idx];
            if picked.is_empty() {
                ref_rhs = v.base_rhs;
                picked.push(g_idx);
            } else if (v.base_rhs - ref_rhs).abs() <= 1e-9 * (1.0 + ref_rhs.abs())
                && picked
                    .iter()
                    .all(|&p| lit_var(group[p].lit) != lit_var(v.lit))
            {
                picked.push(g_idx);
            }
        }
        if picked.len() >= 2 {
            commit_vub_merge(st, group, &picked);
            for &p in &picked {
                used[p] = true;
            }
            changed = true;
        }
    }

    let rem: Vec<usize> = (0..group.len()).filter(|&i| !used[i]).collect();
    if (2..=64).contains(&rem.len()) {
        for &seed in &rem {
            if used[seed] {
                continue;
            }
            let ref_rhs = group[seed].base_rhs;
            let mut picked = vec![seed];
            for &cand in &rem {
                let v = &group[cand];
                if !used[cand]
                    && cand != seed
                    && picked.len() < MAX_VUB_MERGE_LEN
                    && (v.base_rhs - ref_rhs).abs() <= 1e-9 * (1.0 + ref_rhs.abs())
                    && picked
                        .iter()
                        .all(|&p| lits_conflict(group[p].lit, v.lit, table))
                {
                    picked.push(cand);
                }
            }
            if picked.len() >= 2 {
                commit_vub_merge(st, group, &picked);
                for &p in &picked {
                    used[p] = true;
                }
                changed = true;
            }
        }
    }
    changed
}

fn commit_vub_merge(st: &mut PresolveState<'_>, group: &[VubRow], picked: &[usize]) {
    let first = &group[picked[0]];
    let keep_row = first.row;
    let mut cols = Vec::with_capacity(picked.len() + 1);
    let mut vals = Vec::with_capacity(picked.len() + 1);
    cols.push(first.z_col);
    vals.push(if first.z_pos { 1.0 } else { -1.0 });
    let mut rhs = first.base_rhs;
    for &idx in picked {
        let v = &group[idx];
        cols.push(lit_var(v.lit));
        if lit_is_neg(v.lit) {
            vals.push(-v.coeff);
            rhs -= v.coeff;
        } else {
            vals.push(v.coeff);
        }
    }
    st.row_cols[keep_row] = cols;
    st.row_vals[keep_row] = vals;
    st.row_lhs[keep_row] = f64::NEG_INFINITY;
    st.row_rhs[keep_row] = rhs;
    st.check_row_paranoia(keep_row, "presolve_clique_vub_le", "presolve_clique_vub_ge");
    for &idx in &picked[1..] {
        let r = group[idx].row;
        if st.active_rows[r] {
            st.active_rows[r] = false;
            st.stats.rows_removed += 1;
        }
    }
}

fn substitute_clique_equivalences(
    st: &mut PresolveState<'_>,
    table: &CliqueTable,
    budget: Budget,
) -> bool {
    let mut equivs = Vec::new();
    for j1 in 0..st.num_vars() {
        if !is_unfixed_bin01(st, j1) {
            continue;
        }
        let l1 = lit_pos(j1);
        for &u in &table.adj[l1] {
            let l2 = u ^ 1;
            let j2 = lit_var(l2);
            if j2 > j1 && is_unfixed_bin01(st, j2) && lits_conflict(l1 ^ 1, l2, table) {
                let (offset, slope) = if lit_is_neg(l2) {
                    (1.0, -1.0)
                } else {
                    (0.0, 1.0)
                };
                equivs.push((j2, j1, offset, slope));
            }
        }
    }
    if equivs.is_empty() {
        return false;
    }
    let Some(mut col_rows) = st.build_col_incidence_budgeted(usize::MAX, 1e-13, budget) else {
        return false;
    };
    let mut changed = false;
    for (elim, target, offset, slope) in equivs {
        if budget.is_time_exceeded() {
            break;
        }
        if st.substituted[elim]
            || st.substituted[target]
            || st.is_fixed(elim)
            || st.is_fixed(target)
        {
            continue;
        }
        st.commit_linear_sub(
            usize::MAX,
            elim,
            offset,
            vec![(target, slope)],
            &mut col_rows,
            Some(("presolve_clique_eq_le", "presolve_clique_eq_ge")),
        );
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use crate::index::ColIdx;
    use crate::paranoia::DebugSolution;
    use crate::presolve::presolve_mip;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::solve::{SolveConfig, solve_mip};

    #[test]
    fn clique_merging_and_vub_aggregation_reduce_rows_and_preserve_optimum() {
        let bin = |name: &str| Variable {
            name: name.into(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj: 0.0,
        };
        let le = |name: &str, rhs: f64, cols: Vec<u32>, vals: Vec<f64>| ConstraintRow {
            name: name.into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: cols.into_iter().map(ColIdx).collect(),
            vals,
        };
        let prob = MipProblem::new(
            "clique_vub".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin("x0"),
                bin("x1"),
                bin("x2"),
                Variable {
                    name: "z".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 100.0,
                    obj: 1.0,
                },
            ],
            vec![
                le("c01", 1.0, vec![0, 1], vec![1.0, 1.0]),
                le("c12", 1.0, vec![1, 2], vec![1.0, 1.0]),
                le("c02", 1.0, vec![0, 2], vec![1.0, 1.0]),
                le("v0", 0.0, vec![3, 0], vec![-1.0, 3.0]),
                le("v1", 0.0, vec![3, 1], vec![-1.0, 5.0]),
                le("v2", 0.0, vec![3, 2], vec![-1.0, 4.0]),
                ConstraintRow {
                    name: "cov".into(),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![1.0; 3],
                },
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0, 3.0], 1e-6);
        assert!(presolve_mip(&prob, Some(&dbg)).reduced.rows.len() <= 3);
        assert!(
            (solve_mip(&prob, &SolveConfig::default())
                .stats
                .primal_bound
                .unwrap_or(f64::NAN)
                - 3.0)
                .abs()
                < 1e-9
        );
    }

    #[test]
    fn fbbt_tightens_free_variable_bounds_from_singleton_ranged_row() {
        use crate::budget::Budget;
        use crate::presolve::fbbt::run_fbbt_and_coeff_tightening;
        use crate::presolve::state::PresolveState;

        let prob = MipProblem::new(
            "free_var_fbbt".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![Variable {
                name: "x".into(),
                var_type: VarType::Continuous,
                lb: f64::NEG_INFINITY,
                ub: f64::INFINITY,
                obj: 0.0,
            }],
            vec![ConstraintRow {
                name: "rng".into(),
                sense: RowSense::Ge,
                lhs: 0.0,
                rhs: 20.0,
                cols: vec![ColIdx(0)],
                vals: vec![1.0],
            }],
        );
        let dbg = DebugSolution::new(vec![10.0], 1e-6);
        let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) else {
            return;
        };
        let mut cache = None;
        let _ = run_fbbt_and_coeff_tightening(&mut st, Budget::unbounded(), &mut cache);
        assert!(!st.active_rows[0] && st.lb[0].abs() < 1e-9 && (st.ub[0] - 20.0).abs() < 1e-9);
        let (pre_dbg, pre_none) = (presolve_mip(&prob, Some(&dbg)), presolve_mip(&prob, None));
        assert_eq!(pre_dbg.status, pre_none.status);
        assert_eq!(pre_dbg.reduced.rows.len(), 0);
    }

    #[test]
    fn clique_implication_contradiction_fixes_impossible_binary() {
        let bin = |name: &str, obj: f64| Variable {
            name: name.into(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        };
        let le = |name: &str, rhs: f64, cols: Vec<u32>, vals: Vec<f64>| ConstraintRow {
            name: name.into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: cols.into_iter().map(ColIdx).collect(),
            vals,
        };
        let prob = MipProblem::new(
            "clq_impl_contra".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", -10.0), bin("y0", 1.0), bin("y1", 1.0)],
            vec![
                le("i0", 0.0, vec![0, 1], vec![1.0, -1.0]),
                le("i1", 0.0, vec![0, 2], vec![1.0, -1.0]),
                le("clq", 1.0, vec![1, 2], vec![1.0, 1.0]),
            ],
        );
        let dbg = DebugSolution::new(vec![0.0, 0.0, 0.0], 1e-6);
        assert_eq!(
            presolve_mip(&prob, Some(&dbg)).map.fixed_values[0],
            Some(0.0)
        );
        assert!(
            solve_mip(&prob, &SolveConfig::default())
                .stats
                .primal_bound
                .unwrap_or(f64::NAN)
                .abs()
                < 1e-9
        );
    }
}

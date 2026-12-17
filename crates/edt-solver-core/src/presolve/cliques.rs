//! Primal-exact binary clique table, clique merging/subsumption, contradiction fixing,
//! and clique-based VUB row aggregation.
//!
//! Every reduction in this module preserves the exact MIP feasible set and is checked live
//! under `--features paranoia`.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::clique_vub::{
    aggregate_vub_rows_over_cliques, substitute_clique_equivalences,
};
use crate::presolve::state::{PassResult, PresolveState};
use crate::presolve::{BOUND_TOL, MAX_EXPORTED_BINARY_CONFLICTS};
use crate::problem::VarType;

const MAX_CLIQUE_LEN: usize = 512;
const MAX_PAIRWISE_CLIQUE_LEN: usize = 32;
const MAX_MERGE_CLIQUE_LEN: usize = 64;
const MAX_ADJ_DEG: usize = 256;
const MAX_CLIQUE_EDGES: usize = 500_000;
const MAX_CLIQUE_WORK: usize = 4_000_000;

#[inline]
pub(super) const fn lit_pos(col: usize) -> usize {
    col << 1
}

#[inline]
pub(super) const fn lit_neg(col: usize) -> usize {
    (col << 1) | 1
}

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

struct CliqueRow {
    row: usize,
    can_modify: bool,
    sig: u64,
    lits: Vec<usize>,
}

pub(super) struct CliqueTable {
    cliques: Vec<CliqueRow>,
    pub(super) lit_to_cliques: Vec<Vec<usize>>,
    pub(super) adj: Vec<Vec<usize>>,
}

/// Pass Q (primal-exact): Builds a binary clique table, fixes contradictions, merges/subsumes
/// redundant clique rows, and aggregates 2-variable VUB rows over cliques.
pub(super) fn run_clique_presolve(st: &mut PresolveState<'_>, budget: Budget) -> PassResult {
    let n = st.num_vars();
    let m = st.active_rows.len();
    if n < 2 || m == 0 {
        return PassResult::Unchanged;
    }

    let Some(mut table) = build_clique_table(st, budget) else {
        return PassResult::Unchanged;
    };
    if table.cliques.is_empty() && st.orig_conflicts.is_empty() {
        return PassResult::Unchanged;
    }

    let mut changed = match fix_clique_contradictions(st, &table) {
        PassResult::Infeasible => return PassResult::Infeasible,
        PassResult::Changed => true,
        PassResult::Unchanged => false,
    };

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
    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn export_clique_conflicts(st: &mut PresolveState<'_>, table: &CliqueTable) {
    st.clique_conflicts.clear();
    for (l1, nbrs) in table.adj.iter().enumerate() {
        if st.clique_conflicts.len() >= MAX_EXPORTED_BINARY_CONFLICTS {
            break;
        }
        let c0 = lit_var(l1);
        if !is_unfixed_bin01(st, c0) {
            continue;
        }
        let v0 = !lit_is_neg(l1);
        for &l2 in nbrs {
            let c1 = lit_var(l2);
            if c0 >= c1 || !is_unfixed_bin01(st, c1) {
                continue;
            }
            st.clique_conflicts.push((c0, v0, c1, !lit_is_neg(l2)));
            if st.clique_conflicts.len() >= MAX_EXPORTED_BINARY_CONFLICTS {
                break;
            }
        }
    }
}

struct CliqueBuilder {
    cliques: Vec<CliqueRow>,
    lit_to_cliques: Vec<Vec<usize>>,
    adj: Vec<Vec<usize>>,
    edge_budget: usize,
}

impl CliqueBuilder {
    fn new(num_lits: usize) -> Self {
        Self {
            cliques: Vec::new(),
            lit_to_cliques: vec![Vec::new(); num_lits],
            adj: vec![Vec::new(); num_lits],
            edge_budget: MAX_CLIQUE_EDGES,
        }
    }

    fn add_edge(&mut self, l1: usize, l2: usize) {
        if self.edge_budget == 0 || lit_var(l1) == lit_var(l2) {
            return;
        }
        if self.adj[l1].len() < MAX_ADJ_DEG && self.adj[l2].len() < MAX_ADJ_DEG {
            self.adj[l1].push(l2);
            self.adj[l2].push(l1);
            self.edge_budget -= 1;
        }
    }

    fn extract_side(&mut self, st: &PresolveState<'_>, i: usize, flip_ge: bool, can_modify: bool) {
        let raw_rhs = if flip_ge {
            -st.row_lhs[i]
        } else {
            st.row_rhs[i]
        };
        let sign = if flip_ge { -1.0 } else { 1.0 };

        let mut shift = 0.0_f64;
        let mut terms: Vec<(f64, usize)> = Vec::new();
        for (&j, &a_raw) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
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
        if terms.len() < 2 {
            return;
        }
        let eff_rhs = raw_rhs - shift;
        if eff_rhs <= 1e-9 || !eff_rhs.is_finite() {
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
    let n = st.num_vars();
    let m = st.active_rows.len();
    let mut b = CliqueBuilder::new(2 * n);

    for &(c0, v0, c1, v1) in &st.orig_conflicts {
        if is_unfixed_bin01(st, c0) && is_unfixed_bin01(st, c1) {
            let l0 = if v0 { lit_pos(c0) } else { lit_neg(c0) };
            let l1 = if v1 { lit_pos(c1) } else { lit_neg(c1) };
            b.add_edge(l0, l1);
        }
    }

    for i in 0..m {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return None;
        }
        if !st.active_rows[i] {
            continue;
        }
        let is_eq = st.is_eq_row(i, 1e-11);
        let has_rhs = st.row_rhs[i].is_finite();
        let has_lhs = st.row_lhs[i].is_finite();

        if has_rhs {
            b.extract_side(st, i, false, !has_lhs && !is_eq);
        }
        if has_lhs && !is_eq {
            b.extract_side(st, i, true, !has_rhs);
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

#[inline]
fn clique_sig(lits: &[usize]) -> u64 {
    let mut s = 0u64;
    for &l in lits {
        s |= 1u64 << (l & 63);
    }
    s
}

/// If literal `l` conflicts with both `x_k` and `1 - x_k`, OR if two distinct literals
/// implied by `l = 1` (`u1^1`, `u2^1` for `u1, u2 in adj[l]`) conflict with each other
/// (either via a shared clique or a pairwise conflict), then `l` must be `0`.
fn fix_clique_contradictions(st: &mut PresolveState<'_>, table: &CliqueTable) -> PassResult {
    let mut clique_stamp = vec![0u32; table.cliques.len()];
    let mut stamp = 0u32;
    let mut changed = false;

    for (lit, nbrs) in table.adj.iter().enumerate() {
        if nbrs.len() < 2 {
            continue;
        }
        let col = lit_var(lit);
        if st.is_fixed(col) || st.substituted[col] {
            continue;
        }
        let mut contra = nbrs.windows(2).any(|w| (w[0] ^ 1) == w[1]);
        if !contra && !table.cliques.is_empty() {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                clique_stamp.fill(0);
                stamp = 1;
            }
            'clq_chk: for &u in nbrs {
                let v = u ^ 1;
                for &cid in &table.lit_to_cliques[v] {
                    if clique_stamp[cid] == stamp {
                        contra = true;
                        break 'clq_chk;
                    }
                    clique_stamp[cid] = stamp;
                }
            }
        }
        if !contra && nbrs.len() <= 16 {
            'pair_chk: for p in 0..nbrs.len() {
                let v1 = nbrs[p] ^ 1;
                for &u2 in &nbrs[(p + 1)..] {
                    let v2 = u2 ^ 1;
                    if table.adj[v1].binary_search(&v2).is_ok() {
                        contra = true;
                        break 'pair_chk;
                    }
                }
            }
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
    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

#[inline]
fn is_sorted_subset(sub: &[usize], sup: &[usize]) -> bool {
    let mut i = 0usize;
    for &x in sub {
        while i < sup.len() && sup[i] < x {
            i += 1;
        }
        if i >= sup.len() || sup[i] != x {
            return false;
        }
        i += 1;
    }
    true
}

pub(super) fn lits_conflict(l1: usize, l2: usize, table: &CliqueTable) -> bool {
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
    if a.is_empty() || b.is_empty() {
        return false;
    }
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
    let mut changed = false;
    let mut work = 0usize;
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
        let Some(&piv_l) = table.cliques[c1]
            .lits
            .iter()
            .min_by_key(|&&l| table.lit_to_cliques[l].len())
        else {
            continue;
        };
        let sig1 = table.cliques[c1].sig;
        let l1 = &table.cliques[c1].lits;
        let mut subsumed = false;
        for &c2 in &table.lit_to_cliques[piv_l] {
            if c2 == c1 {
                continue;
            }
            let r2 = table.cliques[c2].row;
            if !st.active_rows[r2] {
                continue;
            }
            let l2 = &table.cliques[c2].lits;
            if l2.len() < l1.len()
                || (l2.len() == l1.len() && table.cliques[c2].can_modify && r2 > r1)
            {
                continue;
            }
            work += 1;
            if (table.cliques[c2].sig & sig1) != sig1 {
                continue;
            }
            work += l1.len();
            if is_sorted_subset(l1, l2) {
                subsumed = true;
                break;
            }
        }
        if subsumed {
            st.active_rows[r1] = false;
            st.stats.rows_removed += 1;
            changed = true;
        }
    }
    changed
}

fn merge_small_cliques(
    st: &mut PresolveState<'_>,
    table: &mut CliqueTable,
    budget: Budget,
) -> bool {
    let mut changed = false;
    let mut work = 0usize;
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
        let cands = table.adj[seed_l].clone();
        for &cand in &cands {
            if merged.len() >= MAX_MERGE_CLIQUE_LEN || work >= MAX_CLIQUE_WORK {
                break;
            }
            let cand_col = lit_var(cand);
            if !is_unfixed_bin01(st, cand_col) || merged.iter().any(|&m_l| lit_var(m_l) == cand_col)
            {
                continue;
            }
            work += merged.len();
            if merged.iter().all(|&m_l| lits_conflict(cand, m_l, table)) {
                merged.push(cand);
            }
        }
        if merged.len() <= table.cliques[c1].lits.len() {
            continue;
        }
        merged.sort_unstable();
        let merged_sig = clique_sig(&merged);

        // Collect all other active modifiable clique rows subsumed by `merged`.
        let mut to_drop: Vec<usize> = Vec::new();
        for &l in &merged {
            for &c_sub in &table.lit_to_cliques[l] {
                if c_sub == c1 || !table.cliques[c_sub].can_modify {
                    continue;
                }
                let r_sub = table.cliques[c_sub].row;
                if !st.active_rows[r_sub] {
                    continue;
                }
                let sub_lits = &table.cliques[c_sub].lits;
                if sub_lits.len() > merged.len()
                    || (merged_sig & table.cliques[c_sub].sig) != table.cliques[c_sub].sig
                {
                    continue;
                }
                work += sub_lits.len();
                if is_sorted_subset(sub_lits, &merged) {
                    to_drop.push(r_sub);
                }
            }
        }
        to_drop.sort_unstable();
        to_drop.dedup();
        if to_drop.is_empty() {
            continue;
        }

        write_clique_row(st, r1, &merged);
        for &r_sub in &to_drop {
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
        changed = true;
    }

    changed
}

fn write_clique_row(st: &mut PresolveState<'_>, row: usize, lits: &[usize]) {
    let mut cols = Vec::with_capacity(lits.len());
    let mut vals = Vec::with_capacity(lits.len());
    let mut rhs = 1.0_f64;
    for &l in lits {
        cols.push(lit_var(l));
        if lit_is_neg(l) {
            vals.push(-1.0);
            rhs -= 1.0;
        } else {
            vals.push(1.0);
        }
    }
    st.row_cols[row] = cols;
    st.row_vals[row] = vals;
    st.row_lhs[row] = f64::NEG_INFINITY;
    st.row_rhs[row] = rhs;
    st.check_row_paranoia(row, "presolve_clique_merge_le", "presolve_clique_merge_ge");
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
                    vals: vec![1.0, 1.0, 1.0],
                },
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0, 3.0], 1e-6);
        let pre = presolve_mip(&prob, Some(&dbg));
        assert!(
            pre.reduced.rows.len() <= 3,
            "expected clique merge + VUB agg to collapse 7 rows to <=3, got {}",
            pre.reduced.rows.len()
        );
        let out = solve_mip(&prob, &SolveConfig::default());
        assert!(
            (out.stats.primal_bound.unwrap_or(f64::NAN) - 3.0).abs() < 1e-9,
            "got status={:?} primal={:?} dual={:?} sol={:?}",
            out.stats.status,
            out.stats.primal_bound,
            out.stats.dual_bound,
            out.solution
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
        assert!(!st.active_rows[0]);
        assert!((st.lb[0] - 0.0).abs() < 1e-9);
        assert!((st.ub[0] - 20.0).abs() < 1e-9);

        let pre_dbg = presolve_mip(&prob, Some(&dbg));
        let pre_none = presolve_mip(&prob, None);
        assert_eq!(pre_dbg.status, pre_none.status);
        assert_eq!(pre_dbg.reduced.rows.len(), 0);
        assert!((pre_dbg.orig_lb[0] - 0.0).abs() < 1e-9);
    }

    #[test]
    fn clique_implication_contradiction_fixes_impossible_binary() {
        // ex9 pattern: x0 <= y0, x0 <= y1, and y0 + y1 <= 1 => x0 MUST be 0!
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
        let pre = presolve_mip(&prob, Some(&dbg));
        assert_eq!(pre.map.fixed_values[0], Some(0.0));
        let out = solve_mip(&prob, &SolveConfig::default());
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - 0.0).abs() < 1e-9);
    }
}

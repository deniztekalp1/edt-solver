use crate::budget::Budget;
use crate::conflict_graph::{BinLit, BinaryConflictGraph, ConflictScope};
use crate::index::ColIdx;
use crate::presolve::clique_strengthen_card::{
    CardIndex, extract_uniform_clique, has_duplicate_col, is_lit_fixed_false, is_lit_fixed_true,
    propagate_conditional_cardinality,
};
use crate::presolve::cliques::is_unfixed_bin01;
use crate::presolve::state::{PassResult, PresolveState};
use crate::presolve::{BOUND_TOL, MAX_EXPORTED_BINARY_CONFLICTS};

const MAX_EXTRACT_WORK: usize = 4_000_000;
const INTERSECT_WORK_LIMIT: usize = 8_192;
const MAX_ADD_PER_ROW: usize = 64;
const MAX_TOTAL_ADDITIONS: usize = 32_768;
const MAX_STAGE3_WORK: usize = 4_000_000;

struct Stage1Data {
    graph: BinaryConflictGraph,
    card_index: CardIndex,
    sp_cliques: Vec<Vec<BinLit>>,
    mod_cliques: Vec<(usize, Vec<BinLit>)>,
}

pub(super) fn run_clique_strengthen_presolve(
    st: &mut PresolveState<'_>,
    budget: Budget,
) -> PassResult {
    let n = st.num_vars();
    let m = st.active_rows.len();
    if n < 2 || m == 0 {
        return PassResult::Unchanged;
    }
    let unfixed_bins = (0..n).filter(|&j| is_unfixed_bin01(st, j)).count();
    if unfixed_bins < 2 || !st.active_rows.iter().any(|&a| a) {
        return PassResult::Unchanged;
    }

    let Some(mut data) = build_stage1(st, budget) else {
        return PassResult::Unchanged;
    };
    data.graph.finalize(true);

    let mut changed = match apply_forced_zeros(st, data.graph.forced_zero(), "presolve_clq_str_f0")
    {
        PassResult::Infeasible => return PassResult::Infeasible,
        PassResult::Changed => true,
        PassResult::Unchanged => false,
    };

    if budget.is_time_exceeded() {
        return if changed {
            PassResult::Changed
        } else {
            PassResult::Unchanged
        };
    }

    let prop = propagate_conditional_cardinality(st, &data.graph, &data.card_index, budget);
    match apply_forced_zeros(st, &prop.failed_lits, "presolve_clq_str_failed") {
        PassResult::Infeasible => return PassResult::Infeasible,
        PassResult::Changed => changed = true,
        PassResult::Unchanged => {}
    }

    let mut inserted_any = false;
    for &(u, v) in &prop.new_conflicts {
        if is_unfixed_bin01(st, u.col())
            && is_unfixed_bin01(st, v.col())
            && data.graph.add_conflict(u, v)
        {
            inserted_any = true;
        }
    }
    if inserted_any {
        data.graph.finalize(true);
        match apply_forced_zeros(st, data.graph.forced_zero(), "presolve_clq_str_cl2") {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    }

    if !budget.is_time_exceeded() {
        match apply_stage3(
            st,
            &data.graph,
            &data.sp_cliques,
            &mut data.mod_cliques,
            budget,
        ) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    }

    export_new_conflicts(st, &prop.new_conflicts);
    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn build_stage1(st: &PresolveState<'_>, budget: Budget) -> Option<Stage1Data> {
    let n = st.num_vars();
    let m = st.active_rows.len();
    let mut graph = BinaryConflictGraph::new(n, ConflictScope::Global);
    let is_bin = |j: usize| is_unfixed_bin01(st, j);
    graph.ingest_binary_conflicts(&st.orig_conflicts, is_bin);
    graph.ingest_binary_conflicts(&st.impl_conflicts, is_bin);
    graph.ingest_binary_conflicts(&st.clique_conflicts, is_bin);

    let mut card_index = CardIndex::new(graph.num_lits);
    let mut sp_cliques: Vec<Vec<BinLit>> = Vec::new();
    let mut mod_cliques: Vec<(usize, Vec<BinLit>)> = Vec::new();
    let mut extract_work_rem = MAX_EXTRACT_WORK;
    let mut pos_terms: Vec<(usize, f64)> = Vec::new();
    let mut neg_terms: Vec<(usize, f64)> = Vec::new();

    for i in 0..m {
        if i.is_multiple_of(4096) && budget.is_time_exceeded() {
            return None;
        }
        if !st.active_rows[i] {
            continue;
        }
        pos_terms.clear();
        for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
            if !st.substituted[j] && a != 0.0 {
                pos_terms.push((j, a));
            }
        }
        if pos_terms.is_empty() || has_duplicate_col(&pos_terms) {
            continue;
        }
        let has_rhs = st.row_rhs[i].is_finite();
        let has_lhs = st.row_lhs[i].is_finite();
        let row_span = if has_rhs && has_lhs {
            (st.row_rhs[i] - st.row_lhs[i]).abs()
        } else {
            f64::INFINITY
        };

        if has_rhs {
            let had_budget = extract_work_rem > 0;
            if had_budget {
                graph.extract_from_row_terms(
                    &pos_terms,
                    st.row_rhs[i],
                    is_bin,
                    &st.lb,
                    &st.ub,
                    &mut extract_work_rem,
                );
            }
            card_index.try_extract_side(st, &graph, &pos_terms, st.row_rhs[i], had_budget);
            if let Some((lits, scale)) = extract_uniform_clique(st, &pos_terms, st.row_rhs[i]) {
                let eq_tol = (1e-10 * scale).min(1e-9);
                if has_lhs && row_span <= eq_tol {
                    sp_cliques.push(lits);
                } else if !has_lhs {
                    mod_cliques.push((i, lits));
                }
            }
        }
        if has_lhs {
            neg_terms.clear();
            neg_terms.extend(pos_terms.iter().map(|&(c, a)| (c, -a)));
            let had_budget = extract_work_rem > 0;
            if had_budget {
                graph.extract_from_row_terms(
                    &neg_terms,
                    -st.row_lhs[i],
                    is_bin,
                    &st.lb,
                    &st.ub,
                    &mut extract_work_rem,
                );
            }
            card_index.try_extract_side(st, &graph, &neg_terms, -st.row_lhs[i], had_budget);
            if let Some((lits, scale)) = extract_uniform_clique(st, &neg_terms, -st.row_lhs[i]) {
                let eq_tol = (1e-10 * scale).min(1e-9);
                if has_rhs && row_span <= eq_tol {
                    sp_cliques.push(lits);
                } else if !has_rhs {
                    mod_cliques.push((i, lits));
                }
            }
        }
    }

    let used = MAX_EXTRACT_WORK.saturating_sub(extract_work_rem);
    crate::work::add(used.max(1) as u64);

    if graph.is_empty() && card_index.rows.is_empty() && sp_cliques.is_empty() {
        return None;
    }
    Some(Stage1Data {
        graph,
        card_index,
        sp_cliques,
        mod_cliques,
    })
}

fn apply_stage3(
    st: &mut PresolveState<'_>,
    graph: &BinaryConflictGraph,
    sp_cliques: &[Vec<BinLit>],
    mod_cliques: &mut [(usize, Vec<BinLit>)],
    budget: Budget,
) -> PassResult {
    let mut work = 0usize;
    let mut changed = match apply_sp_fixings(st, graph, sp_cliques, budget, &mut work) {
        PassResult::Infeasible => return PassResult::Infeasible,
        PassResult::Changed => true,
        PassResult::Unchanged => false,
    };
    if !budget.is_time_exceeded() {
        match strengthen_le_cliques(st, graph, mod_cliques, budget, &mut work) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    }
    crate::work::add(work.max(1) as u64);
    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn apply_sp_fixings(
    st: &mut PresolveState<'_>,
    graph: &BinaryConflictGraph,
    sp_cliques: &[Vec<BinLit>],
    budget: Budget,
    work: &mut usize,
) -> PassResult {
    let mut changed = false;
    let mut common: Vec<BinLit> = Vec::new();
    let mut cur_lits: Vec<BinLit> = Vec::new();

    for (idx, sp) in sp_cliques.iter().enumerate() {
        if *work >= MAX_STAGE3_WORK || (idx.is_multiple_of(512) && budget.is_time_exceeded()) {
            break;
        }
        match filter_clique_lits(st, sp, &mut cur_lits) {
            FilteredClique::Infeasible => return PassResult::Infeasible,
            FilteredClique::HasOne => {
                match apply_forced_zeros(st, &cur_lits, "presolve_clq_sp_one") {
                    PassResult::Infeasible => return PassResult::Infeasible,
                    PassResult::Changed => changed = true,
                    PassResult::Unchanged => {}
                }
            }
            FilteredClique::AllZero if cur_lits.is_empty() => return PassResult::Infeasible,
            FilteredClique::AllZero if cur_lits.len() == 1 => {
                match fix_lit_zero(st, cur_lits[0].negated(), "presolve_clq_sp_unit") {
                    PassResult::Infeasible => return PassResult::Infeasible,
                    PassResult::Changed => changed = true,
                    PassResult::Unchanged => {}
                }
            }
            FilteredClique::AllZero => {
                graph.intersect_conflicts(&cur_lits, INTERSECT_WORK_LIMIT, &mut common);
                *work += cur_lits.len() + common.len();
                if has_complementary_pair(&common) {
                    return PassResult::Infeasible;
                }
                match apply_forced_zeros(st, &common, "presolve_clq_sp_fix") {
                    PassResult::Infeasible => return PassResult::Infeasible,
                    PassResult::Changed => changed = true,
                    PassResult::Unchanged => {}
                }
            }
        }
    }
    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn strengthen_le_cliques(
    st: &mut PresolveState<'_>,
    graph: &BinaryConflictGraph,
    mod_cliques: &mut [(usize, Vec<BinLit>)],
    budget: Budget,
    work: &mut usize,
) -> PassResult {
    mod_cliques.sort_unstable_by(|a, b| a.1.len().cmp(&b.1.len()).then_with(|| a.0.cmp(&b.0)));
    let mut changed = false;
    let mut total_additions = 0usize;
    let mut common: Vec<BinLit> = Vec::new();
    let mut cur_lits: Vec<BinLit> = Vec::new();
    let mut cands: Vec<BinLit> = Vec::new();

    for (idx, (row, orig_lits)) in mod_cliques.iter().enumerate() {
        let row = *row;
        if *work >= MAX_STAGE3_WORK || (idx.is_multiple_of(512) && budget.is_time_exceeded()) {
            break;
        }
        if !st.active_rows[row] {
            continue;
        }
        match filter_clique_lits(st, orig_lits, &mut cur_lits) {
            FilteredClique::Infeasible => return PassResult::Infeasible,
            FilteredClique::HasOne => {
                match apply_forced_zeros(st, &cur_lits, "presolve_clq_le_one") {
                    PassResult::Infeasible => return PassResult::Infeasible,
                    PassResult::Changed => changed = true,
                    PassResult::Unchanged => {}
                }
                continue;
            }
            FilteredClique::AllZero if cur_lits.len() < 2 => continue,
            FilteredClique::AllZero => {}
        }

        graph.intersect_conflicts(&cur_lits, INTERSECT_WORK_LIMIT, &mut common);
        *work += cur_lits.len() + common.len();
        if has_complementary_pair(&common) {
            match apply_forced_zeros(st, &cur_lits, "presolve_clq_le_comp") {
                PassResult::Infeasible => return PassResult::Infeasible,
                PassResult::Changed => changed = true,
                PassResult::Unchanged => {}
            }
            continue;
        }
        if total_additions >= MAX_TOTAL_ADDITIONS || common.is_empty() {
            continue;
        }

        cands.clear();
        for &v in &common {
            if is_unfixed_bin01(st, v.col()) && !cur_lits.iter().any(|u| u.col() == v.col()) {
                cands.push(v);
            }
        }
        if cands.is_empty() {
            continue;
        }
        cands.sort_unstable_by(|&a, &b| {
            graph
                .degree_hint(b)
                .cmp(&graph.degree_hint(a))
                .then_with(|| a.index().cmp(&b.index()))
        });

        let orig_len = cur_lits.len();
        let mut extended = cur_lits.clone();
        let max_add = MAX_ADD_PER_ROW.min(MAX_TOTAL_ADDITIONS.saturating_sub(total_additions));
        for &v in &cands {
            if extended.len() - orig_len >= max_add {
                break;
            }
            if extended[orig_len..].iter().any(|u| u.col() == v.col()) {
                continue;
            }
            *work += extended.len() - orig_len;
            if extended[orig_len..].iter().all(|&u| graph.conflicts(v, u)) {
                extended.push(v);
            }
        }
        let added = extended.len() - orig_len;
        if added > 0 {
            extended.sort_unstable();
            write_strengthened_clique_row(st, row, &extended);
            st.stats.coeffs_tightened += added;
            total_additions += added;
            changed = true;
        }
    }
    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

enum FilteredClique {
    AllZero,
    HasOne,
    Infeasible,
}

fn filter_clique_lits(
    st: &PresolveState<'_>,
    orig: &[BinLit],
    out: &mut Vec<BinLit>,
) -> FilteredClique {
    out.clear();
    let mut fixed_ones = 0usize;
    for &u in orig {
        if st.substituted[u.col()] {
            continue;
        }
        if is_lit_fixed_true(st, u) {
            fixed_ones += 1;
            if fixed_ones >= 2 {
                return FilteredClique::Infeasible;
            }
        } else if !is_lit_fixed_false(st, u) && is_unfixed_bin01(st, u.col()) {
            out.push(u);
        }
    }
    if fixed_ones == 1 {
        FilteredClique::HasOne
    } else {
        FilteredClique::AllZero
    }
}

#[inline]
fn has_complementary_pair(sorted_lits: &[BinLit]) -> bool {
    sorted_lits.windows(2).any(|w| w[0].col() == w[1].col())
}

fn write_strengthened_clique_row(st: &mut PresolveState<'_>, row: usize, lits: &[BinLit]) {
    let mut cols = Vec::with_capacity(lits.len());
    let mut vals = Vec::with_capacity(lits.len());
    let mut rhs = 1.0_f64;
    for &l in lits {
        cols.push(l.col());
        if l.is_neg() {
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
    st.check_row_paranoia(
        row,
        "presolve_clique_strengthen_le",
        "presolve_clique_strengthen_ge",
    );
}

fn apply_forced_zeros(st: &mut PresolveState<'_>, lits: &[BinLit], label: &str) -> PassResult {
    let mut changed = false;
    for &lit in lits {
        match fix_lit_zero(st, lit, label) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    }
    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn fix_lit_zero(st: &mut PresolveState<'_>, lit: BinLit, label: &str) -> PassResult {
    let col = lit.col();
    if col >= st.num_vars() || st.substituted[col] {
        return PassResult::Unchanged;
    }
    let (nl, nu) = if lit.val() {
        (st.lb[col], st.ub[col].min(0.0))
    } else {
        (st.lb[col].max(1.0), st.ub[col])
    };
    if nl > nu + BOUND_TOL {
        return PassResult::Infeasible;
    }
    if (nl - st.lb[col]).abs() <= BOUND_TOL && (nu - st.ub[col]).abs() <= BOUND_TOL {
        return PassResult::Unchanged;
    }
    if let Some(dbg) = st.debug_sol.as_ref() {
        dbg.check_var_bound(ColIdx(col as u32), nl, nu, label);
    }
    st.lb[col] = nl;
    st.ub[col] = nu;
    st.stats.bounds_tightened += 1;
    PassResult::Changed
}

fn export_new_conflicts(st: &mut PresolveState<'_>, new_conflicts: &[(BinLit, BinLit)]) {
    if new_conflicts.is_empty() {
        return;
    }
    for &(u, v) in new_conflicts {
        if u.col() != v.col() && is_unfixed_bin01(st, u.col()) && is_unfixed_bin01(st, v.col()) {
            let entry = if u.col() < v.col() {
                (u.col(), u.val(), v.col(), v.val())
            } else {
                (v.col(), v.val(), u.col(), u.val())
            };
            st.clique_conflicts.push(entry);
        }
    }
    st.clique_conflicts.sort_unstable();
    st.clique_conflicts.dedup();
    st.clique_conflicts.truncate(MAX_EXPORTED_BINARY_CONFLICTS);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{LpConfig, LpProblem, LpStatus, solve_lp};
    use crate::paranoia::DebugSolution;
    use crate::presolve::{PresolveStatus, presolve_mip_with_options};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::solve::{SolveConfig, solve_mip};
    use crate::stats::SolveStatus;
    use crate::toggles::{Component, SolverToggles};

    struct Lcg(u64);
    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            self.0
        }
        fn next_usize(&mut self, bound: usize) -> usize {
            (self.next_u64() >> 16) as usize % bound
        }
        fn next_bool(&mut self) -> bool {
            (self.next_u64() & (1 << 32)) != 0
        }
    }

    fn bin(name: &str, obj: f64) -> Variable {
        Variable {
            name: name.into(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        }
    }

    fn le(name: &str, cols: Vec<u32>, vals: Vec<f64>, rhs: f64) -> ConstraintRow {
        ConstraintRow {
            name: name.into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: cols.into_iter().map(ColIdx).collect(),
            vals,
        }
    }

    fn eq(name: &str, cols: Vec<u32>, vals: Vec<f64>, rhs: f64) -> ConstraintRow {
        ConstraintRow {
            name: name.into(),
            sense: RowSense::Eq,
            lhs: rhs,
            rhs,
            cols: cols.into_iter().map(ColIdx).collect(),
            vals,
        }
    }

    fn feasible_assignments_mip(prob: &MipProblem) -> Vec<u32> {
        let n = prob.num_vars();
        let mut out = Vec::new();
        for mask in 0u32..(1u32 << n) {
            let mut ok = true;
            for (j, var) in prob.vars.iter().enumerate().take(n) {
                let x = f64::from((mask >> j) & 1);
                if x < var.lb - 1e-6 || x > var.ub + 1e-6 {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            for row in &prob.rows {
                let act: f64 = row
                    .cols
                    .iter()
                    .zip(&row.vals)
                    .map(|(&c, &a)| a * f64::from((mask >> c.as_usize()) & 1))
                    .sum();
                if (row.lhs.is_finite() && act < row.lhs - 1e-6)
                    || (row.rhs.is_finite() && act > row.rhs + 1e-6)
                {
                    ok = false;
                    break;
                }
            }
            if ok {
                out.push(mask);
            }
        }
        out
    }

    fn feasible_assignments_state(st: &PresolveState<'_>) -> Vec<u32> {
        let n = st.num_vars();
        let mut out = Vec::new();
        for mask in 0u32..(1u32 << n) {
            let mut ok = true;
            for j in 0..n {
                let x = f64::from((mask >> j) & 1);
                if x < st.lb[j] - 1e-6 || x > st.ub[j] + 1e-6 {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            for i in 0..st.active_rows.len() {
                if !st.active_rows[i] {
                    continue;
                }
                let act: f64 = st.row_cols[i]
                    .iter()
                    .zip(&st.row_vals[i])
                    .map(|(&c, &a)| a * f64::from((mask >> c) & 1))
                    .sum();
                if (st.row_lhs[i].is_finite() && act < st.row_lhs[i] - 1e-6)
                    || (st.row_rhs[i].is_finite() && act > st.row_rhs[i] + 1e-6)
                {
                    ok = false;
                    break;
                }
            }
            if ok {
                out.push(mask);
            }
        }
        out
    }

    fn lp_opt_val(prob: &MipProblem) -> f64 {
        let lp = LpProblem::from_mip(prob, None, None);
        let sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        sol.obj_value
    }

    fn gen_random_binary_model(rng: &mut Lcg, seed: usize) -> MipProblem {
        let n = 5 + rng.next_usize(4);
        let vars: Vec<Variable> = (0..n).map(|j| bin(&format!("x{j}"), 1.0)).collect();
        let clique_rich = seed >= 200;
        let num_rows = if clique_rich {
            5 + rng.next_usize(6)
        } else {
            4 + rng.next_usize(7)
        };
        let mut rows = Vec::with_capacity(num_rows);
        for r in 0..num_rows {
            let kind = if clique_rich {
                match rng.next_usize(5) {
                    0..=2 => 0,
                    3 => 5,
                    _ => 4,
                }
            } else {
                rng.next_usize(6)
            };
            let max_len = if kind <= 1 { 2 } else { (n - 1).min(4) };
            let len = if kind <= 1 {
                2 + rng.next_usize(2)
            } else {
                2 + rng.next_usize(max_len.saturating_sub(1).max(1))
            };
            let mut cols: Vec<usize> = (0..n).collect();
            for k in 0..len {
                let swap = k + rng.next_usize(n - k);
                cols.swap(k, swap);
            }
            cols.truncate(len);
            cols.sort_unstable();
            let mut vals = Vec::with_capacity(len);
            let mut shift = 0.0_f64;
            for _ in 0..len {
                let w = if kind == 4 {
                    (1 + rng.next_usize(3)) as f64
                } else {
                    1.0
                };
                if rng.next_bool() {
                    vals.push(w);
                } else {
                    vals.push(-w);
                    shift -= w;
                }
            }
            let c_u32: Vec<u32> = cols.iter().map(|&c| c as u32).collect();
            let row = match kind {
                0 | 1 => le(&format!("c{r}"), c_u32, vals, 1.0 + shift),
                2 => eq(&format!("e{r}"), c_u32, vals, 1.0 + shift),
                3 => ConstraintRow {
                    name: format!("g{r}"),
                    sense: RowSense::Ge,
                    lhs: 1.0 - shift,
                    rhs: f64::INFINITY,
                    cols: cols.iter().map(|&c| ColIdx(c as u32)).collect(),
                    vals: vals.iter().map(|&v| -v).collect(),
                },
                4 => le(
                    &format!("p{r}"),
                    c_u32,
                    vals,
                    (2 + rng.next_usize(3)) as f64 + shift,
                ),
                _ => {
                    let k = 1 + rng.next_usize(len.max(2) - 1);
                    le(&format!("k{r}"), c_u32, vals, k as f64 + shift)
                }
            };
            rows.push(row);
        }
        MipProblem::new(
            format!("rand_clq_{seed}"),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn exhaustive_random_binary_models_preserve_feasible_set_and_fire() {
        let mut rng = Lcg(0xC110_57E4_2026_0001);
        let mut fired_coeffs = 0usize;
        let mut fired_bounds = 0usize;
        let mut fired_infeas = 0usize;

        for seed in 0..350usize {
            let prob = gen_random_binary_model(&mut rng, seed);
            let n = prob.num_vars();
            let before = feasible_assignments_mip(&prob);
            let dbg = before.first().map(|&mask| {
                let vals: Vec<f64> = (0..n).map(|j| f64::from((mask >> j) & 1)).collect();
                DebugSolution::new(vals, 1e-6)
            });
            let Ok(mut st) = PresolveState::init(&prob, dbg.as_ref()) else {
                assert_eq!(before, [] as [u32; 0]);
                continue;
            };
            let res = run_clique_strengthen_presolve(&mut st, Budget::unbounded());
            match res {
                PassResult::Infeasible => {
                    assert_eq!(
                        before,
                        [] as [u32; 0],
                        "seed {seed}: false INFEASIBLE; feasible masks = {before:?}"
                    );
                    fired_infeas += 1;
                }
                PassResult::Changed | PassResult::Unchanged => {
                    let after = feasible_assignments_state(&st);
                    assert_eq!(
                        before, after,
                        "seed {seed}: feasible set changed!\nbefore={before:?}\nafter={after:?}"
                    );
                    if st.stats.coeffs_tightened > 0 {
                        fired_coeffs += 1;
                    }
                    if st.stats.bounds_tightened > 0 {
                        fired_bounds += 1;
                    }
                }
            }
        }
        assert!(
            fired_coeffs >= 10,
            "expected clique row strengthening to fire frequently, got {fired_coeffs}"
        );
        assert!(
            fired_bounds + fired_infeas >= 10,
            "expected bound fixings / infeasibility to fire frequently, got bounds={fired_bounds}, infeas={fired_infeas}"
        );
    }

    #[test]
    fn synthetic_triangle_clique_strengthens_lp_bound() {
        let prob = MipProblem::new(
            "triangle_clq".into(),
            "obj".into(),
            ObjSense::Maximize,
            0.0,
            vec![bin("x0", 10.0), bin("x1", 8.0), bin("x2", 5.0)],
            vec![
                le("r01", vec![0, 1], vec![1.0, 1.0], 1.0),
                le("r02", vec![0, 2], vec![1.0, 1.0], 1.0),
                le("r12", vec![1, 2], vec![1.0, 1.0], 1.0),
            ],
        );
        let lp_before = lp_opt_val(&prob);
        assert!((lp_before - 11.5).abs() < 1e-6, "got {lp_before}");

        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0], 1e-6);
        let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) else {
            return;
        };
        let res = run_clique_strengthen_presolve(&mut st, Budget::unbounded());
        assert_eq!(res, PassResult::Changed);
        assert!(st.stats.coeffs_tightened >= 1);

        let pre = st.finalize();
        assert_eq!(pre.status, PresolveStatus::Reduced);
        let lp_after = lp_opt_val(&pre.reduced);
        assert!(
            (lp_after - 10.0).abs() < 1e-6,
            "expected tightened LP bound 10.0, got {lp_after}"
        );
    }

    #[test]
    fn multihop_implication_and_conditional_cardinality_strengthen_lp() {
        let prob_mh = MipProblem::new(
            "multihop_clq".into(),
            "obj".into(),
            ObjSense::Maximize,
            0.0,
            vec![
                bin("x0", 10.0),
                bin("x1", 10.0),
                bin("x2", 10.0),
                bin("a", 0.0),
                bin("b", 0.0),
                bin("c", 0.0),
                bin("d", 0.0),
            ],
            vec![
                le("clq", vec![0, 1], vec![1.0, 1.0], 1.0),
                le("m0", vec![2, 3], vec![1.0, -1.0], 0.0),
                le("m1", vec![3, 4], vec![1.0, -1.0], 0.0),
                le("m2", vec![4, 0], vec![1.0, 1.0], 1.0),
                le("m3", vec![2, 5], vec![1.0, -1.0], 0.0),
                le("m4", vec![5, 6], vec![1.0, -1.0], 0.0),
                le("m5", vec![6, 1], vec![1.0, 1.0], 1.0),
            ],
        );
        let lp_mh_before = lp_opt_val(&prob_mh);
        assert!((lp_mh_before - 15.0).abs() < 1e-6, "got {lp_mh_before}");
        let dbg_mh = DebugSolution::new(vec![0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], 1e-6);
        let Ok(mut st_mh) = PresolveState::init(&prob_mh, Some(&dbg_mh)) else {
            return;
        };
        assert_eq!(
            run_clique_strengthen_presolve(&mut st_mh, Budget::unbounded()),
            PassResult::Changed
        );
        let lp_mh_after = lp_opt_val(&st_mh.finalize().reduced);
        assert!(
            (lp_mh_after - 10.0).abs() < 1e-6,
            "expected multi-hop strengthened LP bound 10.0, got {lp_mh_after}"
        );

        let prob_card = MipProblem::new(
            "cond_card_clq".into(),
            "obj".into(),
            ObjSense::Maximize,
            0.0,
            vec![
                bin("x0", 10.0),
                bin("x1", 10.0),
                bin("x2", 10.0),
                bin("y0", 0.0),
                bin("y1", 0.0),
            ],
            vec![
                le("clq", vec![0, 1], vec![1.0, 1.0], 1.0),
                le("i0", vec![2, 3], vec![1.0, -1.0], 0.0),
                le("i1", vec![2, 4], vec![1.0, -1.0], 0.0),
                le("c0", vec![3, 4, 0], vec![1.0, 1.0, 1.0], 2.0),
                le("c1", vec![3, 4, 1], vec![1.0, 1.0, 1.0], 2.0),
            ],
        );
        let lp_c_before = lp_opt_val(&prob_card);
        assert!((lp_c_before - 17.5).abs() < 1e-6, "got {lp_c_before}");
        let dbg_c = DebugSolution::new(vec![0.0, 0.0, 1.0, 1.0, 1.0], 1e-6);
        let Ok(mut st_c) = PresolveState::init(&prob_card, Some(&dbg_c)) else {
            return;
        };
        assert_eq!(
            run_clique_strengthen_presolve(&mut st_c, Budget::unbounded()),
            PassResult::Changed
        );
        let lp_c_after = lp_opt_val(&st_c.finalize().reduced);
        assert!(
            (lp_c_after - 10.0).abs() < 1e-6,
            "expected card-prop strengthened LP bound 10.0, got {lp_c_after}"
        );
    }

    #[test]
    fn catastrophic_cancellation_row_produces_no_false_conflicts_or_extensions() {
        for rhs in [0.0_f64, 1e-3] {
            let prob = MipProblem::new(
                "cancel_guard".into(),
                "obj".into(),
                ObjSense::Minimize,
                0.0,
                vec![
                    bin("x0", -1.0),
                    bin("x1", -1.0),
                    bin("x2", -1.0),
                    bin("x3", -1.0),
                ],
                vec![
                    le("cancel", vec![0, 1, 2], vec![1e9, -1e9, 5e-4], rhs),
                    le("clq", vec![0, 3], vec![1.0, 1.0], 1.0),
                    le("c23", vec![2, 3], vec![1.0, 1.0], 1.0),
                ],
            );
            let dbg = DebugSolution::new(vec![1.0, 1.0, 0.0, 0.0], 1e-6);
            let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) else {
                return;
            };
            let res = run_clique_strengthen_presolve(&mut st, Budget::unbounded());
            assert_ne!(res, PassResult::Infeasible);
            assert_eq!(
                st.row_cols[1].len(),
                2,
                "rhs={rhs}: catastrophic cancellation row falsely extended clq"
            );
            if rhs > 0.0 {
                let after = feasible_assignments_state(&st);
                assert!(
                    after.contains(&0b0111),
                    "rhs={rhs}: catastrophic cancellation row falsely cut off (1,1,1,0)"
                );
            }
        }
    }

    #[test]
    fn set_partitioning_eq1_zero_fixing_and_complementary_infeasibility() {
        let prob_sp = MipProblem::new(
            "sp_fix".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", 1.0), bin("x1", 2.0), bin("x2", -10.0)],
            vec![
                eq("sp", vec![0, 1], vec![1.0, 1.0], 1.0),
                le("c0", vec![2, 0], vec![1.0, 1.0], 1.0),
                le("c1", vec![2, 1], vec![1.0, 1.0], 1.0),
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0], 1e-6);
        let Ok(mut st) = PresolveState::init(&prob_sp, Some(&dbg)) else {
            return;
        };
        assert_eq!(
            run_clique_strengthen_presolve(&mut st, Budget::unbounded()),
            PassResult::Changed
        );
        assert!(st.is_fixed(2) && st.fixed_val(2).abs() < 1e-9);

        let prob_inf = MipProblem::new(
            "sp_comp_inf".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", 0.0), bin("x1", 0.0), bin("x2", 0.0)],
            vec![
                eq("sp", vec![0, 1], vec![1.0, 1.0], 1.0),
                le("c0", vec![2, 0], vec![1.0, 1.0], 1.0),
                le("c1", vec![2, 1], vec![1.0, 1.0], 1.0),
                le("c2", vec![2, 0], vec![-1.0, 1.0], 0.0),
                le("c3", vec![2, 1], vec![-1.0, 1.0], 0.0),
            ],
        );
        let Ok(mut st_inf) = PresolveState::init(&prob_inf, None) else {
            return;
        };
        assert_eq!(
            run_clique_strengthen_presolve(&mut st_inf, Budget::unbounded()),
            PassResult::Infeasible
        );

        let prob_le = MipProblem::new(
            "le_comp_fix".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", -5.0), bin("x1", -5.0), bin("x2", 1.0)],
            vec![
                le("clq", vec![0, 1], vec![1.0, 1.0], 1.0),
                le("c0", vec![2, 0], vec![1.0, 1.0], 1.0),
                le("c1", vec![2, 1], vec![1.0, 1.0], 1.0),
                le("c2", vec![2, 0], vec![-1.0, 1.0], 0.0),
                le("c3", vec![2, 1], vec![-1.0, 1.0], 0.0),
            ],
        );
        let dbg_le = DebugSolution::new(vec![0.0, 0.0, 0.0], 1e-6);
        let Ok(mut st_le) = PresolveState::init(&prob_le, Some(&dbg_le)) else {
            return;
        };
        assert_eq!(
            run_clique_strengthen_presolve(&mut st_le, Budget::unbounded()),
            PassResult::Changed
        );
        assert!(st_le.is_fixed(0) && st_le.fixed_val(0).abs() < 1e-9);
        assert!(st_le.is_fixed(1) && st_le.fixed_val(1).abs() < 1e-9);
    }

    #[test]
    fn paranoia_debug_solution_and_disable_toggle_ablation() {
        let prob = MipProblem::new(
            "toggle_ablation".into(),
            "obj".into(),
            ObjSense::Maximize,
            0.0,
            vec![
                bin("x0", 10.0),
                bin("x1", 9.0),
                bin("x2", 8.0),
                bin("y0", 1.0),
                bin("y1", 1.0),
            ],
            vec![
                le("clq", vec![0, 1], vec![1.0, 1.0], 1.0),
                le("i0", vec![2, 3], vec![1.0, -1.0], 0.0),
                le("i1", vec![2, 4], vec![1.0, -1.0], 0.0),
                le("c0", vec![3, 4, 0], vec![1.0, 1.0, 1.0], 2.0),
                le("c1", vec![3, 4, 1], vec![1.0, 1.0, 1.0], 2.0),
                le("cap", vec![3, 4, 0, 1], vec![1.0, 1.0, 1.0, 1.0], 2.0),
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0, 1.0, 0.0], 1e-6);

        let pre_on = presolve_mip_with_options(
            &prob,
            Some(&dbg),
            Budget::unbounded(),
            &SolverToggles::default(),
        );
        assert!(
            pre_on.stats.passes.contains_key("clique_strengthen"),
            "expected clique_strengthen pass to run by default"
        );

        let toggles_off = SolverToggles::from_disable_csv("clique_strengthen")
            .ok()
            .unwrap_or_default();
        assert!(!toggles_off.is_enabled(Component::CliqueStrengthen));
        let pre_off =
            presolve_mip_with_options(&prob, Some(&dbg), Budget::unbounded(), &toggles_off);
        assert!(
            !pre_off.stats.passes.contains_key("clique_strengthen"),
            "disabled clique_strengthen pass must not run"
        );

        let out_on = solve_mip(&prob, &SolveConfig::default());
        let out_off = solve_mip(
            &prob,
            &SolveConfig {
                toggles: toggles_off,
                ..SolveConfig::default()
            },
        );
        assert_eq!(out_on.stats.status, SolveStatus::Optimal);
        assert_eq!(out_off.stats.status, SolveStatus::Optimal);
        assert!(
            (out_on.stats.primal_bound.unwrap_or(f64::NAN) - 11.0).abs() < 1e-6,
            "got {:?}",
            out_on.stats.primal_bound
        );
        assert!(
            (out_off.stats.primal_bound.unwrap_or(f64::NAN) - 11.0).abs() < 1e-6,
            "got {:?}",
            out_off.stats.primal_bound
        );
    }

    #[test]
    fn uniform_clique_rejects_tiny_scale_large_excess_and_tiny_ranged_rows() {
        use crate::presolve::clique_strengthen_card::extract_uniform_clique;

        let tiny_prob = MipProblem::new(
            "tiny_scale_non_clique".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", 1.0), bin("x1", 1.0), bin("x2", 1.0)],
            vec![
                le("tiny", vec![0, 1, 2], vec![7e-11, 7e-11, 7e-11], 1.5e-10),
                ConstraintRow {
                    name: "ranged_tiny".into(),
                    sense: RowSense::Le,
                    lhs: 0.0,
                    rhs: 1e-11,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1e-11, 1e-11],
                },
                le("c0", vec![2, 0], vec![1.0, 1.0], 1.0),
                le("c1", vec![2, 1], vec![1.0, 1.0], 1.0),
            ],
        );
        let Ok(mut st_tiny) = PresolveState::init(&tiny_prob, None) else {
            return;
        };
        let terms_tiny = vec![(0, 7e-11), (1, 7e-11), (2, 7e-11)];
        assert!(extract_uniform_clique(&st_tiny, &terms_tiny, 1.5e-10).is_none());
        let terms_ranged = vec![(0, 1e-11), (1, 1e-11)];
        assert!(extract_uniform_clique(&st_tiny, &terms_ranged, 1e-11).is_none());
        let _ = run_clique_strengthen_presolve(&mut st_tiny, Budget::unbounded());
        assert!(!st_tiny.is_fixed(2));

        let large_prob = MipProblem::new(
            "large_scale_excess".into(),
            "obj".into(),
            ObjSense::Maximize,
            0.0,
            vec![
                bin("x0", 1.0),
                bin("x1", 10.0),
                bin("x2", 5.0),
                bin("x3", 1.0),
            ],
            vec![
                le(
                    "excess",
                    vec![0, 1, 3],
                    vec![1e8, 100_000_000.005, -1e8],
                    0.0,
                ),
                le("c20", vec![2, 0], vec![1.0, 1.0], 1.0),
                le("c21", vec![2, 1], vec![1.0, 1.0], 1.0),
                le("c23", vec![2, 3], vec![1.0, -1.0], 0.0),
            ],
        );
        let Ok(mut st_large) = PresolveState::init(&large_prob, None) else {
            return;
        };
        let terms_large = vec![(0, 1e8), (1, 100_000_000.005), (3, -1e8)];
        assert!(extract_uniform_clique(&st_large, &terms_large, 0.0).is_none());
        let _ = run_clique_strengthen_presolve(&mut st_large, Budget::unbounded());
        assert_eq!(st_large.row_cols[0], vec![0, 1, 3]);
        assert!((st_large.row_vals[0][1] - 100_000_000.005).abs() < 1e-12);
        assert!(st_large.row_rhs[0].abs() < 1e-12);
    }
}

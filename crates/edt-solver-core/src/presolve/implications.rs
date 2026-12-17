//! Binary implication graph and deterministic iterative Tarjan SCC closure.
//!
//! Extracts directed binary implications (`l1 -> l2`) from 2-literal cliques, 2-variable binary
//! equalities/inequalities, binary-bounded rows, and VUB/VLB rows. Runs iterative Tarjan SCC
//! for infeasibility, DAG self-contradiction fixing, and SCC binary equivalence substitution,
//! delegating root failed-literal probing and transitive implied bounds to `implications_probe`.

use crate::budget::Budget;
use crate::presolve::cliques::{is_unfixed_bin01, lit_is_neg, lit_neg, lit_pos, lit_var};
use crate::presolve::implications_probe::{
    apply_direct_lit_fixings, fix_dag_self_contradictions, probe_implication_roots,
    substitute_scc_equivalences,
};
use crate::presolve::state::{PassResult, PresolveState};
use crate::presolve::{FEAS_TOL, INT_ROUND_TOL, MAX_EXPORTED_BINARY_CONFLICTS, MAX_FINITE_BOUND};
use crate::problem::VarType;

const MAX_IMPL_EDGES: usize = 500_000;
const MAX_LIT_DEG: usize = 256;
const MAX_ROW_LEN_IMPL: usize = 512;
const MAX_PAIRWISE_ROW_BINS: usize = 16;
const MAX_IMPL_BOUNDS_PER_LIT: usize = 64;

#[derive(Debug, Clone, Copy)]
pub(super) struct ImpliedBound {
    pub(super) col: usize,
    pub(super) is_ub: bool,
    pub(super) bound: f64,
}

pub(super) struct ImplGraph {
    pub(super) adj: Vec<Vec<usize>>,
    pub(super) lit_to_cliques: Vec<Vec<usize>>,
    pub(super) num_cliques: usize,
    pub(super) imp_bounds: Vec<Vec<ImpliedBound>>,
    direct_fixings: Vec<usize>,
    edge_budget: usize,
}

impl ImplGraph {
    fn new(num_vars: usize) -> Self {
        let num_lits = 2 * num_vars;
        Self {
            adj: vec![Vec::new(); num_lits],
            lit_to_cliques: vec![Vec::new(); num_lits],
            num_cliques: 0,
            imp_bounds: vec![Vec::new(); num_lits],
            direct_fixings: Vec::new(),
            edge_budget: MAX_IMPL_EDGES,
        }
    }

    #[inline]
    fn add_impl(&mut self, u: usize, v: usize) {
        if self.edge_budget == 0 || u == v {
            return;
        }
        if (u ^ 1) == v {
            self.direct_fixings.push(u ^ 1);
            return;
        }
        if self.adj[u].len() < MAX_LIT_DEG {
            self.adj[u].push(v);
            self.edge_budget -= 1;
        }
        let nv = v ^ 1;
        let nu = u ^ 1;
        if self.edge_budget > 0 && self.adj[nv].len() < MAX_LIT_DEG {
            self.adj[nv].push(nu);
            self.edge_budget -= 1;
        }
    }

    #[inline]
    fn add_conflict(&mut self, l1: usize, l2: usize) {
        if l1 == l2 {
            self.direct_fixings.push(l1 ^ 1);
            return;
        }
        if (l1 ^ 1) == l2 {
            return;
        }
        self.add_impl(l1, l2 ^ 1);
    }

    fn add_imp_bound(&mut self, lit: usize, col: usize, is_ub: bool, bound: f64) {
        if self.imp_bounds[lit].len() < MAX_IMPL_BOUNDS_PER_LIT {
            self.imp_bounds[lit].push(ImpliedBound { col, is_ub, bound });
        }
    }

    fn finalize_adj(&mut self) {
        for list in &mut self.adj {
            if list.len() > 1 {
                list.sort_unstable();
                list.dedup();
            }
        }
    }
}

/// Builds the binary implication graph and runs Tarjan SCC closure, equivalence substitution,
/// bounded failed-literal probing, and transitive implied-bound tightening.
pub(super) fn run_implication_presolve(st: &mut PresolveState<'_>, budget: Budget) -> PassResult {
    let n = st.num_vars();
    if n < 2 || st.active_rows.is_empty() {
        return PassResult::Unchanged;
    }

    let graph = match build_impl_graph(st, budget) {
        Ok(Some(g)) => g,
        Ok(None) => return PassResult::Unchanged,
        Err(()) => return PassResult::Infeasible,
    };

    let mut changed =
        match apply_direct_lit_fixings(st, &graph.direct_fixings, "presolve_impl_2var") {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => true,
            PassResult::Unchanged => false,
        };

    if budget.is_time_exceeded() {
        export_impl_conflicts(st, &graph);
        return if changed {
            PassResult::Changed
        } else {
            PassResult::Unchanged
        };
    }

    let (comp, num_sccs) = tarjan_scc_iterative(&graph.adj);
    for j in 0..n {
        if is_unfixed_bin01(st, j) && comp[lit_pos(j)] == comp[lit_neg(j)] {
            return PassResult::Infeasible;
        }
    }

    match fix_dag_self_contradictions(st, &graph.adj, &comp, num_sccs, budget) {
        PassResult::Infeasible => return PassResult::Infeasible,
        PassResult::Changed => changed = true,
        PassResult::Unchanged => {}
    }

    if !budget.is_time_exceeded() && substitute_scc_equivalences(st, &comp, num_sccs, budget) {
        changed = true;
    }

    if changed || budget.is_time_exceeded() {
        export_impl_conflicts(st, &graph);
        return if changed {
            PassResult::Changed
        } else {
            PassResult::Unchanged
        };
    }

    let res = probe_implication_roots(st, &graph, budget);
    if res != PassResult::Infeasible {
        export_impl_conflicts(st, &graph);
    }
    res
}

fn export_impl_conflicts(st: &mut PresolveState<'_>, graph: &ImplGraph) {
    st.impl_conflicts.clear();
    for (u, nbrs) in graph.adj.iter().enumerate() {
        if st.impl_conflicts.len() >= MAX_EXPORTED_BINARY_CONFLICTS {
            break;
        }
        let c0 = lit_var(u);
        if !is_unfixed_bin01(st, c0) {
            continue;
        }
        let v0 = !lit_is_neg(u);
        for &v in nbrs {
            let c1 = lit_var(v);
            if c0 >= c1 || !is_unfixed_bin01(st, c1) {
                continue;
            }
            // Directed implication `u -> v` forbids `(u == true && v == false)`.
            st.impl_conflicts.push((c0, v0, c1, lit_is_neg(v)));
            if st.impl_conflicts.len() >= MAX_EXPORTED_BINARY_CONFLICTS {
                break;
            }
        }
    }
}

fn build_impl_graph(st: &PresolveState<'_>, budget: Budget) -> Result<Option<ImplGraph>, ()> {
    let n = st.num_vars();
    let m = st.active_rows.len();
    let mut g = ImplGraph::new(n);

    for &(c0, v0, c1, v1) in &st.orig_conflicts {
        if is_unfixed_bin01(st, c0) && is_unfixed_bin01(st, c1) {
            let l0 = if v0 { lit_pos(c0) } else { lit_neg(c0) };
            let l1 = if v1 { lit_pos(c1) } else { lit_neg(c1) };
            g.add_conflict(l0, l1);
        }
    }

    let mut unfixed: Vec<(usize, f64)> = Vec::with_capacity(MAX_ROW_LEN_IMPL);
    for i in 0..m {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return Ok(None);
        }
        if !st.active_rows[i] {
            continue;
        }
        unfixed.clear();
        let mut shift = 0.0_f64;
        let mut too_long = false;
        for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
            if a.abs() <= 1e-13 || st.substituted[j] {
                continue;
            }
            if st.is_fixed(j) {
                shift += a * st.fixed_val(j);
                continue;
            }
            if unfixed.len() >= MAX_ROW_LEN_IMPL {
                too_long = true;
                break;
            }
            unfixed.push((j, a));
        }
        if too_long || unfixed.len() < 2 {
            continue;
        }
        dedup_row_terms(&mut unfixed);
        if unfixed.len() < 2 {
            continue;
        }

        let lhs = if st.row_lhs[i].is_finite() {
            st.row_lhs[i] - shift
        } else {
            f64::NEG_INFINITY
        };
        let rhs = if st.row_rhs[i].is_finite() {
            st.row_rhs[i] - shift
        } else {
            f64::INFINITY
        };

        if unfixed.len() == 2 {
            let (c0, a0) = unfixed[0];
            let (c1, a1) = unfixed[1];
            let b0 = is_unfixed_bin01(st, c0);
            let b1 = is_unfixed_bin01(st, c1);
            if b0 && b1 {
                extract_two_bin_row(&mut g, (c0, a0), (c1, a1), (lhs, rhs))?;
            } else if b0 != b1 {
                let (b_col, a_b, z_col, a_z) = if b0 {
                    (c0, a0, c1, a1)
                } else {
                    (c1, a1, c0, a0)
                };
                extract_bin_vub_bounds(st, &mut g, (b_col, a_b), (z_col, a_z), (lhs, rhs));
            }
        } else {
            if rhs.is_finite() {
                extract_multi_bin_side(st, &mut g, &unfixed, 1.0, rhs);
            }
            if lhs.is_finite() {
                extract_multi_bin_side(st, &mut g, &unfixed, -1.0, -lhs);
            }
        }
    }

    let has_content = !g.direct_fixings.is_empty()
        || g.adj.iter().any(|l| !l.is_empty())
        || g.imp_bounds.iter().any(|l| !l.is_empty());
    if !has_content {
        return Ok(None);
    }
    g.finalize_adj();
    Ok(Some(g))
}

fn dedup_row_terms(unfixed: &mut Vec<(usize, f64)>) {
    unfixed.sort_unstable_by_key(|&(c, _)| c);
    let mut w = 0usize;
    for idx in 0..unfixed.len() {
        let (c, a) = unfixed[idx];
        if w > 0 && unfixed[w - 1].0 == c {
            unfixed[w - 1].1 += a;
            if unfixed[w - 1].1.abs() <= 1e-13 {
                w -= 1;
            }
        } else {
            unfixed[w] = (c, a);
            w += 1;
        }
    }
    unfixed.truncate(w);
}

fn extract_two_bin_row(
    g: &mut ImplGraph,
    t0: (usize, f64),
    t1: (usize, f64),
    bounds: (f64, f64),
) -> Result<(), ()> {
    let ((c0, a0), (c1, a1)) = (t0, t1);
    let (lhs, rhs) = bounds;
    let scale = 1.0
        + a0.abs()
        + a1.abs()
        + if lhs.is_finite() { lhs.abs() } else { 0.0 }
        + if rhs.is_finite() { rhs.abs() } else { 0.0 };
    let tol = 1e-6 * scale;

    let mut feas = [true; 4];
    let mut feas_cnt = 0usize;
    for (idx, &(v0, v1)) in [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]
        .iter()
        .enumerate()
    {
        let act = a0 * v0 + a1 * v1;
        if (rhs.is_finite() && act > rhs + tol) || (lhs.is_finite() && act < lhs - tol) {
            feas[idx] = false;
        } else {
            feas_cnt += 1;
        }
    }

    match feas_cnt {
        0 => return Err(()),
        1 => {
            let idx = feas.iter().position(|&f| f).unwrap_or(0);
            g.direct_fixings.push(if (idx & 2) != 0 {
                lit_pos(c0)
            } else {
                lit_neg(c0)
            });
            g.direct_fixings.push(if (idx & 1) != 0 {
                lit_pos(c1)
            } else {
                lit_neg(c1)
            });
        }
        2 => {
            let c0_zero = feas[0] || feas[1];
            let c0_one = feas[2] || feas[3];
            let c1_zero = feas[0] || feas[2];
            let c1_one = feas[1] || feas[3];
            if !c0_zero {
                g.direct_fixings.push(lit_pos(c0));
            } else if !c0_one {
                g.direct_fixings.push(lit_neg(c0));
            }
            if !c1_zero {
                g.direct_fixings.push(lit_pos(c1));
            } else if !c1_one {
                g.direct_fixings.push(lit_neg(c1));
            }
            if c0_zero && c0_one && c1_zero && c1_one {
                if feas[0] && feas[3] {
                    g.add_impl(lit_pos(c0), lit_pos(c1));
                    g.add_impl(lit_pos(c1), lit_pos(c0));
                } else {
                    g.add_impl(lit_pos(c0), lit_neg(c1));
                    g.add_impl(lit_neg(c1), lit_pos(c0));
                }
            }
        }
        3 => {
            let forb = feas.iter().position(|&f| !f).unwrap_or(0);
            let l0 = if (forb & 2) != 0 {
                lit_pos(c0)
            } else {
                lit_neg(c0)
            };
            let l1 = if (forb & 1) != 0 {
                lit_pos(c1)
            } else {
                lit_neg(c1)
            };
            g.add_conflict(l0, l1);
        }
        _ => {}
    }
    Ok(())
}

fn extract_bin_vub_bounds(
    st: &PresolveState<'_>,
    g: &mut ImplGraph,
    bin_term: (usize, f64),
    z_term: (usize, f64),
    row_bounds: (f64, f64),
) {
    let (b_col, a_b) = bin_term;
    let (z_col, a_z) = z_term;
    let (lhs, rhs) = row_bounds;
    if a_z.abs() < 1e-9 || !a_z.is_finite() {
        return;
    }
    let z_is_int = matches!(st.var_types[z_col], VarType::Binary | VarType::Integer);

    let mut add_side = |sign: f64, side_rhs: f64| {
        let ab = sign * a_b;
        let az = sign * a_z;
        for &(val_b, lit) in &[(0.0_f64, lit_neg(b_col)), (1.0_f64, lit_pos(b_col))] {
            let mut bnd = (side_rhs - ab * val_b) / az;
            if !bnd.is_finite() || bnd.abs() > MAX_FINITE_BOUND {
                continue;
            }
            if az > 0.0 {
                if z_is_int {
                    bnd = (bnd + INT_ROUND_TOL).floor();
                }
                if bnd < st.lb[z_col] - FEAS_TOL * (1.0 + st.lb[z_col].abs()) {
                    g.direct_fixings.push(lit ^ 1);
                } else if !st.ub[z_col].is_finite()
                    || bnd < st.ub[z_col] - 1e-7 * (1.0 + st.ub[z_col].abs())
                {
                    g.add_imp_bound(lit, z_col, true, bnd);
                }
            } else {
                if z_is_int {
                    bnd = (bnd - INT_ROUND_TOL).ceil();
                }
                if bnd > st.ub[z_col] + FEAS_TOL * (1.0 + st.ub[z_col].abs()) {
                    g.direct_fixings.push(lit ^ 1);
                } else if !st.lb[z_col].is_finite()
                    || bnd > st.lb[z_col] + 1e-7 * (1.0 + st.lb[z_col].abs())
                {
                    g.add_imp_bound(lit, z_col, false, bnd);
                }
            }
        }
    };

    if rhs.is_finite() {
        add_side(1.0, rhs);
    }
    if lhs.is_finite() {
        add_side(-1.0, -lhs);
    }
}

fn extract_multi_bin_side(
    st: &PresolveState<'_>,
    g: &mut ImplGraph,
    unfixed: &[(usize, f64)],
    sign: f64,
    raw_rhs: f64,
) {
    let mut fin_min = 0.0_f64;
    let mut all_bin = true;
    let mut bin_terms: Vec<(f64, usize)> = Vec::new();
    let mut max_abs = raw_rhs.abs();

    for &(j, a_raw) in unfixed {
        let a = sign * a_raw;
        max_abs = max_abs.max(a.abs());
        if is_unfixed_bin01(st, j) {
            if a > 0.0 {
                bin_terms.push((a, lit_pos(j)));
            } else {
                fin_min += a;
                bin_terms.push((-a, lit_neg(j)));
            }
        } else {
            all_bin = false;
            let tmin = if a > 0.0 { a * st.lb[j] } else { a * st.ub[j] };
            if !tmin.is_finite() {
                return;
            }
            fin_min += tmin;
        }
    }
    if bin_terms.len() < 2 {
        return;
    }

    let slack = raw_rhs - fin_min;
    if !slack.is_finite() {
        return;
    }
    let tol = 1e-6 * (1.0 + max_abs + slack.abs());

    if all_bin && slack > 1e-9 && bin_terms.iter().all(|&(c, _)| (c - slack).abs() <= tol) {
        let cid = g.num_cliques;
        g.num_cliques += 1;
        for &(_, l) in &bin_terms {
            g.lit_to_cliques[l].push(cid);
        }
        if bin_terms.len() <= MAX_PAIRWISE_ROW_BINS {
            for p in 0..bin_terms.len() {
                for q in (p + 1)..bin_terms.len() {
                    g.add_conflict(bin_terms[p].1, bin_terms[q].1);
                }
            }
        }
        return;
    }

    if bin_terms.len() > MAX_PAIRWISE_ROW_BINS || g.edge_budget == 0 {
        return;
    }
    bin_terms.sort_by(|a, b| b.0.total_cmp(&a.0));
    if bin_terms[0].0 + bin_terms[1].0 <= slack + tol {
        return;
    }
    for p in 0..bin_terms.len() {
        if g.edge_budget == 0 {
            break;
        }
        if bin_terms[p].0 > slack + tol {
            g.direct_fixings.push(bin_terms[p].1 ^ 1);
            continue;
        }
        for q in (p + 1)..bin_terms.len() {
            if bin_terms[p].0 + bin_terms[q].0 <= slack + tol {
                break;
            }
            g.add_conflict(bin_terms[p].1, bin_terms[q].1);
        }
    }
}

/// Deterministic iterative Tarjan SCC algorithm (no recursion, safe on deep chains).
/// Assigns SCC IDs in reverse topological order: any DAG edge `u -> v` has `comp[u] > comp[v]`.
fn tarjan_scc_iterative(adj: &[Vec<usize>]) -> (Vec<usize>, usize) {
    let n = adj.len();
    let mut index = vec![usize::MAX; n];
    let mut lowlink = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut comp = vec![usize::MAX; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut dfs_stack: Vec<(usize, usize)> = Vec::new();
    let mut cur_idx = 0usize;
    let mut num_sccs = 0usize;

    for start in 0..n {
        if index[start] != usize::MAX {
            continue;
        }
        index[start] = cur_idx;
        lowlink[start] = cur_idx;
        cur_idx += 1;
        on_stack[start] = true;
        tarjan_stack.push(start);
        dfs_stack.push((start, 0));

        while let Some((u, edge_i)) = dfs_stack.last_mut() {
            let u_node = *u;
            if *edge_i < adj[u_node].len() {
                let v = adj[u_node][*edge_i];
                *edge_i += 1;
                if index[v] == usize::MAX {
                    index[v] = cur_idx;
                    lowlink[v] = cur_idx;
                    cur_idx += 1;
                    on_stack[v] = true;
                    tarjan_stack.push(v);
                    dfs_stack.push((v, 0));
                } else if on_stack[v] {
                    lowlink[u_node] = lowlink[u_node].min(index[v]);
                }
            } else {
                dfs_stack.pop();
                if let Some(&(parent, _)) = dfs_stack.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[u_node]);
                }
                if lowlink[u_node] == index[u_node] {
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        comp[w] = num_sccs;
                        if w == u_node {
                            break;
                        }
                    }
                    num_sccs += 1;
                }
            }
        }
    }

    (comp, num_sccs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::paranoia::DebugSolution;
    use crate::presolve::{PresolveStatus, presolve_mip};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, Variable};
    use crate::solve::{SolveConfig, solve_mip};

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

    #[test]
    fn tarjan_scc_collapses_3_cycle_and_roundtrips_postsolve() {
        let prob = MipProblem::new(
            "scc_3cycle".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", -3.0), bin("x1", 1.0), bin("x2", -2.0)],
            vec![
                le("c01", vec![0, 1], vec![1.0, -1.0], 0.0),
                le("c12", vec![1, 2], vec![1.0, -1.0], 0.0),
                le("c20", vec![2, 0], vec![1.0, -1.0], 0.0),
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 1.0, 1.0], 1e-6);
        let init = PresolveState::init(&prob, Some(&dbg));
        assert!(init.is_ok());
        if let Ok(mut st) = init {
            assert_eq!(
                run_implication_presolve(&mut st, Budget::unbounded()),
                PassResult::Changed
            );
            assert_eq!(st.stats.vars_substituted, 2);
        }

        let pre = presolve_mip(&prob, Some(&dbg));
        assert_eq!(pre.status, PresolveStatus::Solved);
        assert_eq!(pre.fixed_solution, Some(vec![1.0, 1.0, 1.0]));

        let out = solve_mip(&prob, &SolveConfig::default());
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - (-4.0)).abs() < 1e-9);
    }

    #[test]
    fn tarjan_scc_complement_cycle_postsolve_roundtrip() {
        // x0 -> !x1 -> x2 -> x0 and !x0 -> x1 -> !x2 -> !x0 (i.e. x0 = 1 - x1 = x2)
        // coupled with an extra binary x3 so problem remains Reduced and tests PresolveMap::unmap_solution.
        let prob = MipProblem::new(
            "scc_comp_cycle".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin("x0", -5.0),
                bin("x1", -1.0),
                bin("x2", -2.0),
                bin("x3", -3.0),
            ],
            vec![
                le("r01", vec![0, 1], vec![1.0, 1.0], 1.0),    // x0 -> !x1
                le("r12", vec![1, 2], vec![-1.0, -1.0], -1.0), // !x1 -> x2
                le("r20", vec![2, 0], vec![1.0, -1.0], 0.0),   // x2 -> x0
                le("cap", vec![0, 3], vec![1.0, 1.0], 1.0),    // x0 + x3 <= 1
            ],
        );
        // Optimum: x0=1, x1=0, x2=1, x3=0 => obj = -7 (vs x0=0,x1=1,x2=0,x3=1 => obj = -4).
        let dbg = DebugSolution::new(vec![1.0, 0.0, 1.0, 0.0], 1e-6);
        let pre = presolve_mip(&prob, Some(&dbg));
        assert_ne!(pre.status, PresolveStatus::Infeasible);
        let out = solve_mip(&prob, &SolveConfig::default());
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - (-7.0)).abs() < 1e-9);
        assert!(out.solution.is_some(), "expected optimal solution");
        if let Some(sol) = out.solution {
            assert!((sol.values[0] - 1.0).abs() < 1e-9);
            assert!(sol.values[1].abs() < 1e-9);
            assert!((sol.values[2] - 1.0).abs() < 1e-9);
            assert!(sol.values[3].abs() < 1e-9);
        }
    }

    #[test]
    fn tarjan_scc_proves_same_scc_contradiction_infeasible() {
        let prob = MipProblem::new(
            "scc_unsat".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", 0.0), bin("x1", 0.0), bin("x2", 0.0)],
            vec![
                le("r0", vec![0, 1], vec![1.0, -1.0], 0.0),
                le("r1", vec![1, 0], vec![1.0, 1.0], 1.0),
                le("r2", vec![0, 2], vec![-1.0, -1.0], -1.0),
                le("r3", vec![2, 0], vec![1.0, -1.0], 0.0),
            ],
        );
        let init = PresolveState::init(&prob, None);
        assert!(init.is_ok());
        if let Ok(mut st) = init {
            assert_eq!(
                run_implication_presolve(&mut st, Budget::unbounded()),
                PassResult::Infeasible
            );
        }
    }

    #[test]
    fn tarjan_dag_reachability_fixes_failed_literal_in_chain() {
        let prob = MipProblem::new(
            "dag_chain_fix".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", -10.0), bin("x1", 1.0), bin("x2", 1.0)],
            vec![
                le("r0", vec![0, 1], vec![1.0, -1.0], 0.0),
                le("r1", vec![1, 2], vec![1.0, -1.0], 0.0),
                le("r2", vec![2, 0], vec![1.0, 1.0], 1.0),
            ],
        );
        let dbg = DebugSolution::new(vec![0.0, 0.0, 0.0], 1e-6);
        let init = PresolveState::init(&prob, Some(&dbg));
        assert!(init.is_ok());
        if let Ok(mut st) = init {
            assert_eq!(
                run_implication_presolve(&mut st, Budget::unbounded()),
                PassResult::Changed
            );
            assert!((st.lb[0] - 0.0).abs() < 1e-9);
            assert!((st.ub[0] - 0.0).abs() < 1e-9);
        }
    }

    #[test]
    fn transitive_implied_bounds_tighten_general_integer_var() {
        let prob = MipProblem::new(
            "trans_vub".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin("b0", 0.0),
                bin("b1", 0.0),
                Variable {
                    name: "z".into(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 10.0,
                    obj: -5.0,
                },
            ],
            vec![
                le("clq", vec![0, 1], vec![1.0, 1.0], 1.0),
                le("v0", vec![2, 0], vec![1.0, -10.0], 0.0),
                le("v1", vec![2, 1], vec![1.0, -10.0], 0.0),
            ],
        );
        let dbg = DebugSolution::new(vec![0.0, 0.0, 0.0], 1e-6);
        let init = PresolveState::init(&prob, Some(&dbg));
        assert!(init.is_ok());
        if let Ok(mut st) = init {
            assert_eq!(
                run_implication_presolve(&mut st, Budget::unbounded()),
                PassResult::Changed
            );
            assert!((st.ub[2] - 0.0).abs() < 1e-9);
        }
    }
}

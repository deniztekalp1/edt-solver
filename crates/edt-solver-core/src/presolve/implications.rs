//! Binary implication graph, iterative Tarjan SCC closure, failed-literal probing, and
//! transitive implied-bound tightening.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::cliques::{is_unfixed_bin01, lit_is_neg, lit_var};
use crate::presolve::state::{PassResult, PresolveState, lit_neg, lit_pos, next_stamp};
use crate::presolve::{
    BOUND_TOL, FEAS_TOL, INT_ROUND_TOL, MAX_EXPORTED_BINARY_CONFLICTS, MAX_FINITE_BOUND,
};
use crate::problem::VarType;
use std::collections::VecDeque;

const MAX_IMPL_EDGES: usize = 500_000;
const MAX_LIT_DEG: usize = 256;
const MAX_ROW_LEN_IMPL: usize = 512;
const MAX_PAIRWISE_ROW_BINS: usize = 16;
const MAX_IMPL_BOUNDS_PER_LIT: usize = 64;
const MAX_SCC_REACH_WORK: usize = 1_500_000;
const MAX_PROBE_ROOTS: usize = 2_048;
const MAX_PROBE_WORK: usize = 1_500_000;
const MAX_BFS_VISITS: usize = 1_024;

#[derive(Debug, Clone, Copy)]
struct ImpliedBound {
    col: usize,
    is_ub: bool,
    bound: f64,
}

struct ImplGraph {
    adj: Vec<Vec<usize>>,
    lit_to_cliques: Vec<Vec<usize>>,
    num_cliques: usize,
    imp_bounds: Vec<Vec<ImpliedBound>>,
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
        for (a, b) in [(u, v), (v ^ 1, u ^ 1)] {
            if self.edge_budget > 0 && self.adj[a].len() < MAX_LIT_DEG {
                self.adj[a].push(b);
                self.edge_budget -= 1;
            }
        }
    }

    #[inline]
    fn add_conflict(&mut self, l1: usize, l2: usize) {
        if l1 == l2 {
            self.direct_fixings.push(l1 ^ 1);
        } else if (l1 ^ 1) != l2 {
            self.add_impl(l1, l2 ^ 1);
        }
    }

    fn add_imp_bound(&mut self, lit: usize, col: usize, is_ub: bool, bound: f64) {
        if self.imp_bounds[lit].len() < MAX_IMPL_BOUNDS_PER_LIT {
            self.imp_bounds[lit].push(ImpliedBound { col, is_ub, bound });
        }
    }
}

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

    let mut changed = false;
    if !apply_direct_lit_fixings(st, &graph.direct_fixings, "presolve_impl_2var").fold(&mut changed)
    {
        return PassResult::Infeasible;
    }
    if budget.is_time_exceeded() {
        export_impl_conflicts(st, &graph);
        return PassResult::from_bool(changed);
    }

    let (comp, num_sccs) = tarjan_scc_iterative(&graph.adj);
    if (0..n).any(|j| is_unfixed_bin01(st, j) && comp[lit_pos(j)] == comp[lit_neg(j)]) {
        return PassResult::Infeasible;
    }
    if !fix_dag_self_contradictions(st, &graph.adj, &comp, num_sccs, budget).fold(&mut changed) {
        return PassResult::Infeasible;
    }
    if !budget.is_time_exceeded() {
        changed |= substitute_scc_equivalences(st, &comp, num_sccs, budget);
    }
    if changed || budget.is_time_exceeded() {
        export_impl_conflicts(st, &graph);
        return PassResult::from_bool(changed);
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
        let c0 = lit_var(u);
        if st.impl_conflicts.len() >= MAX_EXPORTED_BINARY_CONFLICTS || !is_unfixed_bin01(st, c0) {
            continue;
        }
        let v0 = !lit_is_neg(u);
        for &v in nbrs {
            let c1 = lit_var(v);
            if c0 < c1 && is_unfixed_bin01(st, c1) {
                st.impl_conflicts.push((c0, v0, c1, lit_is_neg(v)));
                if st.impl_conflicts.len() >= MAX_EXPORTED_BINARY_CONFLICTS {
                    return;
                }
            }
        }
    }
}

fn build_impl_graph(st: &PresolveState<'_>, budget: Budget) -> Result<Option<ImplGraph>, ()> {
    let mut g = ImplGraph::new(st.num_vars());
    for &(c0, v0, c1, v1) in &st.orig_conflicts {
        if is_unfixed_bin01(st, c0) && is_unfixed_bin01(st, c1) {
            g.add_conflict(
                if v0 { lit_pos(c0) } else { lit_neg(c0) },
                if v1 { lit_pos(c1) } else { lit_neg(c1) },
            );
        }
    }

    let mut unfixed = Vec::with_capacity(MAX_ROW_LEN_IMPL);
    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return Ok(None);
        }
        if !st.active_rows[i] {
            continue;
        }
        unfixed.clear();
        let (mut shift, mut too_long) = (0.0_f64, false);
        for (&j, &a) in st.row_cols[i].iter().zip(&st.row_vals[i]) {
            if a.abs() <= 1e-13 || st.substituted[j] {
                continue;
            }
            if st.is_fixed(j) {
                shift += a * st.fixed_val(j);
            } else if unfixed.len() >= MAX_ROW_LEN_IMPL {
                too_long = true;
                break;
            } else {
                unfixed.push((j, a));
            }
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
            let ((c0, a0), (c1, a1)) = (unfixed[0], unfixed[1]);
            let (b0, b1) = (is_unfixed_bin01(st, c0), is_unfixed_bin01(st, c1));
            if b0 && b1 {
                extract_two_bin_row(&mut g, (c0, a0), (c1, a1), (lhs, rhs))?;
            } else if b0 != b1 {
                let (bin_t, z_t) = if b0 {
                    ((c0, a0), (c1, a1))
                } else {
                    ((c1, a1), (c0, a0))
                };
                extract_bin_vub_bounds(st, &mut g, bin_t, z_t, (lhs, rhs));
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

    if g.direct_fixings.is_empty()
        && g.adj.iter().all(Vec::is_empty)
        && g.imp_bounds.iter().all(Vec::is_empty)
    {
        return Ok(None);
    }
    for list in &mut g.adj {
        if list.len() > 1 {
            list.sort_unstable();
            list.dedup();
        }
    }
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
    let lit = |c: usize, pos: bool| if pos { lit_pos(c) } else { lit_neg(c) };
    match feas_cnt {
        0 => return Err(()),
        1 => {
            let idx = feas.iter().position(|&f| f).unwrap_or(0);
            g.direct_fixings.push(lit(c0, (idx & 2) != 0));
            g.direct_fixings.push(lit(c1, (idx & 1) != 0));
        }
        2 => {
            let (c0_0, c0_1) = (feas[0] || feas[1], feas[2] || feas[3]);
            let (c1_0, c1_1) = (feas[0] || feas[2], feas[1] || feas[3]);
            if !c0_0 || !c0_1 {
                g.direct_fixings.push(lit(c0, c0_1));
            }
            if !c1_0 || !c1_1 {
                g.direct_fixings.push(lit(c1, c1_1));
            }
            if c0_0 && c0_1 && c1_0 && c1_1 {
                let target = lit(c1, feas[0] && feas[3]);
                g.add_impl(lit_pos(c0), target);
                g.add_impl(target, lit_pos(c0));
            }
        }
        3 => {
            let forb = feas.iter().position(|&f| !f).unwrap_or(0);
            g.add_conflict(lit(c0, (forb & 2) != 0), lit(c1, (forb & 1) != 0));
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
    let ((b_col, a_b), (z_col, a_z), (lhs, rhs)) = (bin_term, z_term, row_bounds);
    if a_z.abs() < 1e-9 || !a_z.is_finite() {
        return;
    }
    let z_is_int = matches!(st.var_types[z_col], VarType::Binary | VarType::Integer);
    for (sign, side_rhs) in [(1.0, rhs), (-1.0, -lhs)] {
        if !side_rhs.is_finite() {
            continue;
        }
        let (ab, az) = (sign * a_b, sign * a_z);
        let is_ub = az > 0.0;
        for (val_b, lit) in [(0.0_f64, lit_neg(b_col)), (1.0_f64, lit_pos(b_col))] {
            let mut bnd = (side_rhs - ab * val_b) / az;
            if !bnd.is_finite() || bnd.abs() > MAX_FINITE_BOUND {
                continue;
            }
            if z_is_int {
                bnd = if is_ub {
                    (bnd + INT_ROUND_TOL).floor()
                } else {
                    (bnd - INT_ROUND_TOL).ceil()
                };
            }
            if is_ub {
                if bnd < st.lb[z_col] - FEAS_TOL * (1.0 + st.lb[z_col].abs()) {
                    g.direct_fixings.push(lit ^ 1);
                } else if !st.ub[z_col].is_finite()
                    || bnd < st.ub[z_col] - 1e-7 * (1.0 + st.ub[z_col].abs())
                {
                    g.add_imp_bound(lit, z_col, true, bnd);
                }
            } else if bnd > st.ub[z_col] + FEAS_TOL * (1.0 + st.ub[z_col].abs()) {
                g.direct_fixings.push(lit ^ 1);
            } else if !st.lb[z_col].is_finite()
                || bnd > st.lb[z_col] + 1e-7 * (1.0 + st.lb[z_col].abs())
            {
                g.add_imp_bound(lit, z_col, false, bnd);
            }
        }
    }
}

fn extract_multi_bin_side(
    st: &PresolveState<'_>,
    g: &mut ImplGraph,
    unfixed: &[(usize, f64)],
    sign: f64,
    raw_rhs: f64,
) {
    let (mut fin_min, mut all_bin, mut max_abs) = (0.0_f64, true, raw_rhs.abs());
    let mut bin_terms = Vec::new();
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
    let slack = raw_rhs - fin_min;
    if bin_terms.len() < 2 || !slack.is_finite() {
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

/// Deterministic iterative Tarjan SCC algorithm (reverse topological SCC IDs: edge `u -> v` => `comp[u] > comp[v]`).
fn tarjan_scc_iterative(adj: &[Vec<usize>]) -> (Vec<usize>, usize) {
    let n = adj.len();
    let (mut index, mut lowlink, mut on_stack, mut comp) = (
        vec![usize::MAX; n],
        vec![0usize; n],
        vec![false; n],
        vec![usize::MAX; n],
    );
    let (mut tarjan_stack, mut dfs_stack) = (Vec::new(), Vec::new());
    let (mut cur_idx, mut num_sccs) = (0usize, 0usize);

    for start in 0..n {
        if index[start] != usize::MAX {
            continue;
        }
        index[start] = cur_idx;
        lowlink[start] = cur_idx;
        cur_idx += 1;
        on_stack[start] = true;
        tarjan_stack.push(start);
        dfs_stack.push((start, 0usize));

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

// ---------- Root failed-literal probing, DAG contradictions, and SCC substitutions ----------

struct BranchScratch {
    lit_mark: Vec<u32>,
    lit_stamp: u32,
    clique_mark: Vec<u32>,
    clique_stamp: u32,
    z_mark: Vec<u32>,
    z_stamp: u32,
    z_lb: Vec<f64>,
    z_ub: Vec<f64>,
    queue: VecDeque<usize>,
    work: usize,
}

struct BranchOutcome {
    feasible: bool,
    reached_lits: Vec<usize>,
    bounds: Vec<(usize, f64, f64)>,
}

fn expand_implication_branch(
    st: &PresolveState<'_>,
    g: &ImplGraph,
    sc: &mut BranchScratch,
    root_lit: usize,
) -> (BranchOutcome, u32) {
    let l_stamp = next_stamp(&mut sc.lit_stamp, &mut sc.lit_mark);
    let c_stamp = next_stamp(&mut sc.clique_stamp, &mut sc.clique_mark);
    let z_stamp = next_stamp(&mut sc.z_stamp, &mut sc.z_mark);
    sc.queue.clear();
    sc.lit_mark[root_lit] = l_stamp;
    sc.queue.push_back(root_lit);

    let (mut reached_lits, mut touched_z, mut feasible) = (Vec::new(), Vec::new(), true);
    while let Some(u) = sc.queue.pop_front() {
        let col = lit_var(u);
        if st.is_fixed(col)
            && (st.fixed_val(col) - if lit_is_neg(u) { 0.0 } else { 1.0 }).abs() > 0.5
        {
            feasible = false;
            break;
        }
        reached_lits.push(u);

        for &cid in &g.lit_to_cliques[u] {
            sc.work += 1;
            if sc.clique_mark[cid] == c_stamp {
                feasible = false;
                break;
            }
            sc.clique_mark[cid] = c_stamp;
        }
        if !feasible {
            break;
        }
        for &ib in &g.imp_bounds[u] {
            sc.work += 1;
            let z = ib.col;
            if sc.z_mark[z] != z_stamp {
                sc.z_mark[z] = z_stamp;
                sc.z_lb[z] = st.lb[z];
                sc.z_ub[z] = st.ub[z];
                touched_z.push(z);
            }
            if ib.is_ub {
                sc.z_ub[z] = sc.z_ub[z].min(ib.bound);
            } else {
                sc.z_lb[z] = sc.z_lb[z].max(ib.bound);
            }
            if sc.z_lb[z] > sc.z_ub[z] + BOUND_TOL {
                feasible = false;
                break;
            }
        }
        if !feasible {
            break;
        }
        if reached_lits.len() < MAX_BFS_VISITS {
            for &v in &g.adj[u] {
                sc.work += 1;
                if sc.lit_mark[v ^ 1] == l_stamp {
                    feasible = false;
                    break;
                }
                if sc.lit_mark[v] != l_stamp {
                    sc.lit_mark[v] = l_stamp;
                    sc.queue.push_back(v);
                }
            }
        }
        if !feasible || sc.work >= MAX_PROBE_WORK {
            break;
        }
    }
    let bounds = touched_z
        .into_iter()
        .map(|z| (z, sc.z_lb[z], sc.z_ub[z]))
        .collect();
    (
        BranchOutcome {
            feasible,
            reached_lits,
            bounds,
        },
        l_stamp,
    )
}

fn probe_implication_roots(
    st: &mut PresolveState<'_>,
    g: &ImplGraph,
    budget: Budget,
) -> PassResult {
    let n = st.num_vars();
    let mut cands: Vec<(usize, usize)> = (0..n)
        .filter(|&j| is_unfixed_bin01(st, j))
        .filter_map(|j| {
            let (p, q) = (lit_pos(j), lit_neg(j));
            let deg =
                g.adj[p].len() + g.adj[q].len() + g.imp_bounds[p].len() + g.imp_bounds[q].len();
            (deg > 0).then_some((j, deg))
        })
        .collect();
    if cands.is_empty() {
        return PassResult::Unchanged;
    }
    cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut sc = BranchScratch {
        lit_mark: vec![0; 2 * n],
        lit_stamp: 0,
        clique_mark: vec![0; g.num_cliques],
        clique_stamp: 0,
        z_mark: vec![0; n],
        z_stamp: 0,
        z_lb: vec![0.0; n],
        z_ub: vec![0.0; n],
        queue: VecDeque::new(),
        work: 0,
    };
    let mut changed = false;

    for &(j, _) in cands.iter().take(MAX_PROBE_ROOTS) {
        if sc.work >= MAX_PROBE_WORK || budget.is_time_exceeded() {
            break;
        }
        if !is_unfixed_bin01(st, j) {
            continue;
        }
        let (b0, _) = expand_implication_branch(st, g, &mut sc, lit_neg(j));
        let (b1, stamp1) = expand_implication_branch(st, g, &mut sc, lit_pos(j));
        let step = match (b0.feasible, b1.feasible) {
            (false, false) => PassResult::Infeasible,
            (false, true) => apply_branch_outcome(st, &b1, "presolve_impl_probe_fix1"),
            (true, false) => apply_branch_outcome(st, &b0, "presolve_impl_probe_fix0"),
            (true, true) => apply_common_branch_deductions(st, &b0, &sc, stamp1),
        };
        if !step.fold(&mut changed) {
            return PassResult::Infeasible;
        }
    }
    PassResult::from_bool(changed)
}

fn apply_branch_outcome(
    st: &mut PresolveState<'_>,
    branch: &BranchOutcome,
    label: &str,
) -> PassResult {
    let mut changed = false;
    if !apply_direct_lit_fixings(st, &branch.reached_lits, label).fold(&mut changed) {
        return PassResult::Infeasible;
    }
    for &(z, nl, nu) in &branch.bounds {
        if !apply_var_bound_tightening(st, z, nl, nu, label).fold(&mut changed) {
            return PassResult::Infeasible;
        }
    }
    PassResult::from_bool(changed)
}

fn apply_common_branch_deductions(
    st: &mut PresolveState<'_>,
    b0: &BranchOutcome,
    sc: &BranchScratch,
    stamp1: u32,
) -> PassResult {
    let common_lits: Vec<usize> = b0
        .reached_lits
        .iter()
        .copied()
        .filter(|&u| sc.lit_mark[u] == stamp1)
        .collect();
    let mut changed = false;
    if !apply_direct_lit_fixings(st, &common_lits, "presolve_impl_probe_common_lit")
        .fold(&mut changed)
    {
        return PassResult::Infeasible;
    }
    for &(z, l0, u0) in &b0.bounds {
        if sc.z_mark[z] == sc.z_stamp
            && !apply_var_bound_tightening(
                st,
                z,
                l0.min(sc.z_lb[z]),
                u0.max(sc.z_ub[z]),
                "presolve_impl_trans_bound",
            )
            .fold(&mut changed)
        {
            return PassResult::Infeasible;
        }
    }
    PassResult::from_bool(changed)
}

fn apply_direct_lit_fixings(
    st: &mut PresolveState<'_>,
    true_lits: &[usize],
    label: &str,
) -> PassResult {
    let mut changed = false;
    for &lit in true_lits {
        let col = lit_var(lit);
        if st.substituted[col] {
            continue;
        }
        let (nl, nu) = if lit_is_neg(lit) {
            (st.lb[col], st.ub[col].min(0.0))
        } else {
            (st.lb[col].max(1.0), st.ub[col])
        };
        if nl > nu + BOUND_TOL {
            return PassResult::Infeasible;
        }
        if nl > st.lb[col] + 1e-7 || nu < st.ub[col] - 1e-7 {
            if let Some(dbg) = st.debug_sol.as_ref() {
                dbg.check_var_bound(ColIdx(col as u32), nl, nu, label);
            }
            st.lb[col] = nl;
            st.ub[col] = nu;
            st.stats.bounds_tightened += 1;
            changed = true;
        }
    }
    PassResult::from_bool(changed)
}

fn apply_var_bound_tightening(
    st: &mut PresolveState<'_>,
    col: usize,
    mut nl: f64,
    mut nu: f64,
    label: &str,
) -> PassResult {
    if st.substituted[col] {
        return PassResult::Unchanged;
    }
    if matches!(st.var_types[col], VarType::Binary | VarType::Integer) {
        if nl.is_finite() && (!st.lb[col].is_finite() || nl > st.lb[col] + BOUND_TOL) {
            nl = (nl - INT_ROUND_TOL).ceil();
        }
        if nu.is_finite() && (!st.ub[col].is_finite() || nu < st.ub[col] - BOUND_TOL) {
            nu = (nu + INT_ROUND_TOL).floor();
        }
    }
    let imp_l = nl.is_finite()
        && (!st.lb[col].is_finite() || nl > st.lb[col] + 1e-7 * (1.0 + st.lb[col].abs()));
    let imp_u = nu.is_finite()
        && (!st.ub[col].is_finite() || nu < st.ub[col] - 1e-7 * (1.0 + st.ub[col].abs()));
    if !imp_l && !imp_u {
        return PassResult::Unchanged;
    }
    let (eff_l, eff_u) = (
        if imp_l { nl } else { st.lb[col] },
        if imp_u { nu } else { st.ub[col] },
    );
    if eff_l > eff_u + BOUND_TOL {
        return PassResult::Infeasible;
    }
    if let Some(dbg) = st.debug_sol.as_ref() {
        dbg.check_var_bound(ColIdx(col as u32), eff_l, eff_u, label);
    }
    st.lb[col] = eff_l;
    st.ub[col] = eff_u;
    st.stats.bounds_tightened += 1;
    PassResult::Changed
}

fn fix_dag_self_contradictions(
    st: &mut PresolveState<'_>,
    adj: &[Vec<usize>],
    comp: &[usize],
    num_sccs: usize,
    budget: Budget,
) -> PassResult {
    let mut dag_adj = vec![Vec::new(); num_sccs];
    for (u, nbrs) in adj.iter().enumerate() {
        let cu = comp[u];
        for &v in nbrs {
            if cu != comp[v] {
                dag_adj[cu].push(comp[v]);
            }
        }
    }
    for list in &mut dag_adj {
        if list.len() > 1 {
            list.sort_unstable();
            list.dedup();
        }
    }

    let (mut visited, mut stamp, mut queue, mut work) =
        (vec![0u32; num_sccs], 0u32, VecDeque::new(), 0usize);
    let mut fix_true_lits = Vec::new();
    for j in 0..st.num_vars() {
        if work >= MAX_SCC_REACH_WORK || (j.is_multiple_of(1024) && budget.is_time_exceeded()) {
            break;
        }
        if !is_unfixed_bin01(st, j) {
            continue;
        }
        let (cp, cn) = (comp[lit_pos(j)], comp[lit_neg(j)]);
        let (src, target, forced_true_lit) = if cp > cn {
            (cp, cn, lit_neg(j))
        } else {
            (cn, cp, lit_pos(j))
        };
        if dag_adj[src].is_empty() {
            continue;
        }
        let st_id = next_stamp(&mut stamp, &mut visited);
        queue.clear();
        visited[src] = st_id;
        queue.push_back(src);
        let mut reached = false;
        while let Some(s) = queue.pop_front() {
            for &nxt in &dag_adj[s] {
                work += 1;
                if nxt == target {
                    reached = true;
                    break;
                }
                if nxt > target && visited[nxt] != st_id {
                    visited[nxt] = st_id;
                    queue.push_back(nxt);
                }
            }
            if reached || work >= MAX_SCC_REACH_WORK {
                break;
            }
        }
        if reached {
            fix_true_lits.push(forced_true_lit);
        }
    }
    apply_direct_lit_fixings(st, &fix_true_lits, "presolve_impl_dag_contra")
}

fn substitute_scc_equivalences(
    st: &mut PresolveState<'_>,
    comp: &[usize],
    num_sccs: usize,
    budget: Budget,
) -> bool {
    let mut scc_members = vec![Vec::new(); num_sccs];
    for j in 0..st.num_vars() {
        if is_unfixed_bin01(st, j) {
            scc_members[comp[lit_pos(j)]].push(lit_pos(j));
            scc_members[comp[lit_neg(j)]].push(lit_neg(j));
        }
    }
    let mut equivs = Vec::new();
    for members in &scc_members {
        if members.len() >= 2 && !lit_is_neg(members[0]) {
            let target = lit_var(members[0]);
            for &lit in &members[1..] {
                let elim = lit_var(lit);
                if elim != target {
                    let (offset, slope) = if lit_is_neg(lit) {
                        (1.0, -1.0)
                    } else {
                        (0.0, 1.0)
                    };
                    equivs.push((elim, target, offset, slope));
                }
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
        if !is_unfixed_bin01(st, elim) || !is_unfixed_bin01(st, target) {
            continue;
        }
        if let Some(dbg) = st.debug_sol.as_ref() {
            dbg.check_le_cut(
                &[ColIdx(elim as u32), ColIdx(target as u32)],
                &[1.0, -slope],
                offset,
                "presolve_impl_scc_eq_le",
            );
            dbg.check_le_cut(
                &[ColIdx(elim as u32), ColIdx(target as u32)],
                &[-1.0, slope],
                -offset,
                "presolve_impl_scc_eq_ge",
            );
        }
        st.commit_linear_sub(
            usize::MAX,
            elim,
            offset,
            vec![(target, slope)],
            &mut col_rows,
            Some(("presolve_impl_scc_le", "presolve_impl_scc_ge")),
        );
        changed = true;
    }
    changed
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
        if let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) {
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
                le("r01", vec![0, 1], vec![1.0, 1.0], 1.0),
                le("r12", vec![1, 2], vec![-1.0, -1.0], -1.0),
                le("r20", vec![2, 0], vec![1.0, -1.0], 0.0),
                le("cap", vec![0, 3], vec![1.0, 1.0], 1.0),
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 1.0, 0.0], 1e-6);
        assert_ne!(
            presolve_mip(&prob, Some(&dbg)).status,
            PresolveStatus::Infeasible
        );
        let out = solve_mip(&prob, &SolveConfig::default());
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - (-7.0)).abs() < 1e-9);
        if let Some(sol) = out.solution {
            assert!((sol.values[0] - 1.0).abs() < 1e-9 && sol.values[1].abs() < 1e-9);
            assert!((sol.values[2] - 1.0).abs() < 1e-9 && sol.values[3].abs() < 1e-9);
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
        if let Ok(mut st) = PresolveState::init(&prob, None) {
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
        if let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) {
            assert_eq!(
                run_implication_presolve(&mut st, Budget::unbounded()),
                PassResult::Changed
            );
            assert!(st.lb[0].abs() < 1e-9 && st.ub[0].abs() < 1e-9);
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
        if let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) {
            assert_eq!(
                run_implication_presolve(&mut st, Budget::unbounded()),
                PassResult::Changed
            );
            assert!(st.ub[2].abs() < 1e-9);
        }
    }
}

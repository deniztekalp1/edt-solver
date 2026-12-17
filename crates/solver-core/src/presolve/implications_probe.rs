//! Bounded failed-literal probing on top-degree implication roots and
//! transitive implied-bound tightening over the binary implication graph.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::cliques::{is_unfixed_bin01, lit_is_neg, lit_neg, lit_pos, lit_var};
use crate::presolve::implications::ImplGraph;
use crate::presolve::state::{PassResult, PresolveState};
use crate::presolve::{BOUND_TOL, INT_ROUND_TOL, LinearSub, PostsolveOp};
use crate::problem::VarType;
use std::collections::VecDeque;

const MAX_SCC_REACH_WORK: usize = 1_500_000;
const MAX_PROBE_ROOTS: usize = 2_048;
const MAX_PROBE_WORK: usize = 1_500_000;
const MAX_BFS_VISITS: usize = 1_024;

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

impl BranchScratch {
    fn new(num_vars: usize, num_cliques: usize) -> Self {
        Self {
            lit_mark: vec![0; 2 * num_vars],
            lit_stamp: 0,
            clique_mark: vec![0; num_cliques],
            clique_stamp: 0,
            z_mark: vec![0; num_vars],
            z_stamp: 0,
            z_lb: vec![0.0; num_vars],
            z_ub: vec![0.0; num_vars],
            queue: VecDeque::new(),
            work: 0,
        }
    }

    fn next_lit_stamp(&mut self) -> u32 {
        self.lit_stamp = self.lit_stamp.wrapping_add(1);
        if self.lit_stamp == 0 {
            self.lit_mark.fill(0);
            self.lit_stamp = 1;
        }
        self.lit_stamp
    }

    fn next_clique_stamp(&mut self) -> u32 {
        self.clique_stamp = self.clique_stamp.wrapping_add(1);
        if self.clique_stamp == 0 {
            self.clique_mark.fill(0);
            self.clique_stamp = 1;
        }
        self.clique_stamp
    }

    fn next_z_stamp(&mut self) -> u32 {
        self.z_stamp = self.z_stamp.wrapping_add(1);
        if self.z_stamp == 0 {
            self.z_mark.fill(0);
            self.z_stamp = 1;
        }
        self.z_stamp
    }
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
    let l_stamp = sc.next_lit_stamp();
    let c_stamp = sc.next_clique_stamp();
    let z_stamp = sc.next_z_stamp();
    sc.queue.clear();
    sc.lit_mark[root_lit] = l_stamp;
    sc.queue.push_back(root_lit);

    let mut reached_lits: Vec<usize> = Vec::new();
    let mut touched_z: Vec<usize> = Vec::new();
    let mut feasible = true;

    while let Some(u) = sc.queue.pop_front() {
        let col = lit_var(u);
        if st.is_fixed(col) {
            let fv = st.fixed_val(col);
            let want = if lit_is_neg(u) { 0.0 } else { 1.0 };
            if (fv - want).abs() > 0.5 {
                feasible = false;
                break;
            }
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

        if reached_lits.len() >= MAX_BFS_VISITS {
            continue;
        }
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
        if !feasible || sc.work >= MAX_PROBE_WORK {
            break;
        }
    }

    let bounds: Vec<(usize, f64, f64)> = touched_z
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

/// Probes top-degree binary implication roots for failed literals, common implied binaries,
/// and transitive implied bounds on integer/continuous variables.
pub(super) fn probe_implication_roots(
    st: &mut PresolveState<'_>,
    g: &ImplGraph,
    budget: Budget,
) -> PassResult {
    let n = st.num_vars();
    let mut cands: Vec<(usize, usize)> = (0..n)
        .filter(|&j| is_unfixed_bin01(st, j))
        .filter_map(|j| {
            let p = lit_pos(j);
            let q = lit_neg(j);
            let deg =
                g.adj[p].len() + g.adj[q].len() + g.imp_bounds[p].len() + g.imp_bounds[q].len();
            (deg > 0).then_some((j, deg))
        })
        .collect();
    if cands.is_empty() {
        return PassResult::Unchanged;
    }
    cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut sc = BranchScratch::new(n, g.num_cliques);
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

        match (b0.feasible, b1.feasible) {
            (false, false) => return PassResult::Infeasible,
            (false, true) => match apply_branch_outcome(st, &b1, "presolve_impl_probe_fix1") {
                PassResult::Infeasible => return PassResult::Infeasible,
                PassResult::Changed => changed = true,
                PassResult::Unchanged => {}
            },
            (true, false) => match apply_branch_outcome(st, &b0, "presolve_impl_probe_fix0") {
                PassResult::Infeasible => return PassResult::Infeasible,
                PassResult::Changed => changed = true,
                PassResult::Unchanged => {}
            },
            (true, true) => match apply_common_branch_deductions(st, &b0, &sc, stamp1) {
                PassResult::Infeasible => return PassResult::Infeasible,
                PassResult::Changed => changed = true,
                PassResult::Unchanged => {}
            },
        }
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn apply_branch_outcome(
    st: &mut PresolveState<'_>,
    branch: &BranchOutcome,
    label: &str,
) -> PassResult {
    let mut changed = match apply_direct_lit_fixings(st, &branch.reached_lits, label) {
        PassResult::Infeasible => return PassResult::Infeasible,
        PassResult::Changed => true,
        PassResult::Unchanged => false,
    };
    for &(z, nl, nu) in &branch.bounds {
        match apply_var_bound_tightening(st, z, nl, nu, label) {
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
    let mut changed =
        match apply_direct_lit_fixings(st, &common_lits, "presolve_impl_probe_common_lit") {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => true,
            PassResult::Unchanged => false,
        };

    // sc.z_mark / sc.z_lb / sc.z_ub hold branch 1's exact implied-bound state.
    let z_stamp1 = sc.z_stamp;
    for &(z, l0, u0) in &b0.bounds {
        if sc.z_mark[z] != z_stamp1 {
            continue;
        }
        let cl = l0.min(sc.z_lb[z]);
        let cu = u0.max(sc.z_ub[z]);
        match apply_var_bound_tightening(st, z, cl, cu, "presolve_impl_trans_bound") {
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

pub(super) fn apply_direct_lit_fixings(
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
    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn apply_var_bound_tightening(
    st: &mut PresolveState<'_>,
    col: usize,
    raw_l: f64,
    raw_u: f64,
    label: &str,
) -> PassResult {
    if st.substituted[col] {
        return PassResult::Unchanged;
    }
    let is_int = matches!(st.var_types[col], VarType::Binary | VarType::Integer);
    let mut nl = raw_l;
    let mut nu = raw_u;
    if is_int {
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
    let eff_l = if imp_l { nl } else { st.lb[col] };
    let eff_u = if imp_u { nu } else { st.ub[col] };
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

pub(super) fn fix_dag_self_contradictions(
    st: &mut PresolveState<'_>,
    adj: &[Vec<usize>],
    comp: &[usize],
    num_sccs: usize,
    budget: Budget,
) -> PassResult {
    let mut dag_adj: Vec<Vec<usize>> = vec![Vec::new(); num_sccs];
    for (u, nbrs) in adj.iter().enumerate() {
        let cu = comp[u];
        for &v in nbrs {
            let cv = comp[v];
            if cu != cv {
                dag_adj[cu].push(cv);
            }
        }
    }
    for list in &mut dag_adj {
        if list.len() > 1 {
            list.sort_unstable();
            list.dedup();
        }
    }

    let mut visited = vec![0u32; num_sccs];
    let mut stamp = 0u32;
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut work = 0usize;
    let mut fix_true_lits: Vec<usize> = Vec::new();

    for j in 0..st.num_vars() {
        if work >= MAX_SCC_REACH_WORK || (j.is_multiple_of(1024) && budget.is_time_exceeded()) {
            break;
        }
        if !is_unfixed_bin01(st, j) {
            continue;
        }
        let cp = comp[lit_pos(j)];
        let cn = comp[lit_neg(j)];
        let (src, target, forced_true_lit) = if cp > cn {
            (cp, cn, lit_neg(j))
        } else {
            (cn, cp, lit_pos(j))
        };
        if dag_adj[src].is_empty() {
            continue;
        }

        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            visited.fill(0);
            stamp = 1;
        }
        queue.clear();
        visited[src] = stamp;
        queue.push_back(src);
        let mut reached = false;

        while let Some(s) = queue.pop_front() {
            for &nxt in &dag_adj[s] {
                work += 1;
                if nxt == target {
                    reached = true;
                    break;
                }
                if nxt > target && visited[nxt] != stamp {
                    visited[nxt] = stamp;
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

pub(super) fn substitute_scc_equivalences(
    st: &mut PresolveState<'_>,
    comp: &[usize],
    num_sccs: usize,
    budget: Budget,
) -> bool {
    let mut scc_members: Vec<Vec<usize>> = vec![Vec::new(); num_sccs];
    for j in 0..st.num_vars() {
        if !is_unfixed_bin01(st, j) {
            continue;
        }
        scc_members[comp[lit_pos(j)]].push(lit_pos(j));
        scc_members[comp[lit_neg(j)]].push(lit_neg(j));
    }

    let mut equivs: Vec<(usize, usize, f64, f64)> = Vec::new();
    for members in &scc_members {
        if members.len() < 2 {
            continue;
        }
        let rep = members[0];
        if lit_is_neg(rep) {
            continue;
        }
        let target = lit_var(rep);
        for &lit in &members[1..] {
            let elim = lit_var(lit);
            if elim == target {
                continue;
            }
            let (offset, slope) = if lit_is_neg(lit) {
                (1.0, -1.0)
            } else {
                (0.0, 1.0)
            };
            equivs.push((elim, target, offset, slope));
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
        let obj_e = st.work_obj[elim];
        if obj_e != 0.0 {
            st.obj_offset += obj_e * offset;
            st.work_obj[target] += obj_e * slope;
            st.work_obj[elim] = 0.0;
        }
        st.substituted[elim] = true;
        st.stats.vars_substituted += 1;
        let terms = vec![(target, slope)];
        st.substitute_col_in_rows(
            usize::MAX,
            elim,
            offset,
            &terms,
            &mut col_rows,
            Some(("presolve_impl_scc_le", "presolve_impl_scc_ge")),
        );
        st.postsolve_ops.push(PostsolveOp::Linear(LinearSub {
            elim_orig: elim,
            offset,
            terms,
        }));
        changed = true;
    }
    changed
}

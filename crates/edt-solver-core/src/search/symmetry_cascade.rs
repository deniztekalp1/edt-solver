use crate::lp::LpProblem;
use crate::problem::{MipProblem, VarType};
use crate::search::BOUND_TOL;
use crate::search::fbbt::FbbtWork;
use crate::search::symmetry_model::BlockFamily;
use crate::search::symmetry_orbitope::orbitopal_fixing_pass;

const MAX_CASCADE_ROUNDS: usize = 12;
const MAX_SCC_ROWS: usize = 100_000;
const MAX_IMPL_EDGES: usize = 250_000;
const REL_FEAS_EPS: f64 = 1e-6;

pub(super) fn run_root_orbitope_cascade(
    reduced: &MipProblem,
    lp: &mut LpProblem,
    lex_families: &[&BlockFamily],
) -> Result<(), ()> {
    let mut fbbt = FbbtWork::new(lp.num_rows);
    let mut lb = lp.col_lb.clone();
    let mut ub = lp.col_ub.clone();

    for _round in 0..MAX_CASCADE_ROUNDS {
        if !fbbt.propagate_all(reduced, lp, &mut lb, &mut ub) {
            return Err(());
        }
        let scc_fixed = propagate_binary_scc_on_lp(reduced, lp, &mut lb, &mut ub)?;
        let mut orb_fixed = false;
        for fam in lex_families {
            if !orbitopal_fixing_pass(fam, &mut lb, &mut ub, None, &mut orb_fixed) {
                return Err(());
            }
        }
        if scc_fixed > 0 || orb_fixed {
            continue;
        }
        let probed_fixed =
            probe_orbitope_pivots(reduced, lp, lex_families, &mut fbbt, &mut lb, &mut ub)?;
        if probed_fixed == 0 {
            break;
        }
    }

    lp.col_lb = lb;
    lp.col_ub = ub;
    Ok(())
}

fn probe_orbitope_pivots(
    reduced: &MipProblem,
    lp: &LpProblem,
    lex_families: &[&BlockFamily],
    fbbt: &mut FbbtWork,
    lb: &mut [f64],
    ub: &mut [f64],
) -> Result<usize, ()> {
    const MAX_PIVOT_PROBES: usize = 64;
    if lp.num_cols > 15_000 || lp.num_rows > 40_000 {
        return Ok(0);
    }
    let mut total_fixed = 0usize;
    let mut probes = 0usize;
    let n = lb.len();
    let mut lb0 = vec![0.0; n];
    let mut ub0 = vec![0.0; n];
    let mut lb1 = vec![0.0; n];
    let mut ub1 = vec![0.0; n];
    let mut dummy = false;

    for &fam in lex_families {
        let p = fam.num_packing_rows;
        if p == 0 || fam.blocks.len() < 3 {
            continue;
        }
        for blk in &fam.blocks {
            if probes >= MAX_PIVOT_PROBES {
                return Ok(total_fixed);
            }
            let Some(&piv_u32) = blk[..p].iter().find(|&&c| {
                let ci = c as usize;
                lb[ci] < 0.5 && ub[ci] > 0.5
            }) else {
                continue;
            };
            let piv = piv_u32 as usize;
            probes += 1;

            lb0.copy_from_slice(lb);
            ub0.copy_from_slice(ub);
            ub0[piv] = 0.0;
            let ok0 = propagate_probe_branch(reduced, lp, fam, fbbt, &mut lb0, &mut ub0);

            lb1.copy_from_slice(lb);
            ub1.copy_from_slice(ub);
            lb1[piv] = 1.0;
            let ok1 = propagate_probe_branch(reduced, lp, fam, fbbt, &mut lb1, &mut ub1);

            match (ok0, ok1) {
                (false, false) => return Err(()),
                (false, true) => {
                    lb.copy_from_slice(&lb1);
                    ub.copy_from_slice(&ub1);
                    total_fixed += 1;
                }
                (true, false) => {
                    lb.copy_from_slice(&lb0);
                    ub.copy_from_slice(&ub0);
                    total_fixed += 1;
                }
                (true, true) => {
                    for j in 0..n {
                        let cl = lb0[j].min(lb1[j]);
                        let cu = ub0[j].max(ub1[j]);
                        if cl > lb[j] + BOUND_TOL {
                            lb[j] = cl;
                            total_fixed += 1;
                        }
                        if cu < ub[j] - BOUND_TOL {
                            ub[j] = cu;
                            total_fixed += 1;
                        }
                        if lb[j] > ub[j] + BOUND_TOL {
                            return Err(());
                        }
                    }
                }
            }
            if total_fixed > 0 && !orbitopal_fixing_pass(fam, lb, ub, None, &mut dummy) {
                return Err(());
            }
        }
    }
    Ok(total_fixed)
}

fn propagate_probe_branch(
    reduced: &MipProblem,
    lp: &LpProblem,
    fam: &BlockFamily,
    fbbt: &mut FbbtWork,
    lb: &mut [f64],
    ub: &mut [f64],
) -> bool {
    for _ in 0..3 {
        if !fbbt.propagate_all(reduced, lp, lb, ub) {
            return false;
        }
        let mut orb_fixed = false;
        if !orbitopal_fixing_pass(fam, lb, ub, None, &mut orb_fixed) {
            return false;
        }
        if !orb_fixed {
            break;
        }
    }
    true
}

#[inline]
const fn lit_pos(col: usize) -> usize {
    2 * col
}

#[inline]
const fn lit_neg(col: usize) -> usize {
    2 * col + 1
}

#[inline]
fn is_unfixed_bin(reduced: &MipProblem, lb: &[f64], ub: &[f64], col: usize) -> bool {
    reduced.vars[col].var_type == VarType::Binary && lb[col] < 0.5 && ub[col] > 0.5
}

struct SmallImplGraph {
    adj: Vec<Vec<u32>>,
    direct_fix: Vec<usize>,
    edges_left: usize,
}

impl SmallImplGraph {
    fn new(num_cols: usize) -> Self {
        Self {
            adj: vec![Vec::new(); 2 * num_cols],
            direct_fix: Vec::new(),
            edges_left: MAX_IMPL_EDGES,
        }
    }

    fn add_impl(&mut self, u: usize, v: usize) {
        if self.edges_left == 0 || u == v {
            return;
        }
        if (u ^ 1) == v {
            self.direct_fix.push(u ^ 1);
            return;
        }
        if self.adj[u].len() < 128 {
            self.adj[u].push(v as u32);
            self.edges_left -= 1;
        }
        let (nv, nu) = (v ^ 1, u ^ 1);
        if self.edges_left > 0 && self.adj[nv].len() < 128 {
            self.adj[nv].push(nu as u32);
            self.edges_left -= 1;
        }
    }

    fn add_two_var_le(
        &mut self,
        c0: usize,
        a0: f64,
        c1: usize,
        a1: f64,
        rhs: f64,
        fixed_scale: f64,
    ) {
        let tol = REL_FEAS_EPS * (1.0 + fixed_scale + a0.abs() + a1.abs() + rhs.abs());
        let mut ok = [[false; 2]; 2];
        for (v0, row) in ok.iter_mut().enumerate() {
            for (v1, slot) in row.iter_mut().enumerate() {
                *slot = a0 * (v0 as f64) + a1 * (v1 as f64) <= rhs + tol;
            }
        }
        for (v0, row) in ok.iter().enumerate() {
            let l0 = if v0 == 1 { lit_pos(c0) } else { lit_neg(c0) };
            match (row[0], row[1]) {
                (false, false) => self.direct_fix.push(l0 ^ 1),
                (true, false) => self.add_impl(l0, lit_neg(c1)),
                (false, true) => self.add_impl(l0, lit_pos(c1)),
                (true, true) => {}
            }
        }
    }
}

#[inline]
fn accumulate_fixed_bounds(
    a: f64,
    lo: f64,
    hi: f64,
    shift_min: &mut f64,
    shift_max: &mut f64,
    fixed_scale: &mut f64,
) -> bool {
    let (t_min, t_max) = if a >= 0.0 {
        (a * lo, a * hi)
    } else {
        (a * hi, a * lo)
    };
    if !t_min.is_finite() || !t_max.is_finite() {
        return false;
    }
    *shift_min += t_min;
    *shift_max += t_max;
    *fixed_scale += t_min.abs().max(t_max.abs()) + a.abs();
    true
}

fn extract_two_bin_implications(
    reduced: &MipProblem,
    lp: &LpProblem,
    lb: &[f64],
    ub: &[f64],
    g: &mut SmallImplGraph,
) {
    let mut terms = [(0usize, 0.0_f64); 2];
    for r in 0..lp.num_rows {
        let mut cnt = 0usize;
        let mut shift_min = 0.0_f64;
        let mut shift_max = 0.0_f64;
        let mut fixed_scale = 0.0_f64;
        let mut skip = false;
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            let c = lp.row_cols[pos];
            let a = lp.row_vals[pos];
            if a.abs() <= 1e-12 {
                continue;
            }
            if ub[c] - lb[c] <= BOUND_TOL {
                if !accumulate_fixed_bounds(
                    a,
                    lb[c],
                    ub[c],
                    &mut shift_min,
                    &mut shift_max,
                    &mut fixed_scale,
                ) {
                    skip = true;
                    break;
                }
                continue;
            }
            if !is_unfixed_bin(reduced, lb, ub, c) || cnt >= 2 {
                skip = true;
                break;
            }
            terms[cnt] = (c, a);
            cnt += 1;
        }
        if skip || cnt != 2 {
            continue;
        }
        let ((c0, a0), (c1, a1)) = (terms[0], terms[1]);
        if lp.row_rhs[r].is_finite() {
            g.add_two_var_le(c0, a0, c1, a1, lp.row_rhs[r] - shift_min, fixed_scale);
        }
        if lp.row_lhs[r].is_finite() {
            g.add_two_var_le(c0, -a0, c1, -a1, -(lp.row_lhs[r] - shift_max), fixed_scale);
        }
    }
}

fn tarjan_scc(adj: &[Vec<u32>]) -> (Vec<u32>, u32) {
    let n = adj.len();
    let mut index = vec![u32::MAX; n];
    let mut low = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut comp = vec![u32::MAX; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut dfs_stack: Vec<(usize, usize)> = Vec::new();
    let mut next_idx = 0u32;
    let mut num_sccs = 0u32;

    for start in 0..n {
        if index[start] != u32::MAX || adj[start].is_empty() {
            continue;
        }
        index[start] = next_idx;
        low[start] = next_idx;
        next_idx += 1;
        tarjan_stack.push(start);
        on_stack[start] = true;
        dfs_stack.push((start, 0));

        while let Some((v, ei)) = dfs_stack.last_mut() {
            let cur = *v;
            if *ei < adj[cur].len() {
                let w = adj[cur][*ei] as usize;
                *ei += 1;
                if index[w] == u32::MAX {
                    index[w] = next_idx;
                    low[w] = next_idx;
                    next_idx += 1;
                    tarjan_stack.push(w);
                    on_stack[w] = true;
                    dfs_stack.push((w, 0));
                } else if on_stack[w] {
                    low[cur] = low[cur].min(index[w]);
                }
            } else {
                if low[cur] == index[cur] {
                    let cid = num_sccs;
                    num_sccs += 1;
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        comp[w] = cid;
                        if w == cur {
                            break;
                        }
                    }
                }
                dfs_stack.pop();
                if let Some((parent, _)) = dfs_stack.last() {
                    low[*parent] = low[*parent].min(low[cur]);
                }
            }
        }
    }
    for c in &mut comp {
        if *c == u32::MAX {
            *c = num_sccs;
            num_sccs += 1;
        }
    }
    (comp, num_sccs)
}

fn build_scc_reps(
    reduced: &MipProblem,
    lb: &[f64],
    ub: &[f64],
    comp: &[u32],
    num_sccs: u32,
) -> Result<Vec<(usize, bool)>, ()> {
    let n = reduced.num_vars();
    let mut scc_min_lit = vec![usize::MAX; num_sccs as usize];
    for j in 0..n {
        if !is_unfixed_bin(reduced, lb, ub, j) {
            continue;
        }
        let (lp_id, ln_id) = (comp[lit_pos(j)] as usize, comp[lit_neg(j)] as usize);
        if lp_id == ln_id {
            return Err(());
        }
        scc_min_lit[lp_id] = scc_min_lit[lp_id].min(lit_pos(j));
        scc_min_lit[ln_id] = scc_min_lit[ln_id].min(lit_neg(j));
    }
    let mut rep = vec![(0usize, false); n];
    for j in 0..n {
        if !is_unfixed_bin(reduced, lb, ub, j) {
            rep[j] = (j, false);
            continue;
        }
        let best = scc_min_lit[comp[lit_pos(j)] as usize];
        rep[j] = (best / 2, (best & 1) == 1);
    }
    Ok(rep)
}

fn emit_collapsed_row(
    active: &[(usize, f64)],
    lhs_rem: f64,
    rhs_rem: f64,
    fixed_scale: f64,
    g: &mut SmallImplGraph,
) -> Result<(), ()> {
    match active.len() {
        0 => {
            if rhs_rem.is_finite()
                && 0.0 > rhs_rem + REL_FEAS_EPS * (1.0 + fixed_scale + rhs_rem.abs())
            {
                return Err(());
            }
            if lhs_rem.is_finite()
                && 0.0 < lhs_rem - REL_FEAS_EPS * (1.0 + fixed_scale + lhs_rem.abs())
            {
                return Err(());
            }
        }
        1 => {
            let (c0, a0) = active[0];
            let mut ok = [true; 2];
            if rhs_rem.is_finite() {
                let tol = REL_FEAS_EPS * (1.0 + fixed_scale + a0.abs() + rhs_rem.abs());
                if 0.0 > rhs_rem + tol {
                    ok[0] = false;
                }
                if a0 > rhs_rem + tol {
                    ok[1] = false;
                }
            }
            if lhs_rem.is_finite() {
                let tol = REL_FEAS_EPS * (1.0 + fixed_scale + a0.abs() + lhs_rem.abs());
                if 0.0 < lhs_rem - tol {
                    ok[0] = false;
                }
                if a0 < lhs_rem - tol {
                    ok[1] = false;
                }
            }
            match ok {
                [false, false] => return Err(()),
                [false, true] => g.direct_fix.push(lit_pos(c0)),
                [true, false] => g.direct_fix.push(lit_neg(c0)),
                [true, true] => {}
            }
        }
        2 => {
            let ((c0, a0), (c1, a1)) = (active[0], active[1]);
            if rhs_rem.is_finite() {
                g.add_two_var_le(c0, a0, c1, a1, rhs_rem, fixed_scale);
            }
            if lhs_rem.is_finite() {
                g.add_two_var_le(c0, -a0, c1, -a1, -lhs_rem, fixed_scale);
            }
        }
        _ => {}
    }
    Ok(())
}

fn extract_collapsed_three_bin_implications(
    reduced: &MipProblem,
    lp: &LpProblem,
    lb: &[f64],
    ub: &[f64],
    rep: &[(usize, bool)],
    g: &mut SmallImplGraph,
) -> Result<(), ()> {
    let mut terms = [(0usize, 0.0_f64); 3];
    for r in 0..lp.num_rows {
        let mut cnt = 0usize;
        let mut shift_min = 0.0_f64;
        let mut shift_max = 0.0_f64;
        let mut fixed_scale = 0.0_f64;
        let mut skip = false;
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            let c = lp.row_cols[pos];
            let a = lp.row_vals[pos];
            if a.abs() <= 1e-12 {
                continue;
            }
            if ub[c] - lb[c] <= BOUND_TOL {
                if !accumulate_fixed_bounds(
                    a,
                    lb[c],
                    ub[c],
                    &mut shift_min,
                    &mut shift_max,
                    &mut fixed_scale,
                ) {
                    skip = true;
                    break;
                }
                continue;
            }
            if !is_unfixed_bin(reduced, lb, ub, c) || cnt >= 3 {
                skip = true;
                break;
            }
            terms[cnt] = (c, a);
            cnt += 1;
        }
        if skip || cnt != 3 {
            continue;
        }
        let mut collapsed: [(usize, f64); 3] = [(usize::MAX, 0.0); 3];
        let mut distinct = 0usize;
        for &(c, a) in &terms[..3] {
            let (rc, neg) = rep[c];
            let (eff_a, adj_shift) = if neg { (-a, a) } else { (a, 0.0) };
            shift_min += adj_shift;
            shift_max += adj_shift;
            fixed_scale += adj_shift.abs();
            if let Some(slot) = collapsed[..distinct].iter_mut().find(|x| x.0 == rc) {
                slot.1 += eff_a;
            } else {
                collapsed[distinct] = (rc, eff_a);
                distinct += 1;
            }
        }
        if distinct > 2 {
            continue;
        }
        let mut active: [(usize, f64); 2] = [(0, 0.0); 2];
        let mut acnt = 0usize;
        for &(rc, ea) in &collapsed[..distinct] {
            if ea.abs() > 1e-12 {
                active[acnt] = (rc, ea);
                acnt += 1;
            }
        }
        emit_collapsed_row(
            &active[..acnt],
            lp.row_lhs[r] - shift_max,
            lp.row_rhs[r] - shift_min,
            fixed_scale,
            g,
        )?;
    }
    Ok(())
}

fn propagate_binary_scc_on_lp(
    reduced: &MipProblem,
    lp: &LpProblem,
    lb: &mut [f64],
    ub: &mut [f64],
) -> Result<usize, ()> {
    if lp.num_rows > MAX_SCC_ROWS {
        return Ok(0);
    }
    let n = reduced.num_vars();
    let mut g = SmallImplGraph::new(n);
    extract_two_bin_implications(reduced, lp, lb, ub, &mut g);
    let (comp, num_sccs) = tarjan_scc(&g.adj);
    let rep = build_scc_reps(reduced, lb, ub, &comp, num_sccs)?;

    let edges_before = g.edges_left;
    extract_collapsed_three_bin_implications(reduced, lp, lb, ub, &rep, &mut g)?;

    let (final_comp, final_num_sccs) = if g.edges_left < edges_before {
        tarjan_scc(&g.adj)
    } else {
        (comp, num_sccs)
    };

    for (u, nbrs) in g.adj.iter().enumerate() {
        if nbrs.len() < 2 {
            continue;
        }
        let c = u / 2;
        if !is_unfixed_bin(reduced, lb, ub, c) {
            continue;
        }
        for i in 0..nbrs.len() {
            let v = nbrs[i] as usize;
            if final_comp[v] == final_comp[u ^ 1] {
                g.direct_fix.push(u ^ 1);
                break;
            }
            if nbrs[i + 1..]
                .iter()
                .any(|&w| final_comp[w as usize] == final_comp[v ^ 1])
            {
                g.direct_fix.push(u ^ 1);
                break;
            }
        }
    }

    let mut fixed = 0usize;
    let mut fix_lit = |lit: usize, lb: &mut [f64], ub: &mut [f64]| -> Result<(), ()> {
        let col = lit / 2;
        let val = if (lit & 1) == 0 { 1.0 } else { 0.0 };
        if (val > 0.5 && ub[col] < 0.5) || (val < 0.5 && lb[col] > 0.5) {
            return Err(());
        }
        if ub[col] - lb[col] > BOUND_TOL {
            lb[col] = val;
            ub[col] = val;
            fixed += 1;
        }
        Ok(())
    };

    for j in 0..n {
        if is_unfixed_bin(reduced, lb, ub, j) && final_comp[lit_pos(j)] == final_comp[lit_neg(j)] {
            return Err(());
        }
    }
    let mut forced_scc = vec![false; final_num_sccs as usize];
    for lit in g.direct_fix {
        fix_lit(lit, lb, ub)?;
        forced_scc[final_comp[lit] as usize] = true;
    }
    for j in 0..n {
        if !is_unfixed_bin(reduced, lb, ub, j) {
            continue;
        }
        let pos_forced = forced_scc[final_comp[lit_pos(j)] as usize];
        let neg_forced = forced_scc[final_comp[lit_neg(j)] as usize];
        match (pos_forced, neg_forced) {
            (true, true) => return Err(()),
            (true, false) => fix_lit(lit_pos(j), lb, ub)?,
            (false, true) => fix_lit(lit_neg(j), lb, ub)?,
            (false, false) => {}
        }
    }
    crate::work::add((lp.num_rows + n).max(1) as u64);
    Ok(fixed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, Variable};

    #[test]
    fn near_fixed_large_coeff_emits_no_unsound_implication() {
        let vars = vec![
            Variable {
                name: "x0".into(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            },
            Variable {
                name: "x1".into(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            },
            Variable {
                name: "z".into(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 5e-10,
                obj: 0.0,
            },
        ];
        let rows = vec![ConstraintRow {
            name: "r0".into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 1.9999,
            cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
            vals: vec![1.0, 1.0, -1e6],
        }];
        let mip = MipProblem::new(
            "scaled_near_fixed".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let mut lb = lp.col_lb.clone();
        let mut ub = lp.col_ub.clone();
        let mut g = SmallImplGraph::new(3);
        extract_two_bin_implications(&mip, &lp, &lb, &ub, &mut g);
        assert_eq!(g.direct_fix, Vec::<usize>::new());
        assert!(g.adj.iter().all(Vec::is_empty));
        assert_eq!(
            propagate_binary_scc_on_lp(&mip, &lp, &mut lb, &mut ub),
            Ok(0)
        );
    }
}

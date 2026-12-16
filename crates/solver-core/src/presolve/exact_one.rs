//! Watched exactly-one propagation, Hall-set / Régin bipartite matching filtering,
//! and all-alternative probing over binary `sum = 1` / `sum <= 1` hypergraphs.
//!
//! Every deduction uses exact boolean logic (zero floating-point drift) and is verified
//! live under `--features paranoia` before tightening any variable bound in `PresolveState`.

use crate::budget::Budget;
use crate::presolve::cliques::{is_unfixed_bin01, lit_neg, lit_pos};
use crate::presolve::implications_probe::apply_direct_lit_fixings;
use crate::presolve::state::{PassResult, PresolveState};
use std::collections::{BTreeMap, BTreeSet};

const MAX_PROBE_LEN: usize = 24;
const MAX_PROP_STEPS: usize = 400_000;
const MAX_GROUPS_PROBED: usize = 512;
const MAX_BIP_SIDE: usize = 128;
const MAX_BIP_COMPS: usize = 64;

#[derive(Default)]
struct ExactOneEngine {
    orig: Vec<usize>,
    lits: Vec<Vec<usize>>,
    exact: Vec<bool>,
    l2g: Vec<Vec<usize>>,
    assign: Vec<i8>,
    alive: Vec<u32>,
    xalive: Vec<usize>,
    tlit: Vec<usize>,
    trail: Vec<usize>,
    tundo: Vec<usize>,
    aundo: Vec<(usize, usize)>,
    steps: usize,
}

impl ExactOneEngine {
    fn val(&self, l: usize) -> i8 {
        let a = self.assign[l >> 1];
        if (l & 1) == 0 { a } else { -a }
    }
    fn is_open_eq(&self, g: usize, max_len: usize) -> bool {
        self.exact[g]
            && self.tlit[g] == usize::MAX
            && (2..=max_len).contains(&(self.alive[g] as usize))
    }
    fn sorted_open_eqs(&self, max_len: usize) -> Vec<(u32, usize)> {
        let mut out: Vec<_> = (0..self.lits.len())
            .filter(|&g| self.is_open_eq(g, max_len))
            .map(|g| (self.alive[g], g))
            .collect();
        out.sort_unstable();
        out
    }
    fn undo(&mut self, (t, u, a): (usize, usize, usize)) {
        for l in self.trail.drain(t..) {
            self.assign[l >> 1] = 0;
        }
        for g in self.tundo.drain(u..) {
            self.tlit[g] = usize::MAX;
        }
        for (g, neg) in self.aundo.drain(a..) {
            self.alive[g] += 1;
            self.xalive[g] ^= neg;
        }
    }
    fn enqueue(&mut self, l: usize) -> Result<(), ()> {
        let v = self.val(l);
        if v != 0 {
            return if v > 0 { Ok(()) } else { Err(()) };
        }
        self.assign[l >> 1] = if (l & 1) == 0 { 1 } else { -1 };
        self.trail.push(l);
        Ok(())
    }

    fn propagate(&mut self, mut qh: usize, limit: usize) -> Result<bool, ()> {
        while qh < self.trail.len() {
            let l = self.trail[qh];
            qh += 1;
            for k in 0..self.l2g[l].len() {
                let g = self.l2g[l][k];
                self.steps += 1;
                if self.tlit[g] != usize::MAX {
                    if self.tlit[g] != l {
                        return Err(());
                    }
                    continue;
                }
                self.tlit[g] = l;
                self.tundo.push(g);
                for idx in 0..self.lits[g].len() {
                    let o = self.lits[g][idx];
                    if o != l {
                        self.enqueue(o ^ 1)?;
                    }
                }
            }
            let neg = l ^ 1;
            for k in 0..self.l2g[neg].len() {
                let g = self.l2g[neg][k];
                self.steps += 1;
                self.alive[g] -= 1;
                self.xalive[g] ^= neg;
                self.aundo.push((g, neg));
                if self.exact[g] && self.tlit[g] == usize::MAX {
                    match self.alive[g] {
                        0 => return Err(()),
                        1 => self.enqueue(self.xalive[g])?,
                        _ => {}
                    }
                }
            }
            if self.steps >= limit && qh < self.trail.len() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn fix_perm(&mut self, lits: &[usize]) -> Result<(), ()> {
        let base = self.trail.len();
        for &l in lits {
            self.enqueue(l)?;
        }
        if self.trail.len() > base {
            self.propagate(base, usize::MAX)?;
        }
        Ok(())
    }
    fn surv(&self, g: usize) -> Vec<usize> {
        self.lits[g]
            .iter()
            .copied()
            .filter(|&l| self.val(l) == 0)
            .collect()
    }
}

/// Runs watched exactly-one propagation, Régin bipartite matching / Hall-set filtering,
/// and all-alternative probing on active binary `sum = 1` / `sum <= 1` constraints.
pub(super) fn run_exact_one_presolve(st: &mut PresolveState<'_>, budget: Budget) -> PassResult {
    let Some(mut eng) = extract_engine(st, budget) else {
        return PassResult::Unchanged;
    };
    for _ in 0..2 {
        let before = eng.trail.len();
        let failed = !budget.is_time_exceeded()
            && (run_bipartite_filtering(&mut eng, budget).is_err()
                || (!budget.is_time_exceeded() && run_all_alt_probing(&mut eng, budget).is_err()));
        if failed {
            if let Some(dbg) = st.debug_sol {
                dbg.check_le_cut(&[], &[], -1.0, "presolve_exact_one_infeasible");
            }
            return PassResult::Infeasible;
        }
        if eng.trail.len() == before || budget.is_time_exceeded() {
            break;
        }
    }
    let orig: Vec<usize> = eng
        .trail
        .iter()
        .map(|&l| (eng.orig[l >> 1] << 1) | (l & 1))
        .collect();
    apply_direct_lit_fixings(st, &orig, "presolve_exact_one")
}

fn extract_engine(st: &PresolveState<'_>, budget: Budget) -> Option<ExactOneEngine> {
    let (mut gmap, mut total, mut buf) = (BTreeMap::<Vec<usize>, bool>::new(), 0usize, Vec::new());
    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return None;
        }
        if st.active_rows[i]
            && let Some((ls, is_eq)) = extract_row_group(st, i, &mut buf)
        {
            total += ls.len();
            *gmap.entry(ls).or_insert(false) |= is_eq;
            if total >= 500_000 {
                break;
            }
        }
    }
    if gmap.values().filter(|&&e| e).count() < 2 {
        return None;
    }
    let vars: Vec<usize> = gmap
        .keys()
        .flat_map(|ls| ls.iter().map(|&l| l >> 1))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut o2l = vec![usize::MAX; st.num_vars()];
    for (loc, &orig) in vars.iter().enumerate() {
        o2l[orig] = loc;
    }
    for &(c0, v0, c1, v1) in st.orig_conflicts.iter().take(16_384) {
        if c0 != c1 && o2l[c0] != usize::MAX && o2l[c1] != usize::MAX {
            let l0 = if v0 { lit_pos(c0) } else { lit_neg(c0) };
            let l1 = if v1 { lit_pos(c1) } else { lit_neg(c1) };
            gmap.entry(vec![l0.min(l1), l0.max(l1)]).or_insert(false);
        }
    }
    let (n, ng) = (vars.len(), gmap.len());
    let mut eng = ExactOneEngine {
        orig: vars,
        l2g: vec![Vec::new(); 2 * n],
        assign: vec![0; n],
        tlit: vec![usize::MAX; ng],
        ..ExactOneEngine::default()
    };
    for (ols, eq) in gmap {
        let (gid, mut x) = (eng.lits.len(), 0usize);
        let mut ls = Vec::with_capacity(ols.len());
        for ol in ols {
            let loc = (o2l[ol >> 1] << 1) | (ol & 1);
            eng.l2g[loc].push(gid);
            x ^= loc;
            ls.push(loc);
        }
        eng.alive.push(ls.len() as u32);
        eng.xalive.push(x);
        eng.lits.push(ls);
        eng.exact.push(eq);
    }
    Some(eng)
}

fn extract_row_group(
    st: &PresolveState<'_>,
    i: usize,
    buf: &mut Vec<(usize, f64)>,
) -> Option<(Vec<usize>, bool)> {
    buf.clear();
    let mut shift = 0.0_f64;
    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        if st.is_fixed(j) {
            shift += a * st.fixed_val(j);
        } else if is_unfixed_bin01(st, j) && buf.len() < 256 {
            buf.push((j, a));
        } else {
            return None;
        }
    }
    buf.sort_unstable_by_key(|&(c, _)| c);
    buf.dedup_by(|b, a| (a.0 == b.0).then(|| a.1 += b.1).is_some());
    buf.retain(|&(_, a)| a.abs() > 1e-13);
    let scale = buf.first()?.1.abs();
    if buf.len() < 2 || !scale.is_finite() || scale <= 1e-12 {
        return None;
    }
    let (mut n_neg, mut ls) = (0usize, Vec::with_capacity(buf.len()));
    for &(j, a) in buf.iter() {
        if (a.abs() - scale).abs() > 1e-12 * scale {
            return None;
        }
        n_neg += usize::from(a < 0.0);
        ls.push(if a > 0.0 { lit_pos(j) } else { lit_neg(j) });
    }
    let (dm1, nf) = ((ls.len() - 1) as f64, n_neg as f64);
    let (el, er) = (
        (st.row_lhs[i] - shift) / scale + nf,
        (st.row_rhs[i] - shift) / scale + nf,
    );
    let near = |v: f64, t: f64| v.is_finite() && (v - t).abs() <= 1e-9;
    let (flip, is_eq) = match (near(el, 1.0), near(er, 1.0), near(el, dm1), near(er, dm1)) {
        (true, true, _, _) => (false, true),
        (_, _, true, true) => (true, true),
        (_, true, _, _) => (false, false),
        (_, _, true, _) => (true, false),
        _ => return None,
    };
    if flip {
        for l in &mut ls {
            *l ^= 1;
        }
    }
    Some((ls, is_eq))
}

#[derive(Default)]
struct BipComp {
    left: Vec<usize>,
    right: Vec<usize>,
    owner: BTreeMap<usize, (usize, usize)>,
    edges: Vec<(usize, usize, usize)>,
}

impl BipComp {
    fn commit(&mut self, eg: usize, surv: &[usize], rgs: &[usize]) {
        let li = self.left.len();
        self.left.push(eg);
        for (&lit, &rg) in surv.iter().zip(rgs.iter()) {
            let rj = self.right.iter().position(|&x| x == rg).unwrap_or_else(|| {
                self.right.push(rg);
                self.right.len() - 1
            });
            self.owner.insert(lit, (li, rj));
            self.edges.push((li, rj, lit));
        }
    }
}

fn run_bipartite_filtering(eng: &mut ExactOneEngine, budget: Budget) -> Result<(), ()> {
    let seeds = eng.sorted_open_eqs(MAX_BIP_SIDE);
    let mut checked = 0usize;
    for orient in 0..2 {
        let mut vis = vec![false; eng.lits.len()];
        for &(_, g0) in &seeds {
            if checked >= MAX_BIP_COMPS || budget.is_time_exceeded() {
                return Ok(());
            }
            if !vis[g0]
                && eng.is_open_eq(g0, MAX_BIP_SIDE)
                && let Some(comp) = build_bip_comp(eng, g0, orient)
            {
                for &g in &comp.left {
                    vis[g] = true;
                }
                if comp.left.len() >= 2 && !comp.right.is_empty() {
                    checked += 1;
                    filter_bip_comp(eng, &comp)?;
                }
            }
        }
    }
    Ok(())
}

fn seed_right(
    eng: &ExactOneEngine,
    g0: usize,
    surv: &[usize],
    orient: usize,
) -> Option<Vec<usize>> {
    let c0 = eng.l2g[surv[0]]
        .iter()
        .copied()
        .filter(|&c| c != g0 && eng.tlit[c] == usize::MAX)
        .nth(orient)?;
    let nbrs: BTreeSet<usize> = eng.lits[c0]
        .iter()
        .take(32)
        .filter(|&&l| eng.val(l) == 0)
        .flat_map(|&l| eng.l2g[l].iter().copied())
        .filter(|&eg| eg != g0 && eg != c0 && eng.exact[eg])
        .collect();
    let mut chosen = vec![c0];
    for &lit in &surv[1..] {
        let mut best: Option<(usize, u32, usize)> = None;
        for &c in &eng.l2g[lit] {
            if c == g0 || eng.tlit[c] != usize::MAX {
                continue;
            }
            let mut h = usize::from(!chosen.contains(&c));
            if eng.l2g[lit].len() > 2 {
                for &cl in eng.lits[c].iter().take(24) {
                    if eng.val(cl) == 0 && eng.l2g[cl].iter().any(|eg| nbrs.contains(eg)) {
                        h += 2;
                    }
                }
            }
            let k = (h, u32::MAX - eng.alive[c]);
            if best.is_none_or(|(bh, ba, _)| k > (bh, ba)) {
                best = Some((k.0, k.1, c));
            }
        }
        chosen.push(best?.2);
    }
    Some(chosen)
}

fn build_bip_comp(eng: &ExactOneEngine, g0: usize, orient: usize) -> Option<BipComp> {
    let surv = eng.surv(g0);
    let init_r = seed_right(eng, g0, &surv, orient)?;
    let mut comp = BipComp::default();
    comp.commit(g0, &surv, &init_r);
    while comp.left.len() < MAX_BIP_SIDE {
        let cands: BTreeSet<usize> = comp
            .right
            .iter()
            .flat_map(|&rg| eng.lits[rg].iter().copied())
            .filter(|&l| eng.val(l) == 0 && !comp.owner.contains_key(&l))
            .flat_map(|l| eng.l2g[l].iter().copied())
            .filter(|&eg| {
                eng.is_open_eq(eg, MAX_BIP_SIDE)
                    && !comp.left.contains(&eg)
                    && !comp.right.contains(&eg)
            })
            .collect();
        let (mut added_zero, mut best) =
            (false, None::<((usize, u32, usize), Vec<usize>, Vec<usize>)>);
        for eg in cands {
            if comp.left.len() >= MAX_BIP_SIDE {
                break;
            }
            let Some((nr, cs, cr)) = eval_left_cand(eng, &comp, eg) else {
                continue;
            };
            if nr == 0 {
                comp.commit(eg, &cs, &cr);
                added_zero = true;
            } else if nr <= 4 && comp.right.len() + nr <= MAX_BIP_SIDE {
                let key = (nr, eng.alive[eg], eg);
                if best.as_ref().is_none_or(|b| key < b.0) {
                    best = Some((key, cs, cr));
                }
            }
        }
        if comp.left.len() >= comp.right.len() {
            break;
        } else if !added_zero {
            let Some(((_, _, eg), cs, cr)) = best else {
                break;
            };
            comp.commit(eg, &cs, &cr);
        }
    }
    Some(comp)
}

fn eval_left_cand(
    eng: &ExactOneEngine,
    comp: &BipComp,
    eg: usize,
) -> Option<(usize, Vec<usize>, Vec<usize>)> {
    let surv = eng.surv(eg);
    let (mut rgs, mut new_r) = (Vec::with_capacity(surv.len()), Vec::new());
    for &lit in &surv {
        if comp.owner.contains_key(&lit) {
            return None;
        }
        let c = eng.l2g[lit]
            .iter()
            .copied()
            .find(|&c| c != eg && comp.right.contains(&c))
            .or_else(|| {
                let f = eng.l2g[lit]
                    .iter()
                    .copied()
                    .filter(|&c| c != eg && !comp.left.contains(&c) && eng.tlit[c] == usize::MAX)
                    .min_by_key(|&c| (eng.alive[c], c))?;
                if !new_r.contains(&f) {
                    new_r.push(f);
                }
                Some(f)
            })?;
        rgs.push(c);
    }
    Some((new_r.len(), surv, rgs))
}

fn filter_bip_comp(eng: &mut ExactOneEngine, comp: &BipComp) -> Result<(), ()> {
    let (nl, nr) = (comp.left.len(), comp.right.len());
    let mut adj_l = vec![Vec::new(); nl];
    for &(li, rj, _) in &comp.edges {
        if !adj_l[li].contains(&rj) {
            adj_l[li].push(rj);
        }
    }
    let (matched, ml, mr) = kuhn_matching(nl, nr, &adj_l);
    if matched < nl {
        return Err(());
    }
    let nn = nl + nr;
    let (mut dir, mut rev) = (vec![Vec::new(); nn], vec![Vec::new(); nn]);
    for (li, nbrs) in adj_l.iter().enumerate() {
        let m = ml[li];
        dir[nl + m].push(li);
        rev[li].push(nl + m);
        for &rj in nbrs {
            if rj != m {
                dir[li].push(nl + rj);
                rev[nl + rj].push(li);
            }
        }
    }
    let mut reach = vec![false; nn];
    for (rj, &owner) in mr.iter().enumerate() {
        if owner == usize::MAX {
            dfs_mark(nl + rj, &rev, &mut reach, None);
        }
    }
    let mut scc = vec![usize::MAX; nn];
    let (mut vis, mut ord, mut mem, mut cid) =
        (vec![false; nn], Vec::with_capacity(nn), Vec::new(), 0);
    for u in 0..nn {
        dfs_mark(u, &dir, &mut vis, Some(&mut ord));
    }
    vis.fill(false);
    for &u in ord.iter().rev() {
        if !vis[u] {
            mem.clear();
            dfs_mark(u, &rev, &mut vis, Some(&mut mem));
            for &w in &mem {
                scc[w] = cid;
            }
            cid += 1;
        }
    }
    let mut to_fix = Vec::new();
    for &(li, rj, lit) in &comp.edges {
        if ml[li] != rj && scc[li] != scc[nl + rj] && !reach[nl + rj] {
            to_fix.push(lit ^ 1);
        }
    }
    for (rj, &rg) in comp.right.iter().enumerate() {
        if !reach[nl + rj] {
            for &lit in &eng.lits[rg] {
                if eng.val(lit) == 0
                    && !comp
                        .owner
                        .get(&lit)
                        .is_some_and(|&(li, ro)| ro == rj && !reach[li])
                {
                    to_fix.push(lit ^ 1);
                }
            }
        }
    }
    eng.fix_perm(&to_fix)
}

fn dfs_mark(u: usize, adj: &[Vec<usize>], vis: &mut [bool], mut out: Option<&mut Vec<usize>>) {
    if vis[u] {
        return;
    }
    vis[u] = true;
    for &v in &adj[u] {
        dfs_mark(v, adj, vis, out.as_deref_mut());
    }
    if let Some(o) = out {
        o.push(u);
    }
}

fn kuhn_matching(nl: usize, nr: usize, adj: &[Vec<usize>]) -> (usize, Vec<usize>, Vec<usize>) {
    fn dfs(u: usize, adj: &[Vec<usize>], mr: &mut [usize], seen: &mut [u32], st: u32) -> bool {
        if seen[u] == st {
            return false;
        }
        seen[u] = st;
        for &v in &adj[u] {
            if mr[v] == usize::MAX || dfs(mr[v], adj, mr, seen, st) {
                mr[v] = u;
                return true;
            }
        }
        false
    }
    let (mut ml, mut mr, mut seen, mut m) = (
        vec![usize::MAX; nl],
        vec![usize::MAX; nr],
        vec![0u32; nl],
        0,
    );
    for u in 0..nl {
        m += usize::from(dfs(u, adj, &mut mr, &mut seen, (u + 1) as u32));
    }
    for (v, &u) in mr.iter().enumerate() {
        if u != usize::MAX {
            ml[u] = v;
        }
    }
    (m, ml, mr)
}

fn run_all_alt_probing(eng: &mut ExactOneEngine, budget: Budget) -> Result<(), ()> {
    let (mut seen, mut stamp, mut probed) = (vec![0u32; eng.l2g.len()], 0u32, 0usize);
    for (_, g) in eng.sorted_open_eqs(MAX_PROBE_LEN) {
        if probed >= MAX_GROUPS_PROBED
            || eng.steps >= MAX_PROP_STEPS
            || (probed.is_multiple_of(32) && budget.is_time_exceeded())
        {
            break;
        }
        if eng.tlit[g] != usize::MAX {
            continue;
        }
        let alts = eng.surv(g);
        match alts.len() {
            0 => return Err(()),
            1 => eng.fix_perm(&alts)?,
            2..=MAX_PROBE_LEN => {
                probed += 1;
                probe_group(eng, &alts, &mut seen, &mut stamp)?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn probe_group(
    eng: &mut ExactOneEngine,
    alts: &[usize],
    seen: &mut [u32],
    stamp: &mut u32,
) -> Result<(), ()> {
    let (mut common, mut failed, mut surv, mut done) = (Vec::new(), Vec::new(), 0usize, true);
    for &alt in alts {
        if eng.steps >= MAX_PROP_STEPS {
            done = false;
            break;
        }
        let cp = (eng.trail.len(), eng.tundo.len(), eng.aundo.len());
        match eng
            .enqueue(alt)
            .and_then(|()| eng.propagate(cp.0, MAX_PROP_STEPS))
        {
            Err(()) => {
                eng.undo(cp);
                failed.push(alt ^ 1);
            }
            Ok(fin) => {
                surv += 1;
                if surv == 1 {
                    common.extend_from_slice(&eng.trail[cp.0..]);
                } else if !common.is_empty() {
                    *stamp += 1;
                    for &l in &eng.trail[cp.0..] {
                        seen[l] = *stamp;
                    }
                    common.retain(|&l| seen[l] == *stamp);
                }
                eng.undo(cp);
                if !fin {
                    done = false;
                    break;
                }
            }
        }
    }
    eng.fix_perm(&failed)?;
    if done {
        match surv {
            0 => return Err(()),
            2.. => eng.fix_perm(&common)?,
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::paranoia::DebugSolution;
    use crate::presolve::{PresolveStatus, presolve_mip};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    fn bin(name: &str, obj: f64) -> Variable {
        Variable {
            name: name.into(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        }
    }

    fn eq_row(name: &str, cols: &[u32], vals: &[f64], rhs: f64) -> ConstraintRow {
        ConstraintRow {
            name: name.into(),
            sense: RowSense::Eq,
            lhs: rhs,
            rhs,
            cols: cols.iter().copied().map(ColIdx).collect(),
            vals: vals.to_vec(),
        }
    }

    fn le_row(name: &str, cols: &[u32], vals: &[f64], rhs: f64) -> ConstraintRow {
        ConstraintRow {
            name: name.into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: cols.iter().copied().map(ColIdx).collect(),
            vals: vals.to_vec(),
        }
    }

    #[test]
    fn all_alternative_probing_deduces_common_implication_under_paranoia() {
        let prob = MipProblem::new(
            "all_alt_common".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin("x0", 1.0),
                bin("x1", 2.0),
                bin("y", -10.0),
                bin("x2", 1.0),
                bin("x3", 1.0),
            ],
            vec![
                eq_row("e0", &[0, 1], &[1.0, 1.0], 1.0),
                eq_row("e1", &[3, 4], &[1.0, 1.0], 1.0),
                le_row("a0", &[0, 2], &[1.0, 1.0], 1.0),
                le_row("a1", &[1, 2], &[1.0, 1.0], 1.0),
                le_row("a2", &[2, 3], &[1.0, 1.0], 1.0),
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0, 1.0, 0.0], 1e-6);
        let init = PresolveState::init(&prob, Some(&dbg));
        assert!(init.is_ok());
        if let Ok(mut st) = init {
            assert_eq!(
                run_exact_one_presolve(&mut st, Budget::unbounded()),
                PassResult::Changed
            );
            assert!(st.lb[2].abs() < 1e-9);
            assert!(st.ub[2].abs() < 1e-9);
            assert!(st.ub[0] - st.lb[0] > 0.5);
            assert!(st.ub[1] - st.lb[1] > 0.5);
        }

        let pre = presolve_mip(&prob, Some(&dbg));
        assert_ne!(pre.status, PresolveStatus::Infeasible);
        assert!(pre.orig_ub[2].abs() < 1e-9);
    }

    #[test]
    fn failed_literal_cascade_proves_3_cycle_infeasible_at_zero_nodes() {
        let prob = MipProblem::new(
            "failed_lit_3cycle".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin("a0", 0.0),
                bin("a1", 0.0),
                bin("b0", 0.0),
                bin("b1", 0.0),
                bin("c0", 0.0),
                bin("c1", 0.0),
            ],
            vec![
                eq_row("ea", &[0, 1], &[1.0, 1.0], 1.0),
                eq_row("eb", &[2, 3], &[1.0, 1.0], 1.0),
                eq_row("ec", &[4, 5], &[1.0, 1.0], 1.0),
                le_row("ab0", &[0, 2], &[1.0, 1.0], 1.0),
                le_row("ab1", &[1, 3], &[1.0, 1.0], 1.0),
                le_row("bc0", &[2, 4], &[1.0, 1.0], 1.0),
                le_row("bc1", &[3, 5], &[1.0, 1.0], 1.0),
                le_row("ca0", &[4, 0], &[1.0, 1.0], 1.0),
                le_row("ca1", &[5, 1], &[1.0, 1.0], 1.0),
            ],
        );
        let init = PresolveState::init(&prob, None);
        assert!(init.is_ok());
        if let Ok(mut st) = init {
            assert_eq!(
                run_exact_one_presolve(&mut st, Budget::unbounded()),
                PassResult::Infeasible
            );
        }
        assert_eq!(presolve_mip(&prob, None).status, PresolveStatus::Infeasible);
    }

    #[test]
    fn regin_matching_and_hall_set_filtering_4x4_assignment_under_paranoia() {
        let vars = vec![
            bin("x00", 1.0),
            bin("x01", 2.0),
            bin("x10", 2.0),
            bin("x11", 1.0),
            bin("x20", -5.0),
            bin("x21", -5.0),
            bin("x22", 3.0),
            bin("x30", -5.0),
            bin("x31", -5.0),
            bin("x32", -5.0),
            bin("x33", 4.0),
        ];
        let rows = vec![
            eq_row("r0", &[0, 1], &[1.0, 1.0], 1.0),
            eq_row("r1", &[2, 3], &[1.0, 1.0], 1.0),
            eq_row("r2", &[4, 5, 6], &[1.0, 1.0, 1.0], 1.0),
            eq_row("r3", &[7, 8, 9, 10], &[1.0, 1.0, 1.0, 1.0], 1.0),
            le_row("c0", &[0, 2, 4, 7], &[1.0, 1.0, 1.0, 1.0], 1.0),
            le_row("c1", &[1, 3, 5, 8], &[1.0, 1.0, 1.0, 1.0], 1.0),
            le_row("c2", &[6, 9], &[1.0, 1.0], 1.0),
        ];
        let prob = MipProblem::new(
            "hall_4x4".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let dbg = DebugSolution::new(
            vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            1e-6,
        );
        let init = PresolveState::init(&prob, Some(&dbg));
        assert!(init.is_ok());
        if let Ok(mut st) = init {
            assert_eq!(
                run_exact_one_presolve(&mut st, Budget::unbounded()),
                PassResult::Changed
            );
            assert!(st.ub[4].abs() < 1e-9);
            assert!(st.ub[5].abs() < 1e-9);
            assert!((st.lb[6] - 1.0).abs() < 1e-9);
            assert!(st.ub[7].abs() < 1e-9);
            assert!(st.ub[8].abs() < 1e-9);
            assert!(st.ub[9].abs() < 1e-9);
            assert!((st.lb[10] - 1.0).abs() < 1e-9);
        }

        let pre = presolve_mip(&prob, Some(&dbg));
        assert_ne!(pre.status, PresolveStatus::Infeasible);
        assert!(pre.orig_ub[4].abs() < 1e-9);
        assert!(pre.orig_ub[5].abs() < 1e-9);
        assert!((pre.orig_lb[6] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn hall_triple_regin_scc_and_infeasible_hall_violation() {
        let vars = vec![
            bin("x00", 1.0),
            bin("x01", 1.0),
            bin("x11", 1.0),
            bin("x12", 1.0),
            bin("x20", 1.0),
            bin("x22", 1.0),
            bin("x30", -5.0),
            bin("x31", -5.0),
            bin("x32", -5.0),
            bin("x33", 2.0),
        ];
        let rows = vec![
            eq_row("r0", &[0, 1], &[1.0, 1.0], 1.0),
            eq_row("r1", &[2, 3], &[1.0, 1.0], 1.0),
            eq_row("r2", &[4, 5], &[1.0, 1.0], 1.0),
            eq_row("r3", &[6, 7, 8, 9], &[1.0, 1.0, 1.0, 1.0], 1.0),
            le_row("c0", &[0, 4, 6], &[1.0, 1.0, 1.0], 1.0),
            le_row("c1", &[1, 2, 7], &[1.0, 1.0, 1.0], 1.0),
            le_row("c2", &[3, 5, 8], &[1.0, 1.0, 1.0], 1.0),
        ];
        let prob = MipProblem::new(
            "hall_triple_scc".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], 1e-6);
        let init = PresolveState::init(&prob, Some(&dbg));
        assert!(init.is_ok());
        if let Ok(mut st) = init {
            assert_eq!(
                run_exact_one_presolve(&mut st, Budget::unbounded()),
                PassResult::Changed
            );
            assert!(st.ub[6].abs() < 1e-9);
            assert!(st.ub[7].abs() < 1e-9);
            assert!(st.ub[8].abs() < 1e-9);
            assert!((st.lb[9] - 1.0).abs() < 1e-9);
        }

        let unsat = MipProblem::new(
            "hall_unsat_3into2".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin("x00", 0.0),
                bin("x01", 0.0),
                bin("x10", 0.0),
                bin("x11", 0.0),
                bin("x20", 0.0),
                bin("x21", 0.0),
            ],
            vec![
                eq_row("r0", &[0, 1], &[1.0, 1.0], 1.0),
                eq_row("r1", &[2, 3], &[1.0, 1.0], 1.0),
                eq_row("r2", &[4, 5], &[1.0, 1.0], 1.0),
                le_row("c0", &[0, 2, 4], &[1.0, 1.0, 1.0], 1.0),
                le_row("c1", &[1, 3, 5], &[1.0, 1.0, 1.0], 1.0),
            ],
        );
        let init_u = PresolveState::init(&unsat, None);
        assert!(init_u.is_ok());
        if let Ok(mut st) = init_u {
            assert_eq!(
                run_exact_one_presolve(&mut st, Budget::unbounded()),
                PassResult::Infeasible
            );
        }
        assert_eq!(
            presolve_mip(&unsat, None).status,
            PresolveStatus::Infeasible
        );
    }

    #[test]
    fn non_square_regin_preserves_free_column_alternatives_under_paranoia() {
        let vars = vec![
            bin("x00", 1.0),
            bin("x01", 1.0),
            bin("x10", 1.0),
            bin("x11", 1.0),
            bin("x20", -5.0),
            bin("x21", -5.0),
            bin("x22", 2.0),
            bin("x23", 1.0),
        ];
        let rows = vec![
            eq_row("r0", &[0, 1], &[1.0, 1.0], 1.0),
            eq_row("r1", &[2, 3], &[1.0, 1.0], 1.0),
            eq_row("r2", &[4, 5, 6, 7], &[1.0, 1.0, 1.0, 1.0], 1.0),
            le_row("c0", &[0, 2, 4], &[1.0, 1.0, 1.0], 1.0),
            le_row("c1", &[1, 3, 5], &[1.0, 1.0, 1.0], 1.0),
        ];
        let prob = MipProblem::new(
            "non_square_regin".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let dbg_c3 = DebugSolution::new(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], 1e-6);
        let dbg_c2 = DebugSolution::new(vec![0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 1e-6);
        for dbg in [&dbg_c3, &dbg_c2] {
            let init = PresolveState::init(&prob, Some(dbg));
            assert!(init.is_ok());
            if let Ok(mut st) = init {
                assert_eq!(
                    run_exact_one_presolve(&mut st, Budget::unbounded()),
                    PassResult::Changed
                );
                assert!(st.ub[4].abs() < 1e-9);
                assert!(st.ub[5].abs() < 1e-9);
                assert!(st.ub[6] - st.lb[6] > 0.5);
                assert!(st.ub[7] - st.lb[7] > 0.5);
            }
        }
    }

    #[test]
    fn complemented_exact_one_and_non_binary_row_guard_under_paranoia() {
        // Complemented exact-one: x0 + x1 + x2 = 2 <=> ~x0 + ~x1 + ~x2 = 1.
        // Plus scaled exact-one: 3*x3 + 3*x4 = 3 <=> x3 + x4 = 1.
        // Clauses: ~x0 + y <= 1 (i.e. y - x0 <= 0), ~x1 + y <= 1, ~x2 + y <= 1
        // => all 3 alternatives (~x0=1, ~x1=1, ~x2=1) force y = 0!
        // Also includes a continuous variable row that must be safely ignored.
        let prob = MipProblem::new(
            "comp_exact_one".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin("x0", 1.0),
                bin("x1", 1.0),
                bin("x2", 1.0),
                bin("y", -10.0),
                bin("x3", 1.0),
                bin("x4", 1.0),
                Variable {
                    name: "z_cont".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 0.0,
                },
            ],
            vec![
                eq_row("e_comp", &[0, 1, 2], &[1.0, 1.0, 1.0], 2.0),
                eq_row("e_scaled", &[4, 5], &[3.0, 3.0], 3.0),
                le_row("imp0", &[3, 0], &[1.0, -1.0], 0.0),
                le_row("imp1", &[3, 1], &[1.0, -1.0], 0.0),
                le_row("imp2", &[3, 2], &[1.0, -1.0], 0.0),
                eq_row("cont_row", &[0, 6], &[1.0, 1.0], 1.0),
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0], 1e-6);
        let init = PresolveState::init(&prob, Some(&dbg));
        assert!(init.is_ok());
        if let Ok(mut st) = init {
            assert_eq!(
                run_exact_one_presolve(&mut st, Budget::unbounded()),
                PassResult::Changed
            );
            assert!(st.lb[3].abs() < 1e-9);
            assert!(st.ub[3].abs() < 1e-9);
        }
    }
}

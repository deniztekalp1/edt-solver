use crate::budget::{Budget, Timer};
use crate::index::NodeId;
use crate::lp::LpProblem;
use crate::problem::MipProblem;
use crate::reformulate::lattice::detect_exact_obj_lattice;
use crate::reformulate::rational::Rat128;
use crate::search::leaf::paranoia_assert_node_not_pruned;
use crate::search::root::{RootEnv, RootState};
use crate::search::root_lp::finish_root_infeasible;
use crate::search::separator_detect::{
    CertEdge, CertVertex, ColoringModel, NonKColorableCert, VerifiedColorBound,
    extract_coloring_model, passes_cheap_screen, verify_non_k_colorable_certificate,
};
use crate::search::types::{ObjLattice, SearchOutput, round_min_dual_to_lattice};
use crate::stats::{HeurCallRecord, HeurOutcome, HeurPhase, TraceEvent};
use crate::toggles::Component;
use std::cmp::Reverse;
use std::collections::{BTreeSet, VecDeque};

const SEPARATOR_WORK_CAP: u64 = 5_000_000;
const SEPARATOR_TIME_CAP_S: f64 = 5.0;
const BLOCK_PRIMAL_VISITS: usize = 5_000;
const PER_BLOCK_DUAL_VISITS: usize = 25_000;
const TOTAL_DUAL_VISITS: usize = 200_000;
const SHRINK_DELETE_VISITS: usize = 2_000;
const REPLAY_MAX_VISITS: usize = 100_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    pub verts: Vec<usize>,
    pub local_adj: Vec<Vec<usize>>,
    pub num_edges: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KColorResult {
    Colorable(Vec<usize>),
    Uncolorable { visits: usize },
    BudgetExceeded,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObstructionSubgraph {
    pub orig_verts: Vec<usize>,
    pub local_edges: Vec<(usize, usize)>,
}

fn finalize_block(block_edges: &[(usize, usize)], g2l: &mut [usize]) -> Block {
    let mut verts: Vec<usize> = block_edges.iter().flat_map(|&(u, v)| [u, v]).collect();
    verts.sort_unstable();
    verts.dedup();
    for (li, &g) in verts.iter().enumerate() {
        g2l[g] = li;
    }
    let mut local_adj = vec![Vec::new(); verts.len()];
    for &(u, v) in block_edges {
        local_adj[g2l[u]].push(g2l[v]);
        local_adj[g2l[v]].push(g2l[u]);
    }
    for nbrs in &mut local_adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }
    let num_edges = local_adj.iter().map(Vec::len).sum::<usize>() / 2;
    for &g in &verts {
        g2l[g] = usize::MAX;
    }
    Block {
        verts,
        local_adj,
        num_edges,
    }
}

#[must_use]
pub fn biconnected_components(adj: &[Vec<usize>]) -> Vec<Block> {
    let n = adj.len();
    crate::work::add((n + adj.iter().map(Vec::len).sum::<usize>()).max(1) as u64);
    let (mut disc, mut low, mut timer) = (vec![u32::MAX; n], vec![0u32; n], 0u32);
    let (mut edge_stack, mut block_edges, mut g2l, mut stack, mut blocks) = (
        Vec::new(),
        Vec::new(),
        vec![usize::MAX; n],
        Vec::new(),
        Vec::new(),
    );

    for root in (0..n).filter(|&r| !adj[r].is_empty()) {
        if disc[root] != u32::MAX {
            continue;
        }
        disc[root] = timer;
        low[root] = timer;
        timer += 1;
        stack.push((root, 0usize, usize::MAX));
        while let Some((u, next_idx, parent)) = stack.last_mut() {
            let (u, parent) = (*u, *parent);
            if *next_idx < adj[u].len() {
                let v = adj[u][*next_idx];
                *next_idx += 1;
                if disc[v] == u32::MAX {
                    edge_stack.push((u, v));
                    disc[v] = timer;
                    low[v] = timer;
                    timer += 1;
                    stack.push((v, 0, u));
                } else if v != parent && disc[v] < disc[u] {
                    edge_stack.push((u, v));
                    low[u] = low[u].min(disc[v]);
                }
            } else {
                stack.pop();
                if parent != usize::MAX {
                    low[parent] = low[parent].min(low[u]);
                    if low[u] >= disc[parent] {
                        block_edges.clear();
                        while let Some(e) = edge_stack.pop() {
                            block_edges.push(e);
                            if e == (parent, u) {
                                break;
                            }
                        }
                        if !block_edges.is_empty() {
                            blocks.push(finalize_block(&block_edges, &mut g2l));
                        }
                    }
                }
            }
        }
    }
    blocks.sort_unstable_by_key(|b| (b.verts.len(), b.num_edges, b.verts[0]));
    blocks
}

#[must_use]
pub fn glue_block_colorings(
    num_verts: usize,
    adj: &[Vec<usize>],
    blocks: &[Block],
    block_colors: &[Vec<usize>],
) -> Option<(usize, Vec<usize>)> {
    (blocks.len() == block_colors.len()).then_some(())?;
    let mut vert_blocks = vec![Vec::new(); num_verts];
    for (b_idx, block) in blocks.iter().enumerate() {
        (block_colors[b_idx].len() == block.verts.len()).then_some(())?;
        for &v in &block.verts {
            vert_blocks[v].push(b_idx);
        }
    }
    let (mut global_color, mut block_done, mut queue) = (
        vec![usize::MAX; num_verts],
        vec![false; blocks.len()],
        VecDeque::new(),
    );
    for start_b in 0..blocks.len() {
        if block_done[start_b] {
            continue;
        }
        block_done[start_b] = true;
        for (li, &v) in blocks[start_b].verts.iter().enumerate() {
            global_color[v] = block_colors[start_b][li];
            queue.push_back(v);
        }
        while let Some(art_v) = queue.pop_front() {
            let target_c = global_color[art_v];
            for &b_idx in &vert_blocks[art_v] {
                if block_done[b_idx] {
                    continue;
                }
                block_done[b_idx] = true;
                let block = &blocks[b_idx];
                let local_c = block_colors[b_idx][block.verts.binary_search(&art_v).ok()?];
                for (li, &v) in block.verts.iter().enumerate() {
                    let raw = block_colors[b_idx][li];
                    let mapped = if raw == local_c {
                        target_c
                    } else if raw == target_c {
                        local_c
                    } else {
                        raw
                    };
                    if global_color[v] == usize::MAX {
                        global_color[v] = mapped;
                        queue.push_back(v);
                    } else if global_color[v] != mapped {
                        return None;
                    }
                }
            }
        }
    }
    for c in &mut global_color {
        if *c == usize::MAX {
            *c = 0;
        }
    }
    adj.iter()
        .enumerate()
        .all(|(u, nbrs)| nbrs.iter().all(|&v| global_color[u] != global_color[v]))
        .then(|| {
            let num_colors = global_color.iter().copied().max().map_or(0, |m| m + 1);
            (num_colors, global_color)
        })
}

#[must_use]
pub fn dsatur_greedy(adj: &[Vec<usize>], budget: Budget) -> Option<(usize, Vec<usize>)> {
    let n = adj.len();
    if n == 0 {
        return Some((0, Vec::new()));
    }
    let (mut sat_deg, mut nbr_mask, mut nbr_overflow, mut color) = (
        vec![0usize; n],
        vec![0u64; n],
        vec![None::<BTreeSet<usize>>; n],
        vec![usize::MAX; n],
    );
    let mut pq: BTreeSet<(usize, usize, Reverse<usize>)> = adj
        .iter()
        .enumerate()
        .map(|(v, nb)| (0, nb.len(), Reverse(v)))
        .collect();
    crate::work::add(n as u64);
    let (mut max_c, mut colored) = (0usize, 0usize);
    while let Some((_, _, Reverse(v))) = pq.pop_last() {
        colored += 1;
        if colored.is_multiple_of(256) && budget.is_stopped() {
            return None;
        }
        let c = if nbr_mask[v] == u64::MAX {
            let mut c = 64usize;
            while nbr_overflow[v].as_ref().is_some_and(|s| s.contains(&c)) {
                c += 1;
            }
            c
        } else {
            nbr_mask[v].trailing_ones() as usize
        };
        color[v] = c;
        max_c = max_c.max(c);
        crate::work::add(adj[v].len().max(1) as u64);
        for &u in adj[v].iter().filter(|&&u| color[u] == usize::MAX) {
            let added = if c < 64 {
                let bit = 1u64 << c;
                let fresh = (nbr_mask[u] & bit) == 0;
                nbr_mask[u] |= bit;
                fresh
            } else {
                nbr_overflow[u].get_or_insert_with(BTreeSet::new).insert(c)
            };
            if added {
                let deg_u = adj[u].len();
                pq.remove(&(sat_deg[u], deg_u, Reverse(u)));
                sat_deg[u] += 1;
                pq.insert((sat_deg[u], deg_u, Reverse(u)));
            }
        }
    }
    Some((max_c + 1, color))
}

fn induced_adj(adj: &[Vec<usize>], active: &[bool]) -> (Vec<usize>, Vec<Vec<usize>>) {
    let active_ids: Vec<usize> = (0..adj.len()).filter(|&v| active[v]).collect();
    let mut map = vec![usize::MAX; adj.len()];
    for (ni, &old) in active_ids.iter().enumerate() {
        map[old] = ni;
    }
    let sub_adj = active_ids
        .iter()
        .map(|&old| {
            adj[old]
                .iter()
                .filter_map(|&u| (map[u] != usize::MAX).then_some(map[u]))
                .collect()
        })
        .collect();
    (active_ids, sub_adj)
}

struct ExactColorState<'a> {
    adj: &'a [Vec<usize>],
    k: usize,
    color: Vec<usize>,
    forb_cnt: Vec<u16>,
    sat_mask: Vec<u64>,
}

impl ExactColorState<'_> {
    fn assign_and_check(&mut self, v: usize, c: usize) -> bool {
        self.color[v] = c;
        let (bit, full) = (
            1u64 << c,
            if self.k == 64 {
                u64::MAX
            } else {
                (1u64 << self.k) - 1
            },
        );
        let mut ok = true;
        for &u in &self.adj[v] {
            let slot = u * self.k + c;
            if self.forb_cnt[slot] == 0 {
                self.sat_mask[u] |= bit;
                ok &= !(self.color[u] == usize::MAX && self.sat_mask[u] == full);
            }
            self.forb_cnt[slot] += 1;
        }
        ok
    }
    fn unassign(&mut self, v: usize, c: usize) {
        self.color[v] = usize::MAX;
        let bit = 1u64 << c;
        for &u in &self.adj[v] {
            let slot = u * self.k + c;
            self.forb_cnt[slot] -= 1;
            if self.forb_cnt[slot] == 0 {
                self.sat_mask[u] &= !bit;
            }
        }
    }
    fn pick_next(&self) -> Option<usize> {
        (0..self.adj.len())
            .filter(|&v| self.color[v] == usize::MAX)
            .max_by_key(|&v| (self.sat_mask[v].count_ones(), self.adj[v].len(), Reverse(v)))
    }
}

fn solve_core_k_color(
    core_adj: &[Vec<usize>],
    k: usize,
    max_visits: usize,
    budget: Budget,
) -> KColorResult {
    let n = core_adj.len();
    let Some(start) = (0..n).max_by_key(|&v| (core_adj[v].len(), Reverse(v))) else {
        return KColorResult::Colorable(Vec::new());
    };
    let (mut clique, mut cands) = (vec![start], core_adj[start].clone());
    while let Some(&next) = cands
        .iter()
        .max_by_key(|&&v| (core_adj[v].len(), Reverse(v)))
    {
        clique.push(next);
        cands.retain(|&u| u != next && core_adj[next].binary_search(&u).is_ok());
    }
    if clique.len() > k {
        return KColorResult::Uncolorable { visits: 1 };
    }
    let mut st = ExactColorState {
        adj: core_adj,
        k,
        color: vec![usize::MAX; n],
        forb_cnt: vec![0u16; n * k],
        sat_mask: vec![0u64; n],
    };
    for (c, &v) in clique.iter().enumerate() {
        if !st.assign_and_check(v, c) {
            return KColorResult::Uncolorable { visits: 1 };
        }
    }
    let Some(first_v) = st.pick_next() else {
        return KColorResult::Colorable(st.color);
    };
    let (mut stack, mut visits) = (
        vec![(
            first_v,
            0usize,
            (clique.len() + 1).min(k),
            clique.len(),
            None::<usize>,
        )],
        0usize,
    );
    while let Some((v, next_c, c_limit, prev_used, assigned)) = stack.last_mut() {
        let (v, c_limit, prev_used) = (*v, *c_limit, *prev_used);
        if let Some(prev_c) = assigned.take() {
            st.unassign(v, prev_c);
        }
        let mut advanced = false;
        while *next_c < c_limit {
            let c = *next_c;
            *next_c += 1;
            if (st.sat_mask[v] & (1u64 << c)) != 0 {
                continue;
            }
            visits += 1;
            if visits.is_multiple_of(64) {
                crate::work::add(64);
                if budget.is_stopped() {
                    return KColorResult::BudgetExceeded;
                }
            }
            if visits > max_visits {
                return KColorResult::BudgetExceeded;
            }
            if !st.assign_and_check(v, c) {
                st.unassign(v, c);
                continue;
            }
            *assigned = Some(c);
            let new_used = prev_used.max(c + 1);
            let Some(next_v) = st.pick_next() else {
                return KColorResult::Colorable(st.color);
            };
            stack.push((next_v, 0, (new_used + 1).min(k), new_used, None));
            advanced = true;
            break;
        }
        if !advanced {
            stack.pop();
        }
    }
    crate::work::add((visits % 64) as u64);
    KColorResult::Uncolorable {
        visits: visits.max(1),
    }
}

#[must_use]
pub fn check_k_colorable(
    adj: &[Vec<usize>],
    k: usize,
    max_visits: usize,
    budget: Budget,
) -> KColorResult {
    let n = adj.len();
    if n == 0 {
        return KColorResult::Colorable(Vec::new());
    }
    if k == 0 {
        return KColorResult::Uncolorable { visits: 1 };
    }
    if k > 64 {
        return KColorResult::BudgetExceeded;
    }
    if k == 1 {
        return if adj.iter().any(|nb| !nb.is_empty()) {
            KColorResult::Uncolorable { visits: 1 }
        } else {
            KColorResult::Colorable(vec![0; n])
        };
    }
    let (mut deg, mut active, mut peel, mut q): (
        Vec<usize>,
        Vec<bool>,
        Vec<usize>,
        VecDeque<usize>,
    ) = (
        adj.iter().map(Vec::len).collect(),
        vec![true; n],
        Vec::new(),
        VecDeque::new(),
    );
    for (v, _) in deg.iter().enumerate().filter(|&(_, &d)| d < k) {
        active[v] = false;
        q.push_back(v);
    }
    while let Some(v) = q.pop_front() {
        peel.push(v);
        for &u in &adj[v] {
            if active[u] {
                deg[u] -= 1;
                if deg[u] < k {
                    active[u] = false;
                    q.push_back(u);
                }
            }
        }
    }
    let (core_verts, core_adj) = induced_adj(adj, &active);
    match solve_core_k_color(&core_adj, k, max_visits, budget) {
        KColorResult::Colorable(core_col) => {
            let mut full = vec![usize::MAX; n];
            for (ci, &v) in core_verts.iter().enumerate() {
                full[v] = core_col[ci];
            }
            for &v in peel.iter().rev() {
                full[v] = adj[v]
                    .iter()
                    .filter(|&&u| full[u] < 64)
                    .fold(0u64, |m, &u| m | (1u64 << full[u]))
                    .trailing_ones() as usize;
            }
            KColorResult::Colorable(full)
        }
        res @ (KColorResult::Uncolorable { .. } | KColorResult::BudgetExceeded) => res,
    }
}

#[must_use]
pub fn shrink_obstruction(
    block: &Block,
    k: usize,
    per_delete_visits: usize,
    budget: Budget,
) -> ObstructionSubgraph {
    let n = block.verts.len();
    let mut active = vec![true; n];
    if n <= 48 && n > k + 1 {
        let mut changed = true;
        while changed && !budget.is_stopped() {
            changed = false;
            let mut order: Vec<usize> = (0..n).filter(|&v| active[v]).collect();
            order.sort_unstable_by_key(|&v| {
                (block.local_adj[v].iter().filter(|&&u| active[u]).count(), v)
            });
            for v in order {
                if budget.is_stopped() {
                    break;
                }
                active[v] = false;
                if matches!(
                    check_k_colorable(
                        &induced_adj(&block.local_adj, &active).1,
                        k,
                        per_delete_visits,
                        budget
                    ),
                    KColorResult::Uncolorable { .. }
                ) {
                    changed = true;
                } else {
                    active[v] = true;
                }
            }
        }
    }
    let (active_ids, sub_adj) = induced_adj(&block.local_adj, &active);
    ObstructionSubgraph {
        orig_verts: active_ids.iter().map(|&li| block.verts[li]).collect(),
        local_edges: sub_adj
            .iter()
            .enumerate()
            .flat_map(|(u, nb)| nb.iter().filter(move |&&v| u < v).map(move |&v| (u, v)))
            .collect(),
    }
}

#[must_use]
pub fn build_certificate(
    model: &ColoringModel,
    obs: &ObstructionSubgraph,
    k: usize,
) -> Option<NonKColorableCert> {
    let sub_verts = obs
        .orig_verts
        .iter()
        .map(|&v| CertVertex {
            x_cols: model.x_cols[v].clone(),
            choice_row: model.choice_rows[v],
            act_rows: model.act_rows.get(v).cloned().unwrap_or_default(),
        })
        .collect();
    let sub_edges = obs
        .local_edges
        .iter()
        .map(|&(lu, lv)| {
            Some(CertEdge {
                u: lu,
                v: lv,
                conflict_rows: model
                    .find_edge_witnesses(obs.orig_verts[lu], obs.orig_verts[lv])?
                    .to_vec(),
            })
        })
        .collect::<Option<_>>()?;
    Some(NonKColorableCert {
        num_colors: model.num_colors,
        color_cols: model.color_cols.clone(),
        color_cost: model.color_cost,
        k,
        sub_verts,
        sub_edges,
    })
}

fn lift_and_accept_coloring(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    model: &ColoringModel,
    num_colors: usize,
    colors: &[usize],
) -> bool {
    if num_colors > model.num_colors
        || colors.len() != model.num_verts
        || colors.iter().any(|&c| c >= model.num_colors)
    {
        return false;
    }
    let (mut red_sol, mut used) = (
        vec![0.0; st.reduced.num_vars()],
        vec![false; model.num_colors],
    );
    for &(col_idx, val) in &model.rest_default_vals {
        red_sol[col_idx] = val;
    }
    for (vert, &c_slot) in colors.iter().enumerate() {
        red_sol[model.x_cols[vert][c_slot]] = 1.0;
        used[c_slot] = true;
    }
    for (slot, &c_col) in model.color_cols.iter().enumerate() {
        if used[slot] {
            red_sol[c_col] = 1.0;
        }
    }
    st.map
        .try_unmap_solution(&red_sol)
        .ok()
        .and_then(|orig| {
            st.inc.try_accept_obj(
                env.orig_problem,
                orig,
                NodeId(0),
                "root_pre_lp:separator_decomp",
                env.budget,
                st.trace,
            )
        })
        .is_some()
}

fn run_primal_coloring(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    model: &ColoringModel,
    blocks: &[Block],
    sub_budget: Budget,
) -> bool {
    let k_colors = model.num_colors;
    let (mut improved, mut best_colors) = (false, usize::MAX);
    if let Some((used, colors)) = dsatur_greedy(&model.adj, sub_budget)
        && used <= k_colors
        && lift_and_accept_coloring(env, st, model, used, &colors)
    {
        improved = true;
        best_colors = used;
    }
    let target = best_colors.saturating_sub(1).min(k_colors);
    let need_glue =
        best_colors > k_colors || (best_colors > 2 && blocks.len() > 1 && blocks.len() <= 2048);
    if !need_glue || target == 0 || sub_budget.is_stopped() || blocks.is_empty() {
        return improved;
    }
    let (mut block_cols, mut max_used) = (Vec::with_capacity(blocks.len()), 0usize);
    for block in blocks {
        let Some((mut used, mut bc)) = (!sub_budget.is_stopped())
            .then(|| dsatur_greedy(&block.local_adj, sub_budget))
            .flatten()
        else {
            return improved;
        };
        if used > target
            && block.verts.len() <= 48
            && let KColorResult::Colorable(exact_c) =
                check_k_colorable(&block.local_adj, target, BLOCK_PRIMAL_VISITS, sub_budget)
        {
            used = exact_c.iter().copied().max().map_or(0, |m| m + 1);
            bc = exact_c;
        }
        if used > k_colors || used >= best_colors {
            return improved;
        }
        max_used = max_used.max(used);
        block_cols.push(bc);
    }
    if max_used < best_colors
        && let Some((gu, gc)) =
            glue_block_colorings(model.num_verts, &model.adj, blocks, &block_cols)
        && gu <= k_colors
        && lift_and_accept_coloring(env, st, model, gu, &gc)
    {
        improved = true;
    }
    improved
}

fn exact_bound_to_min_f64(
    exact_min: Rat128,
    reduced: &MipProblem,
    reduced_lattice: Option<ObjLattice>,
    lattice_enabled: bool,
) -> f64 {
    let lifted = if lattice_enabled {
        detect_exact_obj_lattice(reduced)
            .and_then(|lat| {
                exact_min.ceil_to_lattice(
                    Rat128::from_f64_exact(lat.step)?,
                    Rat128::from_f64_exact(lat.offset)?,
                )
            })
            .unwrap_or(exact_min)
    } else {
        exact_min
    };
    if lattice_enabled {
        round_min_dual_to_lattice(lifted.to_f64_down(), reduced_lattice)
    } else {
        lifted.to_f64_down()
    }
}

enum DualStepOutcome {
    ProvenInfeasible,
    CertifiedLowerBound,
    NoProof,
}

fn prove_blocks_non_k_colorable(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    model: &ColoringModel,
    blocks: &[Block],
    trial_k: usize,
    sub_budget: Budget,
) -> DualStepOutcome {
    let mut total_visits = 0usize;
    for block in blocks {
        if sub_budget.is_stopped() || total_visits >= TOTAL_DUAL_VISITS {
            break;
        }
        if block.verts.len() <= trial_k
            || block.local_adj.iter().map(Vec::len).max().unwrap_or(0) < trial_k
        {
            continue;
        }
        let cap = PER_BLOCK_DUAL_VISITS.min(TOTAL_DUAL_VISITS - total_visits);
        match check_k_colorable(&block.local_adj, trial_k, cap, sub_budget) {
            KColorResult::Uncolorable { visits } => {
                total_visits += visits;
                let obs = shrink_obstruction(block, trial_k, SHRINK_DELETE_VISITS, sub_budget);
                let Some(cert) = build_certificate(model, &obs, trial_k) else {
                    continue;
                };
                match verify_non_k_colorable_certificate(
                    &st.reduced,
                    &cert,
                    REPLAY_MAX_VISITS,
                    sub_budget,
                ) {
                    Some(VerifiedColorBound::Infeasible) => {
                        if let Some(dbg) = st.debug_sol.as_ref()
                            && st
                                .inc
                                .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
                        {
                            paranoia_assert_node_not_pruned(true, "separator_decomp_infeasible");
                        }
                        return DualStepOutcome::ProvenInfeasible;
                    }
                    Some(VerifiedColorBound::LowerBound {
                        exact_min_bound, ..
                    }) => {
                        let cert_min = exact_bound_to_min_f64(
                            exact_min_bound,
                            &st.reduced,
                            st.reduced_obj_lattice,
                            env.config.toggles.is_enabled(Component::Lattice),
                        );
                        if cert_min.is_finite() {
                            st.root_min_dual = st.root_min_dual.max(cert_min);
                            st.certified_root_min_dual = Some(
                                st.certified_root_min_dual
                                    .map_or(cert_min, |p| p.max(cert_min)),
                            );
                            if let Some(dbg) = st.debug_sol.as_ref()
                                && st
                                    .inc
                                    .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
                            {
                                dbg.check_min_dual(
                                    env.orig_problem,
                                    cert_min,
                                    "separator_decomp_certified_dual",
                                );
                            }
                            return DualStepOutcome::CertifiedLowerBound;
                        }
                    }
                    None => {}
                }
            }
            KColorResult::Colorable(_) => total_visits += 1,
            KColorResult::BudgetExceeded => total_visits += cap,
        }
    }
    DualStepOutcome::NoProof
}

fn run_dual_coloring_loop(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    model: &ColoringModel,
    blocks: &[Block],
    sub_budget: Budget,
) -> bool {
    let (k_colors, fixed_feas) = (model.num_colors, model.color_cols.is_empty());
    let max_trial_k = if st.inc.has_verified_solution() {
        if fixed_feas {
            0
        } else {
            k_colors.saturating_sub(1)
        }
    } else {
        k_colors
    };
    let mut trial_k = if fixed_feas {
        k_colors
    } else {
        model
            .max_raw_clique
            .saturating_sub(1)
            .clamp(1, max_trial_k.max(1))
    };
    while max_trial_k > 0
        && trial_k <= max_trial_k
        && !st.is_certified_root_optimal()
        && !sub_budget.is_stopped()
    {
        match prove_blocks_non_k_colorable(env, st, model, blocks, trial_k, sub_budget) {
            DualStepOutcome::ProvenInfeasible => return true,
            DualStepOutcome::CertifiedLowerBound => trial_k += 1,
            DualStepOutcome::NoProof
                if !fixed_feas && trial_k > 1 && st.certified_root_min_dual.is_none() =>
            {
                trial_k = 1;
            }
            DualStepOutcome::NoProof => break,
        }
    }
    false
}

pub(super) fn run_pre_lp_separator_decomp(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lean_lp: &LpProblem,
) -> Option<Box<SearchOutput>> {
    if !env.config.toggles.is_enabled(Component::SeparatorDecomp)
        || !env.config.allows_submip()
        || env.budget.is_stopped()
    {
        return None;
    }
    let (work_before, t0) = (crate::work::current(), Timer::start());
    let sub_budget = env.budget.sub_budget_with_work(
        env.budget.remaining_secs().min(SEPARATOR_TIME_CAP_S),
        SEPARATOR_WORK_CAP,
    );
    if !passes_cheap_screen(&st.reduced, sub_budget) {
        return None;
    }
    let model = extract_coloring_model(&st.reduced, sub_budget)?;
    let blocks = biconnected_components(&model.adj);
    if blocks.is_empty() {
        return None;
    }

    let primal_before = st.inc.orig_obj();
    let improved =
        env.config.enable_heuristics && run_primal_coloring(env, st, &model, &blocks, sub_budget);
    let proven_infeas = run_dual_coloring_loop(env, st, &model, &blocks, sub_budget);

    let (dt, work_used) = (
        t0.elapsed_s(),
        crate::work::current().saturating_sub(work_before),
    );
    st.metrics.heuristics_s += dt;
    st.metrics.telemetry.record_heur_call(
        HeurCallRecord {
            termination: None,
            phase: HeurPhase::PreLp,
            component: Component::SeparatorDecomp.as_str().to_string(),
            work_before,
            work_used,
            lp_iters_used: 0,
            fixing_rate_pct: None,
            compact_vars: 0,
            compact_nnz: 0,
            outcome: if proven_infeas {
                HeurOutcome::Infeasible
            } else if improved {
                HeurOutcome::Improved
            } else {
                HeurOutcome::NoSolution
            },
            primal_before,
            primal_after: st.inc.orig_obj(),
            dual_bound: None,
            pruned_tree_weight: 0.0,
        },
        improved,
        dt,
    );
    if proven_infeas {
        return Some(finish_root_infeasible(st, 0));
    }
    if st.is_certified_root_optimal() {
        if let (Some(inc_min), Some(cert_dual)) =
            (st.inc.verified_min_obj(), st.certified_root_min_dual)
        {
            let dual_min = cert_dual.min(inc_min);
            let dual_orig = lean_lp.to_orig_obj(dual_min);
            st.metrics.telemetry.root_lp_bound = Some(dual_orig);
            st.metrics.telemetry.search.root_bound_before_cuts = Some(dual_orig);
            st.metrics.telemetry.search.root_bound_after_cuts = Some(dual_orig);
            st.trace.seed_dual_bound(dual_min);
            st.trace.push(TraceEvent::RootBound {
                dual_bound: dual_orig,
                elapsed_s: env.budget.elapsed_secs(),
                work_units: crate::work::current(),
            });
        }
        return Some(st.finish_root_bound_closed(lean_lp, env.budget, true));
    }
    None
}

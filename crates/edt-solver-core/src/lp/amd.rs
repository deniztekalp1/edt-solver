//! Amestoy-Davis-Duff Approximate Minimum Degree (AMD) ordering with
//! supervariable amalgamation, aggressive element absorption, and dense-row deferral.

use crate::lp::cholesky::CholeskyError;

const NONE: usize = usize::MAX;
const WORK_FLUSH_CHUNK: u64 = 4096;

#[inline]
const fn mix_hash(x: usize) -> u64 {
    let mut z = (x as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn bump_stamp(stamp: &mut u32, marks: &mut [u32]) -> u32 {
    *stamp = stamp.wrapping_add(1);
    if *stamp == 0 {
        marks.fill(0);
        *stamp = 1;
    }
    *stamp
}

/// Computes a deterministic fill-reducing AMD permutation for an undirected graph.
#[must_use]
pub fn order_amd(m: usize, adj: &[Vec<usize>]) -> Vec<usize> {
    order_amd_bounded(m, adj, u64::MAX).unwrap_or_else(|_| (0..m).collect())
}

/// Computes a deterministic AMD permutation bounded by `work_cap` work units.
///
/// # Errors
/// Returns [`CholeskyError::FactorTooLarge`] when ordering work exceeds `work_cap`
/// or the active work stop.
pub fn order_amd_bounded(
    m: usize,
    adj: &[Vec<usize>],
    work_cap: u64,
) -> Result<Vec<usize>, CholeskyError> {
    if m == 0 {
        return Ok(Vec::new());
    }
    let init_work = (m as u64).saturating_add(adj.iter().map(|v| v.len() as u64).sum::<u64>());
    let mut work = WorkBudget::new(work_cap);
    work.charge_and_flush(init_work, true)?;

    let (mut state, dense_nodes) = AmdState::init(m, adj, work);
    let mut perm = Vec::with_capacity(m);
    state.eliminate_all(&mut perm)?;
    perm.extend_from_slice(&dense_nodes);
    debug_assert_eq!(perm.len(), m);
    Ok(perm)
}

struct WorkBudget {
    used: u64,
    pending: u64,
    cap: u64,
}

impl WorkBudget {
    const fn new(cap: u64) -> Self {
        Self {
            used: 0,
            pending: 0,
            cap,
        }
    }

    #[inline]
    fn add(&mut self, units: u64) {
        self.pending = self.pending.saturating_add(units);
    }

    #[inline]
    fn flush(&mut self, force: bool) -> Result<(), CholeskyError> {
        if self.used.saturating_add(self.pending) > self.cap {
            crate::work::add(self.pending);
            self.used = self.used.saturating_add(self.pending);
            self.pending = 0;
            return Err(CholeskyError::FactorTooLarge);
        }
        if force || self.pending >= WORK_FLUSH_CHUNK {
            crate::work::add(self.pending);
            self.used = self.used.saturating_add(self.pending);
            self.pending = 0;
            if crate::work::stop_reached() {
                return Err(CholeskyError::FactorTooLarge);
            }
        }
        Ok(())
    }

    #[inline]
    fn charge_and_flush(&mut self, units: u64, force: bool) -> Result<(), CholeskyError> {
        self.add(units);
        self.flush(force)
    }
}

struct DegreeBuckets {
    head: Vec<usize>,
    next: Vec<usize>,
    prev: Vec<usize>,
    deg: Vec<usize>,
    min_deg: usize,
}

impl DegreeBuckets {
    fn new(m: usize) -> Self {
        Self {
            head: vec![NONE; m],
            next: vec![NONE; m],
            prev: vec![NONE; m],
            deg: vec![NONE; m],
            min_deg: m,
        }
    }

    #[inline]
    fn insert(&mut self, v: usize, d: usize) {
        let b = d.min(self.head.len() - 1);
        let old_head = self.head[b];
        self.prev[v] = NONE;
        self.next[v] = old_head;
        if old_head != NONE {
            self.prev[old_head] = v;
        }
        self.head[b] = v;
        self.deg[v] = b;
        if b < self.min_deg {
            self.min_deg = b;
        }
    }

    #[inline]
    fn remove(&mut self, v: usize) -> usize {
        let b = self.deg[v];
        if b == NONE {
            return 0;
        }
        let p = self.prev[v];
        let n = self.next[v];
        if p == NONE {
            self.head[b] = n;
        } else {
            self.next[p] = n;
        }
        if n != NONE {
            self.prev[n] = p;
        }
        self.prev[v] = NONE;
        self.next[v] = NONE;
        b
    }

    #[inline]
    fn pop_min(&mut self) -> Option<usize> {
        let m = self.head.len();
        while self.min_deg < m && self.head[self.min_deg] == NONE {
            self.min_deg += 1;
        }
        if self.min_deg >= m {
            return None;
        }
        let v = self.head[self.min_deg];
        self.remove(v);
        self.deg[v] = NONE;
        Some(v)
    }
}

struct SuperVars {
    nv: Vec<usize>,
    mem_head: Vec<usize>,
    mem_tail: Vec<usize>,
    mem_next: Vec<usize>,
    n_elim: usize,
}

impl SuperVars {
    fn new(m: usize) -> Self {
        Self {
            nv: vec![1; m],
            mem_head: (0..m).collect(),
            mem_tail: (0..m).collect(),
            mem_next: vec![NONE; m],
            n_elim: 0,
        }
    }

    #[inline]
    fn merge(&mut self, principal: usize, child: usize) -> usize {
        let child_nv = self.nv[child];
        self.nv[principal] += child_nv;
        self.nv[child] = 0;
        self.mem_next[self.mem_tail[principal]] = self.mem_head[child];
        self.mem_tail[principal] = self.mem_tail[child];
        child_nv
    }

    fn emit(&mut self, principal: usize, perm: &mut Vec<usize>) {
        let count = self.nv[principal];
        self.nv[principal] = 0;
        self.n_elim += count;
        let mut cur = self.mem_head[principal];
        while cur != NONE {
            perm.push(cur);
            cur = self.mem_next[cur];
        }
    }
}

struct ElementStore {
    vars: Vec<Vec<usize>>,
    size: Vec<usize>,
    absorbed: Vec<bool>,
    w_stamp: Vec<u32>,
    w_rem: Vec<usize>,
}

impl ElementStore {
    fn new() -> Self {
        Self {
            vars: Vec::new(),
            size: Vec::new(),
            absorbed: Vec::new(),
            w_stamp: Vec::new(),
            w_rem: Vec::new(),
        }
    }

    fn push(&mut self, vars: Vec<usize>, size: usize) -> usize {
        let id = self.vars.len();
        self.vars.push(vars);
        self.size.push(size);
        self.absorbed.push(false);
        self.w_stamp.push(0);
        self.w_rem.push(0);
        id
    }

    #[inline]
    fn absorb(&mut self, e: usize) {
        self.absorbed[e] = true;
        self.vars[e].clear();
        self.vars[e].shrink_to_fit();
    }
}

struct HashMatcher {
    head: Vec<usize>,
    next: Vec<usize>,
    touched: Vec<usize>,
    var_mark: Vec<u32>,
    elem_mark: Vec<u32>,
    eq_stamp: u32,
}

impl HashMatcher {
    fn new(m: usize) -> Self {
        Self {
            head: vec![NONE; m],
            next: vec![NONE; m],
            touched: Vec::new(),
            var_mark: vec![0; m],
            elem_mark: Vec::new(),
            eq_stamp: 0,
        }
    }

    #[inline]
    fn push(&mut self, bucket: usize, v: usize) {
        if self.head[bucket] == NONE {
            self.touched.push(bucket);
        }
        self.next[v] = self.head[bucket];
        self.head[bucket] = v;
    }

    fn next_eq_stamp(&mut self, num_elems: usize) -> u32 {
        if self.elem_mark.len() < num_elems {
            self.elem_mark.resize(num_elems, 0);
        }
        self.eq_stamp = self.eq_stamp.wrapping_add(1);
        if self.eq_stamp == 0 {
            self.var_mark.fill(0);
            self.elem_mark.fill(0);
            self.eq_stamp = 1;
        }
        self.eq_stamp
    }
}

struct AmdState {
    m: usize,
    n_active_total: usize,
    var_adj: Vec<Vec<usize>>,
    var_elems: Vec<Vec<usize>>,
    buckets: DegreeBuckets,
    sv: SuperVars,
    elems: ElementStore,
    matcher: HashMatcher,
    lp_mark: Vec<u32>,
    lp_stamp: u32,
    work: WorkBudget,
}

impl AmdState {
    fn init(m: usize, adj: &[Vec<usize>], work: WorkBudget) -> (Self, Vec<usize>) {
        let dense_thresh = if m > 100 {
            ((10.0 * (m as f64).sqrt()) as usize).clamp(16, m.saturating_sub(2))
        } else {
            m
        };

        let mut mark = vec![0u32; m];
        let mut stamp = 0u32;
        let mut is_dense = vec![false; m];
        let mut dense_nodes = Vec::new();
        for (i, nbs) in adj.iter().enumerate().take(m) {
            let s = bump_stamp(&mut stamp, &mut mark);
            mark[i] = s;
            let mut deg = 0usize;
            for &nb in nbs {
                if nb < m && mark[nb] != s {
                    mark[nb] = s;
                    deg += 1;
                }
            }
            if deg >= dense_thresh {
                is_dense[i] = true;
                dense_nodes.push(i);
            }
        }

        let mut var_adj = vec![Vec::new(); m];
        let mut buckets = DegreeBuckets::new(m);
        let mut sv = SuperVars::new(m);
        for i in (0..m).rev() {
            if is_dense[i] {
                sv.nv[i] = 0;
                continue;
            }
            let s = bump_stamp(&mut stamp, &mut mark);
            mark[i] = s;
            let nbs = &adj[i];
            let mut clean = Vec::with_capacity(nbs.len());
            for &nb in nbs {
                if nb < m && !is_dense[nb] && mark[nb] != s {
                    mark[nb] = s;
                    clean.push(nb);
                }
            }
            let deg = clean.len();
            var_adj[i] = clean;
            buckets.insert(i, deg);
        }

        let n_active_total = m - dense_nodes.len();
        let state = Self {
            m,
            n_active_total,
            var_adj,
            var_elems: vec![Vec::new(); m],
            buckets,
            sv,
            elems: ElementStore::new(),
            matcher: HashMatcher::new(m),
            lp_mark: mark,
            lp_stamp: stamp,
            work,
        };
        (state, dense_nodes)
    }

    fn eliminate_all(&mut self, perm: &mut Vec<usize>) -> Result<(), CholeskyError> {
        while self.sv.n_elim < self.n_active_total {
            let Some(p) = self.buckets.pop_min() else {
                break;
            };
            if self.sv.nv[p] == 0 {
                continue;
            }
            self.eliminate_pivot(p, perm)?;
        }
        self.work.flush(true)
    }

    fn eliminate_pivot(&mut self, p: usize, perm: &mut Vec<usize>) -> Result<(), CholeskyError> {
        let stamp = bump_stamp(&mut self.lp_stamp, &mut self.lp_mark);
        self.lp_mark[p] = stamp;

        let reach = self.collect_pivot_reach(p, stamp);
        self.sv.emit(p, perm);
        self.work.flush(false)?;
        if reach.is_empty() {
            return Ok(());
        }

        let le_p: usize = reach.iter().map(|&w| self.sv.nv[w]).sum();
        let e_new = self.elems.push(reach, le_p);
        self.compute_element_external_sizes(e_new, stamp)?;
        self.update_degrees_and_hash(e_new, le_p, stamp)?;
        self.merge_indistinguishable(e_new)?;
        self.reinsert_reach_principals(e_new);
        Ok(())
    }

    fn collect_pivot_reach(&mut self, p: usize, stamp: u32) -> Vec<usize> {
        let mut reach = Vec::new();
        let adj_p = std::mem::take(&mut self.var_adj[p]);
        self.work.add(adj_p.len() as u64 + 1);
        for w in adj_p {
            if self.sv.nv[w] > 0 && self.lp_mark[w] != stamp {
                self.lp_mark[w] = stamp;
                reach.push(w);
            }
        }
        let elems_p = std::mem::take(&mut self.var_elems[p]);
        for e in elems_p {
            if self.elems.absorbed[e] {
                continue;
            }
            self.elems.absorbed[e] = true;
            let evars = std::mem::take(&mut self.elems.vars[e]);
            self.work.add(evars.len() as u64 + 1);
            for w in evars {
                if self.sv.nv[w] > 0 && self.lp_mark[w] != stamp {
                    self.lp_mark[w] = stamp;
                    reach.push(w);
                }
            }
        }
        reach
    }

    fn compute_element_external_sizes(
        &mut self,
        e_new: usize,
        stamp: u32,
    ) -> Result<(), CholeskyError> {
        let r_len = self.elems.vars[e_new].len();
        for idx in 0..r_len {
            let i = self.elems.vars[e_new][idx];
            let nv_i = self.sv.nv[i];
            let old_deg = self.buckets.remove(i);
            self.buckets.deg[i] = old_deg;
            self.work.add(self.var_elems[i].len() as u64 + 1);
            for &e in &self.var_elems[i] {
                if self.elems.absorbed[e] {
                    continue;
                }
                if self.elems.w_stamp[e] != stamp {
                    self.elems.w_stamp[e] = stamp;
                    self.elems.w_rem[e] = self.elems.size[e];
                }
                self.elems.w_rem[e] = self.elems.w_rem[e].saturating_sub(nv_i);
            }
        }
        for idx in 0..r_len {
            let i = self.elems.vars[e_new][idx];
            for &e in &self.var_elems[i] {
                if !self.elems.absorbed[e]
                    && self.elems.w_stamp[e] == stamp
                    && self.elems.w_rem[e] == 0
                {
                    self.elems.absorb(e);
                }
            }
        }
        self.work.flush(false)
    }

    fn update_degrees_and_hash(
        &mut self,
        e_new: usize,
        le_p: usize,
        stamp: u32,
    ) -> Result<(), CholeskyError> {
        let rem_active = self.n_active_total.saturating_sub(self.sv.n_elim);
        let r_len = self.elems.vars[e_new].len();
        for idx in 0..r_len {
            let i = self.elems.vars[e_new][idx];
            let nv_i = self.sv.nv[i];
            let old_deg = self.buckets.deg[i];

            self.work
                .add((self.var_adj[i].len() + self.var_elems[i].len() + 2) as u64);

            let mut d_elem = 0usize;
            let mut h = mix_hash(e_new);
            let absorbed = &self.elems.absorbed;
            let w_rem = &self.elems.w_rem;
            self.var_elems[i].retain(|&e| {
                if absorbed[e] {
                    return false;
                }
                d_elem = d_elem.saturating_add(w_rem[e]);
                h = h.wrapping_add(mix_hash(e));
                true
            });
            self.var_elems[i].push(e_new);

            let mut d_adj = 0usize;
            let nv = &self.sv.nv;
            let lp_mark = &self.lp_mark;
            self.var_adj[i].retain(|&w| {
                if nv[w] == 0 || lp_mark[w] == stamp {
                    return false;
                }
                d_adj = d_adj.saturating_add(nv[w]);
                h = h.wrapping_add(mix_hash(w.wrapping_add(self.m)));
                true
            });

            let ext_p = le_p.saturating_sub(nv_i);
            let d_new = d_adj.saturating_add(ext_p).saturating_add(d_elem);
            let d_prev = old_deg.saturating_add(ext_p);
            let d_cap = rem_active.saturating_sub(nv_i);
            self.buckets.deg[i] = d_new.min(d_prev).min(d_cap);

            let bucket = (h as usize) % self.m;
            self.matcher.push(bucket, i);
            self.work.flush(false)?;
        }
        Ok(())
    }

    fn merge_indistinguishable(&mut self, e_new: usize) -> Result<(), CholeskyError> {
        let num_elems = self.elems.vars.len();
        let mut touched = std::mem::take(&mut self.matcher.touched);
        for &bucket in &touched {
            let mut i = self.matcher.head[bucket];
            self.matcher.head[bucket] = NONE;
            while i != NONE {
                let next_i = self.matcher.next[i];
                if self.sv.nv[i] == 0 || next_i == NONE {
                    i = next_i;
                    continue;
                }
                self.merge_bucket_matches(i, num_elems)?;
                i = self.matcher.next[i];
            }
        }
        touched.clear();
        self.matcher.touched = touched;
        let nv = &self.sv.nv;
        self.elems.vars[e_new].retain(|&v| nv[v] > 0);
        Ok(())
    }

    fn merge_bucket_matches(&mut self, i: usize, num_elems: usize) -> Result<(), CholeskyError> {
        let adj_len = self.var_adj[i].len();
        let elem_len = self.var_elems[i].len();
        let mut marked = false;
        let mut eq_stamp = 0u32;
        let mut prev_j = i;
        let mut j = self.matcher.next[i];

        while j != NONE {
            let next_j = self.matcher.next[j];
            if self.sv.nv[j] == 0
                || self.var_adj[j].len() != adj_len
                || self.var_elems[j].len() != elem_len
            {
                prev_j = j;
                j = next_j;
                continue;
            }
            if !marked {
                eq_stamp = self.matcher.next_eq_stamp(num_elems);
                for &w in &self.var_adj[i] {
                    self.matcher.var_mark[w] = eq_stamp;
                }
                for &e in &self.var_elems[i] {
                    self.matcher.elem_mark[e] = eq_stamp;
                }
                self.work.add((adj_len + elem_len + 1) as u64);
                marked = true;
            }
            self.work.add((adj_len + elem_len + 1) as u64);
            let same = self.var_adj[j]
                .iter()
                .all(|&w| self.matcher.var_mark[w] == eq_stamp)
                && self.var_elems[j]
                    .iter()
                    .all(|&e| self.matcher.elem_mark[e] == eq_stamp);
            if same {
                let merged_nv = self.sv.merge(i, j);
                self.buckets.deg[i] = self.buckets.deg[i].saturating_sub(merged_nv);
                self.buckets.deg[j] = NONE;
                self.var_adj[j].clear();
                self.var_elems[j].clear();
                self.matcher.next[prev_j] = next_j;
            } else {
                prev_j = j;
            }
            j = next_j;
        }
        self.work.flush(false)
    }

    fn reinsert_reach_principals(&mut self, e_new: usize) {
        let rem_active = self.n_active_total.saturating_sub(self.sv.n_elim);
        for idx in 0..self.elems.vars[e_new].len() {
            let i = self.elems.vars[e_new][idx];
            let d = self.buckets.deg[i].min(rem_active.saturating_sub(self.sv.nv[i]));
            self.buckets.insert(i, d);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid_perm(m: usize, perm: &[usize]) {
        assert_eq!(perm.len(), m);
        let mut seen = vec![false; m];
        for &v in perm {
            assert!(v < m, "out-of-range node {v} >= {m}");
            assert!(!seen[v], "duplicate node {v}");
            seen[v] = true;
        }
    }

    #[test]
    fn amd_produces_valid_deterministic_perm_on_grid_and_cliques() {
        let side = 16usize;
        let m = side * side;
        let mut adj = vec![Vec::new(); m];
        for r in 0..side {
            for c in 0..side {
                let u = r * side + c;
                if r + 1 < side {
                    let v = (r + 1) * side + c;
                    adj[u].push(v);
                    adj[v].push(u);
                }
                if c + 1 < side {
                    let v = r * side + (c + 1);
                    adj[u].push(v);
                    adj[v].push(u);
                }
            }
        }
        let p1 = order_amd(m, &adj);
        let p2 = order_amd(m, &adj);
        assert_valid_perm(m, &p1);
        assert_eq!(p1, p2);
    }

    #[test]
    fn amd_amalgamates_indistinguishable_cliques_with_low_work() {
        // 4 blocks of 30 fully-connected indistinguishable nodes joined in a chain
        let block = 30usize;
        let blocks = 4usize;
        let m = block * blocks;
        let mut adj = vec![Vec::new(); m];
        for b in 0..blocks {
            let start = b * block;
            for i in start..start + block {
                for j in start..start + block {
                    if i != j {
                        adj[i].push(j);
                    }
                }
                if b + 1 < blocks {
                    let next_start = (b + 1) * block;
                    adj[i].push(next_start);
                    adj[next_start].push(i);
                }
            }
        }
        let session = crate::work::WorkSession::new(None);
        let res = order_amd_bounded(m, &adj, 200_000);
        let work = session.elapsed();
        drop(session);
        assert!(
            res.is_ok(),
            "AMD should amalgamate cliques cheaply, work={work}"
        );
        if let Ok(perm) = res {
            assert_valid_perm(m, &perm);
        }
        assert!(
            work < 50_000,
            "expected supervariable mass elimination, got work={work}"
        );
    }

    #[test]
    fn amd_defers_dense_rows_to_end() {
        let m = 200usize;
        let mut adj = vec![Vec::new(); m];
        for i in 0..m - 1 {
            adj[i].push(i + 1);
            adj[i + 1].push(i);
        }
        // Node 0 is connected to every node (dense row)
        for j in 1..m {
            adj[0].push(j);
            adj[j].push(0);
        }
        let perm = order_amd(m, &adj);
        assert_valid_perm(m, &perm);
        assert_eq!(perm[m - 1], 0, "dense hub node should be ordered last");
    }
}

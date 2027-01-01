//! Presolve round state, deferred `active_nnz` tracking, and lossless cooldown gates.

use crate::budget::{Budget, Timer};
use crate::presolve::clique_strengthen::run_clique_strengthen_presolve;
use crate::presolve::cliques::run_clique_presolve;
use crate::presolve::disj_simplify::run_disj_simplify_presolve;
use crate::presolve::implications::run_implication_presolve;
use crate::presolve::integer_div::run_integer_div_presolve;
use crate::presolve::probing::run_binary_probing;
use crate::presolve::probing_sp::run_set_partitioning_probing;
use crate::presolve::state::{PassResult, PresolveState};
use crate::toggles::{Component, SolverToggles};

pub(super) type StateSig = (usize, usize, usize, usize);

/// Tracks active nonzeros and fixed-variable counts to avoid redundant full-matrix scans.
pub(super) struct NnzTrack {
    pub(super) cur_nnz: usize,
    pub(super) fixed_cnt: usize,
    pub(super) dirty: bool,
}

impl NnzTrack {
    pub(super) fn new(st: &PresolveState<'_>) -> Self {
        Self {
            cur_nnz: st.active_nnz(),
            fixed_cnt: count_fixed_unsub(st),
            dirty: false,
        }
    }

    pub(super) fn flush_if_dirty(&mut self, st: &mut PresolveState<'_>, attr_pass: &str) {
        if !self.dirty {
            return;
        }
        let nnz0 = self.cur_nnz;
        let nnz1 = st.active_nnz();
        self.cur_nnz = nnz1;
        self.fixed_cnt = count_fixed_unsub(st);
        self.dirty = false;
        let nnz0_i = i64::try_from(nnz0).unwrap_or(i64::MAX);
        let nnz1_i = i64::try_from(nnz1).unwrap_or(i64::MAX);
        let delta = nnz1_i.saturating_sub(nnz0_i);
        if delta != 0 {
            let entry = st.stats.passes.entry(attr_pass.to_string()).or_default();
            entry.nnz_delta += delta;
        }
    }
}

pub(super) fn count_fixed_unsub(st: &PresolveState<'_>) -> usize {
    let mut cnt = 0usize;
    for j in 0..st.num_vars() {
        if !st.substituted[j] && st.is_fixed(j) {
            cnt += 1;
        }
    }
    cnt
}

/// Lossless backoff gate for large matrices: after an empty (`Unchanged`) run on a large
/// instance, defers re-running until meaningful changes accumulate or a convergence flush runs.
#[derive(Default)]
pub(super) struct PassGate {
    last_sig: Option<usize>,
    empty_streak: u16,
}

impl PassGate {
    pub(super) fn should_run(
        &self,
        cur_prog: usize,
        cur_nnz: usize,
        scale: usize,
        force_flush: bool,
    ) -> bool {
        let Some(prev) = self.last_sig else {
            return true;
        };
        if cur_prog == prev {
            return false;
        }
        if force_flush || cur_nnz <= 50_000 || self.empty_streak == 0 {
            return true;
        }
        let base = (scale / 250).clamp(16, 256);
        let min_delta = base.saturating_mul(usize::from(self.empty_streak.min(4)));
        cur_prog.saturating_sub(prev) >= min_delta
    }

    pub(super) fn record(&mut self, new_prog: usize, changed: bool) {
        self.last_sig = Some(new_prog);
        if changed {
            self.empty_streak = 0;
        } else {
            self.empty_streak = self.empty_streak.saturating_add(1);
        }
    }

    pub(super) fn is_pending(&self, cur_prog: usize) -> bool {
        self.last_sig.is_some_and(|prev| prev != cur_prog)
    }
}

pub(super) struct RoundTrack {
    pub(super) nnz: NnzTrack,
    pub(super) scale: usize,
    pub(super) gf2_done: bool,
    pub(super) disj_simplify_runs: u8,
    pub(super) last_disj_sig: Option<StateSig>,
    pub(super) paired_probe_runs: u8,
    pub(super) last_paired_probe_sig: Option<StateSig>,
    pub(super) int_div_subsys_runs: u8,
    pub(super) last_int_div_subsys_sig: Option<(usize, usize, usize)>,
    pub(super) sparsify_runs: u8,
    pub(super) last_sparsify_sig: Option<(usize, usize)>,
    pub(super) probing_rounds: u8,
    pub(super) probing_empty_rounds: u8,
    pub(super) probe_cursor: usize,
    pub(super) probing_exhausted: bool,
    pub(super) sp_probe_empty_rounds: u8,
    pub(super) last_sp_probe_sig: Option<(usize, usize, usize, usize)>,
    pub(super) last_slow_sig: Option<StateSig>,
    pub(super) last_pcols_sig: Option<(usize, usize, usize)>,
    pub(super) last_dom_sig: Option<(usize, usize, usize)>,
    pub(super) last_impl_sig: Option<(usize, usize, usize, usize)>,
    pub(super) last_clique_sig: Option<(usize, usize, usize, usize)>,
    pub(super) clique_strengthen_runs: u8,
    pub(super) last_clique_strengthen_sig: Option<(usize, usize, usize, usize)>,
    pub(super) gate_fbbt: PassGate,
    pub(super) gate_dual_lock: PassGate,
    pub(super) gate_par_rows: PassGate,
    pub(super) gate_bin_force: PassGate,
    pub(super) gate_two_var: PassGate,
    pub(super) gate_sing_col: PassGate,
    pub(super) gate_sing_ineq: PassGate,
    pub(super) gate_dbl_ineq: PassGate,
    pub(super) gate_imp_free: PassGate,
    pub(super) gate_impl_gcd: PassGate,
    pub(super) gate_int_div: PassGate,
    pub(super) gate_dual_agg: PassGate,
    pub(super) gate_single_lock: PassGate,
    pub(super) gate_row_enum: PassGate,
}

impl RoundTrack {
    pub(super) fn new(st: &PresolveState<'_>, scale: usize) -> Self {
        Self {
            nnz: NnzTrack::new(st),
            scale,
            gf2_done: false,
            disj_simplify_runs: 0,
            last_disj_sig: None,
            paired_probe_runs: 0,
            last_paired_probe_sig: None,
            int_div_subsys_runs: 0,
            last_int_div_subsys_sig: None,
            sparsify_runs: 0,
            last_sparsify_sig: None,
            probing_rounds: 0,
            probing_empty_rounds: 0,
            probe_cursor: 0,
            probing_exhausted: false,
            sp_probe_empty_rounds: 0,
            last_sp_probe_sig: None,
            last_slow_sig: None,
            last_pcols_sig: None,
            last_dom_sig: None,
            last_impl_sig: None,
            last_clique_sig: None,
            clique_strengthen_runs: 0,
            last_clique_strengthen_sig: None,
            gate_fbbt: PassGate::default(),
            gate_dual_lock: PassGate::default(),
            gate_par_rows: PassGate::default(),
            gate_bin_force: PassGate::default(),
            gate_two_var: PassGate::default(),
            gate_sing_col: PassGate::default(),
            gate_sing_ineq: PassGate::default(),
            gate_dbl_ineq: PassGate::default(),
            gate_imp_free: PassGate::default(),
            gate_impl_gcd: PassGate::default(),
            gate_int_div: PassGate::default(),
            gate_dual_agg: PassGate::default(),
            gate_single_lock: PassGate::default(),
            gate_row_enum: PassGate::default(),
        }
    }

    pub(super) fn has_pending_gated(&self, st: &PresolveState<'_>) -> bool {
        let p = progress_sig(st);
        self.gate_fbbt.is_pending(p)
            || self.gate_dual_lock.is_pending(p)
            || self.gate_par_rows.is_pending(p)
            || self.gate_bin_force.is_pending(p)
            || self.gate_two_var.is_pending(p)
            || self.gate_sing_col.is_pending(p)
            || self.gate_sing_ineq.is_pending(p)
            || self.gate_dbl_ineq.is_pending(p)
            || self.gate_imp_free.is_pending(p)
            || self.gate_impl_gcd.is_pending(p)
            || self.gate_int_div.is_pending(p)
            || self.gate_dual_agg.is_pending(p)
            || self.gate_single_lock.is_pending(p)
            || self.gate_row_enum.is_pending(p)
            || self.last_pcols_sig.is_some_and(|s| s != col_struct_sig(st))
            || self.last_dom_sig.is_some_and(|s| s != dom_sig(st))
            || self.last_impl_sig.is_some_and(|s| s != clique_sig(st))
            || self.last_clique_sig.is_some_and(|s| s != clique_sig(st))
            || (self.clique_strengthen_runs < 3
                && self
                    .last_clique_strengthen_sig
                    .is_some_and(|s| s != clique_sig(st)))
    }

    pub(super) fn should_rerun_clique_sig(
        &self,
        last: Option<(usize, usize, usize, usize)>,
        st: &PresolveState<'_>,
        force_flush: bool,
    ) -> bool {
        should_rerun_heavy4(
            last,
            clique_sig(st),
            self.nnz.cur_nnz,
            self.scale,
            force_flush,
        )
    }
}

#[inline]
pub(super) fn progress_sig(st: &PresolveState<'_>) -> usize {
    st.stats.bounds_tightened
        + st.stats.coeffs_tightened
        + st.stats.vars_substituted
        + st.stats.rows_removed
        + st.orig_conflicts.len()
}

pub(super) fn state_sig(st: &PresolveState<'_>) -> StateSig {
    (
        st.stats.bounds_tightened,
        st.stats.vars_substituted,
        st.stats.rows_removed,
        st.row_cols.len(),
    )
}

pub(super) fn col_struct_sig(st: &PresolveState<'_>) -> (usize, usize, usize) {
    (
        st.stats.rows_removed,
        st.stats.vars_substituted,
        st.stats.coeffs_tightened,
    )
}

pub(super) fn dom_sig(st: &PresolveState<'_>) -> (usize, usize, usize) {
    (
        st.stats.bounds_tightened,
        st.stats.rows_removed,
        st.stats.vars_substituted,
    )
}

pub(super) fn clique_sig(st: &PresolveState<'_>) -> (usize, usize, usize, usize) {
    (
        st.stats.bounds_tightened,
        st.stats.vars_substituted,
        st.stats.rows_removed,
        st.orig_conflicts.len(),
    )
}

pub(super) fn should_rerun_heavy3(
    last: Option<(usize, usize, usize)>,
    cur: (usize, usize, usize),
    cur_nnz: usize,
    scale: usize,
    force_flush: bool,
) -> bool {
    let Some(prev) = last else {
        return true;
    };
    if cur == prev {
        return false;
    }
    if force_flush || cur_nnz <= 80_000 {
        return true;
    }
    let delta =
        cur.0.saturating_sub(prev.0) + cur.1.saturating_sub(prev.1) + cur.2.saturating_sub(prev.2);
    delta >= (scale / 100).max(64)
}

pub(super) fn should_rerun_heavy4(
    last: Option<(usize, usize, usize, usize)>,
    cur: (usize, usize, usize, usize),
    cur_nnz: usize,
    scale: usize,
    force_flush: bool,
) -> bool {
    let Some(prev) = last else {
        return true;
    };
    if cur == prev {
        return false;
    }
    if force_flush || cur_nnz <= 80_000 {
        return true;
    }
    let delta = cur.0.saturating_sub(prev.0)
        + cur.1.saturating_sub(prev.1)
        + cur.2.saturating_sub(prev.2)
        + cur.3.saturating_sub(prev.3);
    delta >= (scale / 100).max(64)
}

pub(super) fn run_timed_pass<T, F>(
    st: &mut PresolveState<'_>,
    name: &str,
    nnz: &mut NnzTrack,
    did_change: impl Fn(&T) -> bool,
    f: F,
) -> T
where
    F: FnOnce(&mut PresolveState<'_>) -> T,
{
    let b0 = st.stats.bounds_tightened;
    let c0 = st.stats.coeffs_tightened;
    let s0 = st.stats.vars_substituted;
    let r0 = st.stats.rows_removed;
    let nnz0 = nnz.cur_nnz;
    crate::work::add((nnz0 + st.active_rows.len() + st.num_vars()).max(1) as u64);
    let t0 = Timer::start();
    let res = f(st);
    let dt = t0.elapsed_s();
    let nnz1 = if did_change(&res) {
        let defer = nnz.cur_nnz > 50_000 && matches!(name, "fbbt_coeff" | "dual_locking");
        let struct_changed = st.stats.rows_removed != r0 || st.stats.vars_substituted != s0;
        let bounds_changed = st.stats.bounds_tightened != b0;
        let row_edit = matches!(
            name,
            "sparsify"
                | "gf2"
                | "integer_div"
                | "implications"
                | "disj_simplify"
                | "row_enum"
                | "cliques"
                | "clique_strengthen"
                | "probing"
                | "paired_probe"
        );
        if defer {
            if struct_changed || bounds_changed {
                nnz.dirty = true;
            }
            nnz0
        } else {
            let need_scan = if struct_changed || row_edit {
                if bounds_changed || struct_changed {
                    nnz.fixed_cnt = count_fixed_unsub(st);
                }
                true
            } else if bounds_changed {
                let new_fixed = count_fixed_unsub(st);
                let fixed_changed = new_fixed != nnz.fixed_cnt;
                nnz.fixed_cnt = new_fixed;
                fixed_changed
            } else {
                false
            };
            if need_scan {
                let n = st.active_nnz();
                nnz.cur_nnz = n;
                nnz.dirty = false;
                n
            } else {
                nnz0
            }
        }
    } else {
        nnz0
    };
    let entry = st.stats.passes.entry(name.to_string()).or_default();
    entry.calls += 1;
    entry.bounds_tightened += st.stats.bounds_tightened.saturating_sub(b0) as u64;
    entry.coeffs_tightened += st.stats.coeffs_tightened.saturating_sub(c0) as u64;
    entry.vars_substituted += st.stats.vars_substituted.saturating_sub(s0) as u64;
    entry.rows_removed += st.stats.rows_removed.saturating_sub(r0) as u64;
    let nnz0_i = i64::try_from(nnz0).unwrap_or(i64::MAX);
    let nnz1_i = i64::try_from(nnz1).unwrap_or(i64::MAX);
    entry.nnz_delta += nnz1_i.saturating_sub(nnz0_i);
    entry.time_s += dt;
    res
}

pub(super) fn timed_pass(
    st: &mut PresolveState<'_>,
    name: &str,
    nnz: &mut NnzTrack,
    f: impl FnOnce(&mut PresolveState<'_>) -> PassResult,
) -> PassResult {
    run_timed_pass(st, name, nnz, |r| *r == PassResult::Changed, f)
}

pub(super) fn timed_bool(
    st: &mut PresolveState<'_>,
    name: &str,
    nnz: &mut NnzTrack,
    f: impl FnOnce(&mut PresolveState<'_>) -> bool,
) -> bool {
    run_timed_pass(st, name, nnz, |b| *b, f)
}

pub(super) fn gated_pass(
    st: &mut PresolveState<'_>,
    name: &str,
    gate: &mut PassGate,
    nnz: &mut NnzTrack,
    scale_flush: (usize, bool),
    f: impl FnOnce(&mut PresolveState<'_>) -> PassResult,
) -> PassResult {
    let (scale, force_flush) = scale_flush;
    if !gate.should_run(progress_sig(st), nnz.cur_nnz, scale, force_flush) {
        return PassResult::Unchanged;
    }
    let r = timed_pass(st, name, nnz, f);
    gate.record(progress_sig(st), r == PassResult::Changed);
    r
}

pub(super) fn gated_bool(
    st: &mut PresolveState<'_>,
    name: &str,
    gate: &mut PassGate,
    nnz: &mut NnzTrack,
    scale_flush: (usize, bool),
    f: impl FnOnce(&mut PresolveState<'_>) -> bool,
) -> bool {
    let (scale, force_flush) = scale_flush;
    if !gate.should_run(progress_sig(st), nnz.cur_nnz, scale, force_flush) {
        return false;
    }
    let c = timed_bool(st, name, nnz, f);
    gate.record(progress_sig(st), c);
    c
}

pub(super) fn run_integer_div_deep_pass(
    st: &mut PresolveState<'_>,
    budget: Budget,
    track: &mut RoundTrack,
    sf: (usize, bool),
) -> PassResult {
    let cur_sub_sig = dom_sig(st);
    let run_subsys =
        track.int_div_subsys_runs < 6 && track.last_int_div_subsys_sig != Some(cur_sub_sig);
    let mut did_run_subsys = false;
    let r = gated_pass(
        st,
        "integer_div",
        &mut track.gate_int_div,
        &mut track.nnz,
        sf,
        |s| {
            did_run_subsys = run_subsys;
            run_integer_div_presolve(s, budget, run_subsys)
        },
    );
    if did_run_subsys {
        track.int_div_subsys_runs += 1;
        track.last_int_div_subsys_sig = Some(dom_sig(st));
    }
    r
}

pub(super) fn run_disj_simplify_deep_pass(
    st: &mut PresolveState<'_>,
    budget: Budget,
    track: &mut RoundTrack,
) -> PassResult {
    if track.disj_simplify_runs >= 2 || track.last_disj_sig == Some(state_sig(st)) {
        return PassResult::Unchanged;
    }
    track.disj_simplify_runs += 1;
    let r = timed_pass(st, "disj_simplify", &mut track.nnz, |s| {
        run_disj_simplify_presolve(s, budget)
    });
    track.last_disj_sig = Some(state_sig(st));
    r
}

pub(super) fn run_probing_deep_pass(
    st: &mut PresolveState<'_>,
    budget: Budget,
    track: &mut RoundTrack,
) -> PassResult {
    track.probing_rounds += 1;
    let b0 = st.stats.bounds_tightened;
    let s0 = st.stats.vars_substituted;
    let run_sp = (track.sp_probe_empty_rounds == 0
        && track.last_sp_probe_sig != Some(clique_sig(st)))
        || (track.sp_probe_empty_rounds == 1
            && track.should_rerun_clique_sig(track.last_sp_probe_sig, st, false));
    if run_sp {
        let sp_res = timed_pass(st, "sp_probing", &mut track.nnz, |s| {
            run_set_partitioning_probing(s, budget)
        });
        track.last_sp_probe_sig = Some(clique_sig(st));
        if sp_res != PassResult::Unchanged {
            track.sp_probe_empty_rounds = 0;
            track.probing_empty_rounds = 0;
            return sp_res;
        }
        track.sp_probe_empty_rounds = track.sp_probe_empty_rounds.saturating_add(1);
    }
    let r = timed_pass(st, "probing", &mut track.nnz, |s| {
        run_binary_probing(s, budget, &mut track.probe_cursor)
    });
    let made_domain_progress = st.stats.bounds_tightened > b0 || st.stats.vars_substituted > s0;
    if r == PassResult::Unchanged || !made_domain_progress {
        track.probing_empty_rounds += 1;
        if track.probing_empty_rounds >= 3 {
            track.probing_exhausted = true;
        }
    } else {
        track.probing_empty_rounds = 0;
    }
    r
}

pub(super) fn run_impl_and_clique_passes(
    st: &mut PresolveState<'_>,
    budget: Budget,
    toggles: &SolverToggles,
    track: &mut RoundTrack,
    force_flush: bool,
) -> PassResult {
    if toggles.is_enabled(Component::Implications)
        && track.should_rerun_clique_sig(track.last_impl_sig, st, force_flush)
        && !budget.is_time_exceeded()
    {
        let r = timed_pass(st, "implications", &mut track.nnz, |s| {
            run_implication_presolve(s, budget)
        });
        track.last_impl_sig = Some(clique_sig(st));
        if r != PassResult::Unchanged {
            return r;
        }
    }
    if toggles.is_enabled(Component::Cliques)
        && track.should_rerun_clique_sig(track.last_clique_sig, st, force_flush)
        && !budget.is_time_exceeded()
    {
        let r = timed_pass(st, "cliques", &mut track.nnz, |s| {
            run_clique_presolve(s, budget)
        });
        track.last_clique_sig = Some(clique_sig(st));
        if r != PassResult::Unchanged {
            return r;
        }
    }
    if toggles.is_enabled(Component::CliqueStrengthen)
        && track.clique_strengthen_runs < 3
        && track.should_rerun_clique_sig(track.last_clique_strengthen_sig, st, force_flush)
        && !budget.is_time_exceeded()
    {
        track.clique_strengthen_runs += 1;
        let r = timed_pass(st, "clique_strengthen", &mut track.nnz, |s| {
            run_clique_strengthen_presolve(s, budget)
        });
        track.last_clique_strengthen_sig = Some(clique_sig(st));
        if r != PassResult::Unchanged {
            return r;
        }
    }
    PassResult::Unchanged
}

//! Incremental plunge propagation cache for serial B&B plunging.
//!
//! When a serial B&B step moves directly from an already-propagated parent node `p`
//! to an immediate child `c` (`c.parent_id == Some(p.id)`), reuses `(node_lb, node_ub)`,
//! `fbbt.trail`, and `fbbt.touched_obj_terms` in place and propagates only the child's
//! suffix `BoundChange`s instead of re-copying root bounds and re-propagating depths `0..d-1`.

use crate::conflict_graph::BinaryConflictGraph;
use crate::index::NodeId;
use crate::lp::LpProblem;
use crate::problem::MipProblem;
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::conflict::{ConflictStore, WatchState};
use crate::search::conflict_trail::{apply_node_bounds_trailed, apply_suffix_bounds_trailed};
use crate::search::fbbt::{ActBase, FbbtWork, TrailSeed};
use crate::search::fbbt_obj::{ObjBaseline, ObjPhaseOpts, ObjPropStatus, TrailMode};
use crate::search::obj_prop::{ObjCutoff, ObjPropModel};
use crate::search::obj_prop_clique::{NODE_CLIQUE_MAX_DEPTH, propagate_clique_obj_at_node};
use crate::search::parallel_pool::ObjPropStats;
use crate::search::tree_state::BoundChain;
use crate::search::types::SearchNode;
use crate::search::{TreeEnv, TreeState};

pub(super) fn propagate_node_obj_and_clique(
    model: (&MipProblem, &LpProblem, &ObjPropModel),
    clique: (Option<&BinaryConflictGraph>, ObjCutoff, u32),
    linear_baseline: Option<ObjBaseline>,
    bounds: (&mut [f64], &mut [f64]),
    fbbt_and_base: (&mut FbbtWork, ActBase<'_>),
    conflicts: (&ConflictStore, &mut WatchState),
    stats: &mut ObjPropStats,
) -> Option<(bool, bool)> {
    let (reduced, lp, obj_prop) = model;
    let (conflict_graph, cutoff, depth) = clique;
    let (node_lb, node_ub) = bounds;
    let (fbbt, act_base) = fbbt_and_base;
    let (store, watches) = conflicts;
    let mut cutoff_tightened = false;
    if let Some(baseline) = linear_baseline {
        let out = fbbt.propagate_objective_phase(
            (reduced, lp),
            obj_prop,
            cutoff,
            (node_lb, node_ub),
            (store, watches),
            ObjPhaseOpts::full_node(lp.num_rows, baseline, TrailMode::Record, act_base),
        );
        stats.calls += out.calls;
        stats.tightenings += out.tightenings;
        match out.status {
            ObjPropStatus::CutoffPruned => {
                stats.pruned += 1;
                return None;
            }
            ObjPropStatus::Feasible {
                cutoff_tightened: lin_t,
            } => cutoff_tightened |= lin_t,
        }
    }
    let mut clq_tightened = false;
    if depth <= NODE_CLIQUE_MAX_DEPTH
        && let Some(graph) = conflict_graph.filter(|g| !g.is_empty())
    {
        let clq = propagate_clique_obj_at_node(
            (reduced, lp),
            (obj_prop, graph, cutoff),
            (node_lb, node_ub),
            (fbbt, act_base),
            (store, watches),
            true,
        );
        stats.calls += clq.calls;
        stats.tightenings += clq.tightenings;
        match clq.status {
            ObjPropStatus::CutoffPruned => {
                stats.pruned += 1;
                return None;
            }
            ObjPropStatus::Feasible {
                cutoff_tightened: clq_t,
            } => {
                cutoff_tightened |= clq_t;
                clq_tightened = clq_t;
            }
        }
    }
    Some((cutoff_tightened, clq_tightened))
}

pub(super) enum DomainProp {
    Feasible {
        cutoff_tightened: bool,
        obj_at_fixpoint: bool,
    },
    FbbtInfeasible,
    SymmetryPruned,
    CutoffPruned,
}

/// Snapshot of tree state right after `propagate_serial_node_domains` succeeds on a parent node.
/// Prevents arming `plunge_cache` if tree cuts, heuristics, or global updates mutated state mid-node.
#[derive(Debug, Clone, Copy)]
pub(super) struct PropStateSnap {
    pub(super) cutoff_tightened: bool,
    pub(super) obj_at_fixpoint: bool,
    pub(super) lp_epoch_id: u32,
    pub(super) conflict_len: usize,
    pub(super) conflict_gen_len: usize,
    pub(super) conflict_epoch: u64,
    pub(super) global_unit_fixings: usize,
    pub(super) inc_min_obj_bits: Option<u64>,
    pub(super) row_act_base_ver: u64,
}

/// Cached post-propagation state of the immediately preceding serial parent node.
#[derive(Debug, Clone)]
pub(super) struct PlungeCacheState {
    pub(super) parent_id: NodeId,
    pub(super) parent_chain: BoundChain,
    pub(super) snap: PropStateSnap,
}

/// Parent propagation metadata inherited by an incremental plunge child.
#[derive(Debug, Clone, Copy)]
pub(super) struct IncrementalPlungeCtx {
    pub(super) parent_cutoff_tightened: bool,
    pub(super) parent_obj_at_fixpoint: bool,
    pub(super) trail_start: usize,
}

/// Result of initializing `(node_lb, node_ub, fbbt.trail, node_changes_buf)` for a serial node.
#[derive(Debug, Clone, Copy)]
pub(super) enum NodeBoundsInit {
    /// Full root-to-node bounds materialized and applied.
    Full,
    /// Incremental suffix bounds applied directly onto the cached parent state.
    Incremental(IncrementalPlungeCtx),
    /// Direct bound contradiction before FBBT propagation.
    DirectInfeasible { from_cutoff: bool },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct PropSnapFlags {
    pub(super) cutoff_tightened: bool,
    pub(super) obj_at_fixpoint: bool,
}

impl TreeState<'_, '_> {
    #[inline]
    pub(super) fn invalidate_plunge_cache(&mut self) {
        *self.exec.plunge_cache_mut() = None;
    }

    #[inline]
    pub(super) fn capture_prop_snap(&self, flags: PropSnapFlags) -> PropStateSnap {
        PropStateSnap {
            cutoff_tightened: flags.cutoff_tightened,
            obj_at_fixpoint: flags.obj_at_fixpoint,
            lp_epoch_id: self.cuts.lp_epoch.id,
            conflict_len: self.prop.conflicts.len(),
            conflict_gen_len: self.prop.conflicts.gen_len(),
            conflict_epoch: self.prop.conflicts.epoch(),
            global_unit_fixings: self.prop.global_unit_fixings,
            inc_min_obj_bits: self.inc.min_obj().map(f64::to_bits),
            row_act_base_ver: self.prop.row_act_base.version(),
        }
    }

    #[inline]
    fn matches_prop_snap(&self, snap: &PropStateSnap) -> bool {
        self.cuts.lp_epoch.id == snap.lp_epoch_id
            && self.prop.conflicts.len() == snap.conflict_len
            && self.prop.conflicts.gen_len() == snap.conflict_gen_len
            && self.prop.conflicts.epoch() == snap.conflict_epoch
            && self.prop.global_unit_fixings == snap.global_unit_fixings
            && self.inc.min_obj().map(f64::to_bits) == snap.inc_min_obj_bits
            && self.prop.row_act_base.version() == snap.row_act_base_ver
            && !self.prop.symmetry.has_node_lex_symmetry()
            && !self.prop.fbbt.trail.is_levels_ready()
            && self.prop.fbbt.trail.num_cols() == self.model.root_lb.len()
    }

    pub(super) fn arm_plunge_cache(
        &mut self,
        parent_id: NodeId,
        parent_chain: &BoundChain,
        snap: PropStateSnap,
    ) {
        if !self.matches_prop_snap(&snap) {
            *self.exec.plunge_cache_mut() = None;
            return;
        }
        *self.exec.plunge_cache_mut() = Some(PlungeCacheState {
            parent_id,
            parent_chain: parent_chain.clone(),
            snap,
        });
    }

    /// Initializes `(node_lb, node_ub, fbbt.trail, node_changes_buf)` for `node`, using
    /// the incremental plunge fast path when `plunge_cache` is valid for `node`'s parent.
    pub(super) fn init_serial_node_bounds(&mut self, node: &SearchNode) -> NodeBoundsInit {
        if let Some(cache) = self.exec.plunge_cache_mut().take()
            && node.parent_id == Some(cache.parent_id)
            && self.matches_prop_snap(&cache.snap)
            && node
                .bound_changes
                .materialize_suffix_since(&cache.parent_chain, &mut self.buf.node_changes_buf)
        {
            let trail_start = self.prop.fbbt.trail.entries.len();
            if !apply_suffix_bounds_trailed(
                &self.buf.node_changes_buf,
                cache.parent_chain.len() as u32,
                &mut self.buf.node_lb,
                &mut self.buf.node_ub,
                &mut self.prop.fbbt.trail,
            ) {
                return NodeBoundsInit::DirectInfeasible {
                    from_cutoff: cache.snap.cutoff_tightened,
                };
            }
            return NodeBoundsInit::Incremental(IncrementalPlungeCtx {
                parent_cutoff_tightened: cache.snap.cutoff_tightened,
                parent_obj_at_fixpoint: cache.snap.obj_at_fixpoint,
                trail_start,
            });
        }

        node.bound_changes
            .materialize_into(&mut self.buf.node_changes_buf);
        if !apply_node_bounds_trailed(
            &self.model.root_lb,
            &self.model.root_ub,
            &self.buf.node_changes_buf,
            &mut self.buf.node_lb,
            &mut self.buf.node_ub,
            &mut self.prop.fbbt.trail,
        ) {
            return NodeBoundsInit::DirectInfeasible { from_cutoff: false };
        }
        NodeBoundsInit::Full
    }

    pub(super) fn propagate_serial_node_domains(
        &mut self,
        env: &TreeEnv<'_>,
        depth: u32,
        dbg_in_node: bool,
        incremental: Option<IncrementalPlungeCtx>,
    ) -> DomainProp {
        let parent_cutoff_tightened = incremental.is_some_and(|c| c.parent_cutoff_tightened);
        let obj_cutoff = self.current_obj_cutoff(env);
        let track_obj = obj_cutoff.is_some();
        if track_obj {
            if incremental.is_some() {
                self.prop.fbbt.obj_dirty = false;
            } else {
                self.prop
                    .fbbt
                    .reset_obj_touch(self.prop.obj_prop.model.num_terms());
            }
            self.prop
                .fbbt
                .record_obj_changes(&self.prop.obj_prop.model, &self.buf.node_changes_buf);
        }
        let prop_mark = ProfileMark::start();
        #[cfg(feature = "paranoia")]
        debug_assert!(
            self.prop
                .row_act_base
                .matches_bounds(&self.model.root_lb, &self.model.root_ub),
            "PARANOIA: row_act_base out of sync with root bounds"
        );
        let seed = match incremental {
            Some(ctx) => TrailSeed::Incremental {
                trail_start: ctx.trail_start,
            },
            None => TrailSeed::Full,
        };
        let (store, watches) = self.prop.conflicts.split_mut();
        let fbbt_ok = self.prop.fbbt.propagate_from_trail_with_base(
            (&self.model.reduced, &self.cuts.lp_epoch.lp),
            (&mut self.buf.node_lb, &mut self.buf.node_ub),
            seed,
            (store, watches),
            track_obj.then_some(self.prop.obj_prop.model.as_ref()),
            &self.prop.row_act_base,
        );
        self.metrics
            .profiler
            .record(ProfileComponent::Propagation, prop_mark);
        if !fbbt_ok {
            if parent_cutoff_tightened {
                self.metrics.telemetry.search.obj_prop_pruned += 1;
                return DomainProp::CutoffPruned;
            }
            return DomainProp::FbbtInfeasible;
        }
        let ran_symmetry = self.prop.symmetry.has_node_lex_symmetry();
        debug_assert!(!(incremental.is_some() && ran_symmetry));
        if ran_symmetry {
            let sym_mark = ProfileMark::start();
            let sym_ok = self.prop.symmetry.propagate_node(
                (
                    &self.model.reduced,
                    &self.cuts.lp_epoch.lp,
                    &self.prop.row_act_base,
                ),
                &mut self.prop.fbbt,
                &mut self.prop.conflicts,
                (&mut self.buf.node_lb, &mut self.buf.node_ub),
                (dbg_in_node, env.debug_sol, &self.model.map.reduced_to_orig),
            );
            self.metrics
                .profiler
                .record(ProfileComponent::SymmetryProp, sym_mark);
            if !sym_ok {
                return DomainProp::SymmetryPruned;
            }
        }
        let Some(cutoff) = obj_cutoff else {
            return DomainProp::Feasible {
                cutoff_tightened: parent_cutoff_tightened,
                obj_at_fixpoint: false,
            };
        };
        let skip_linear =
            incremental.is_some_and(|c| c.parent_obj_at_fixpoint) && !self.prop.fbbt.obj_dirty;
        self.propagate_serial_obj_phase(
            cutoff,
            depth,
            (parent_cutoff_tightened, ran_symmetry, skip_linear),
        )
    }

    fn propagate_serial_obj_phase(
        &mut self,
        cutoff: ObjCutoff,
        depth: u32,
        flags: (bool, bool, bool),
    ) -> DomainProp {
        let (parent_cutoff_tightened, ran_symmetry, skip_linear) = flags;
        let obj_mark = ProfileMark::start();
        let linear_baseline = (!skip_linear).then_some(if ran_symmetry {
            ObjBaseline::Full
        } else {
            ObjBaseline::RootTouched
        });
        let (store, watches) = self.prop.conflicts.split_mut();
        let mut obj_stats = ObjPropStats::default();
        let obj_act_base = ActBase::Root(&self.prop.row_act_base);
        let outcome = propagate_node_obj_and_clique(
            (
                &self.model.reduced,
                &self.cuts.lp_epoch.lp,
                &self.prop.obj_prop.model,
            ),
            (self.prop.obj_prop.conflict_graph.as_deref(), cutoff, depth),
            linear_baseline,
            (&mut self.buf.node_lb, &mut self.buf.node_ub),
            (&mut self.prop.fbbt, obj_act_base),
            (store, watches),
            &mut obj_stats,
        );
        self.metrics
            .profiler
            .record(ProfileComponent::Propagation, obj_mark);
        let st_tel = &mut self.metrics.telemetry.search;
        st_tel.obj_prop_calls += obj_stats.calls;
        st_tel.obj_prop_tightenings += obj_stats.tightenings;
        st_tel.obj_prop_pruned += obj_stats.pruned;
        match outcome {
            None => DomainProp::CutoffPruned,
            Some((cutoff_tightened, clq_tightened)) => DomainProp::Feasible {
                cutoff_tightened: parent_cutoff_tightened | cutoff_tightened,
                obj_at_fixpoint: !self.prop.fbbt.obj_dirty && !clq_tightened,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::index::ColIdx;
    use crate::lp::{LpMethod, LpSolution, LpStatus, VarStatus};
    use crate::paranoia::DebugSolution;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::search::conflict::{ConflictModel, ConflictPool};
    use crate::search::conflict::{UipLearnResult, analyze_fbbt_uip_conflict};
    use crate::search::root::{RootEnv, RootOutcome, solve_root_with_restarts};
    use crate::search::submip::try_serial_local_rc_fix;
    use crate::search::telemetry::IncumbentTracker;
    use crate::search::tree_cuts::apply_lp_epoch_transition;
    use crate::search::types::{
        BoundChange, SearchConfig, SearchProblem, detect_exact_obj_lattice, is_objective_integral,
    };
    use crate::toggles::SolverToggles;
    use crate::trace_log::TraceLog;
    use crate::types::ExactLpDual;

    fn mk_var(name: &str, var_type: VarType, lb: f64, ub: f64, obj: f64) -> Variable {
        Variable {
            name: name.to_string(),
            var_type,
            lb,
            ub,
            obj,
        }
    }

    fn mk_le(name: &str, cols: &[u32], vals: &[f64], rhs: f64) -> ConstraintRow {
        ConstraintRow {
            name: name.to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: cols.iter().map(|&c| ColIdx(c)).collect(),
            vals: vals.to_vec(),
        }
    }

    fn mk_bc(col: u32, is_lower: bool, bound: f64) -> BoundChange {
        BoundChange {
            bound,
            col,
            is_lower,
            from_rc_fix: false,
        }
    }

    fn mk_node(
        id: u64,
        parent_id: Option<u64>,
        depth: u32,
        bound_changes: BoundChain,
    ) -> SearchNode {
        SearchNode {
            id: NodeId(id),
            parent_id: parent_id.map(NodeId),
            depth,
            dual_bound: -100.0,
            bound_changes,
            basis: None,
            origin: None,
            branch_origin: crate::search::types::BranchOrigin::Standard,
        }
    }

    fn make_plunge_chain_mip() -> (MipProblem, PresolveMap, DebugSolution) {
        // 8 variables: binaries x0..x5 and integers y6, y7 in [0, 4].
        // Cascading FBBT implications across depths + an objective-cutoff tightening path:
        //   r0: x0 - x1 <= 0          (x0=1 => x1=1)
        //   r1: x1 + x2 <= 1          (x1=1 => x2=0)
        //   r2: 2*x3 - y6 <= 0        (x3=1 => y6>=2)
        //   r3: y6 + y7 <= 5          (y6>=2 => y7<=3)
        //   r4: x1 + x3 + x4 <= 2     (x1=1, x3=1 => x4=0)
        //   r5: x4 - x5 >= 0          (x4=0 => x5=0, written -x4 + x5 <= 0)
        //   r6: x0 + x3 + x5 <= 2.5   (fractional root LP)
        //   r7: x2 + x4 + y7 >= 1     (written -x2 - x4 - y7 <= -1; forces y7>=1 when x2=x4=0)
        // Valid integer solution: x0=0, x1=0, x2=1, x3=0, x4=0, x5=0, y6=0, y7=0 (obj = -2).
        let vars = vec![
            mk_var("x0", VarType::Binary, 0.0, 1.0, 1.0),
            mk_var("x1", VarType::Binary, 0.0, 1.0, 1.0),
            mk_var("x2", VarType::Binary, 0.0, 1.0, -2.0),
            mk_var("x3", VarType::Binary, 0.0, 1.0, 2.0),
            mk_var("x4", VarType::Binary, 0.0, 1.0, 1.0),
            mk_var("x5", VarType::Binary, 0.0, 1.0, 3.0),
            mk_var("y6", VarType::Integer, 0.0, 4.0, 1.0),
            mk_var("y7", VarType::Integer, 0.0, 4.0, 1.0),
            mk_var("x8", VarType::Binary, 0.0, 1.0, -2.0),
            mk_var("x9", VarType::Binary, 0.0, 1.0, -2.0),
            mk_var("x10", VarType::Binary, 0.0, 1.0, -5.0),
        ];
        let rows = vec![
            mk_le("r0", &[0, 1], &[1.0, -1.0], 0.0),
            mk_le("r1", &[1, 2], &[1.0, 1.0], 1.0),
            mk_le("r2", &[3, 6], &[1.0, -1.0], 0.0),
            mk_le("r3", &[6, 7], &[1.0, 1.0], 5.0),
            mk_le("r4", &[1, 3, 4, 6], &[1.0, 1.0, 1.0, 1.0], 3.0),
            mk_le("r5", &[4, 5], &[-1.0, 1.0], 0.0),
            mk_le("r6", &[0, 3, 5], &[1.0, 1.0, 1.0], 2.5),
            mk_le("r7", &[2, 4, 7], &[-1.0, -1.0, -1.0], -1.0),
            // Asymmetric fractional knapsack keeps root LP fractional with no lex symmetry.
            mk_le("frac_knap", &[8, 9, 10], &[2.0, 3.0, 4.0], 5.0),
        ];
        let prob = MipProblem::new(
            "plunge_chain".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let map = PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };
        let dbg = DebugSolution::new(
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            1e-6,
        );
        (prob, map, dbg)
    }

    fn setup_tree<'a, 'b>(
        prob: &'a MipProblem,
        map: &'a PresolveMap,
        cfg: &'a SearchConfig,
        dbg: Option<&'a DebugSolution>,
        trace: &'b mut TraceLog<'b>,
    ) -> Option<(TreeEnv<'a>, TreeState<'a, 'b>)> {
        let sp = SearchProblem {
            orig: prob,
            reduced: prob,
            map,
            initial_conflicts: &[],
            block_proj_cert: None,
        };
        let obj_is_integral = is_objective_integral(prob);
        let obj_lattice = detect_exact_obj_lattice(prob);
        let root_env = RootEnv {
            orig_problem: prob,
            config: cfg,
            debug_sol: dbg,
            budget: Budget::unbounded(),
            obj_is_integral,
            obj_lattice,
        };
        let RootOutcome::Ready(ready) = solve_root_with_restarts(&root_env, sp, trace, None) else {
            return None;
        };
        let env = TreeEnv {
            orig_problem: prob,
            config: cfg,
            debug_sol: dbg,
            budget: Budget::unbounded(),
            obj_is_integral,
            obj_lattice,
            effective_node_limit: crate::search::NodeLimit::Unlimited,
            num_workers: 1,
        };
        let (st, _, _, _) = TreeState::from_root(*ready, 1, true, trace);
        Some((env, st))
    }

    fn mk_cfg() -> SearchConfig {
        SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads: 1,
            verbosity: crate::search::SearchVerbosity::Quiet,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            role: crate::search::SearchRole::SubMip,
            toggles: SolverToggles::default(),
            lp_method: LpMethod::DualSimplex,
            initial_primal_cutoff: None,
            ..SearchConfig::default()
        }
    }

    fn step_prop(
        env: &TreeEnv<'_>,
        st: &mut TreeState<'_, '_>,
        node: &SearchNode,
        expect_inc: bool,
    ) -> PropStateSnap {
        let init = st.init_serial_node_bounds(node);
        let inc_ctx = if expect_inc {
            assert!(
                matches!(init, NodeBoundsInit::Incremental(_)),
                "expected incremental plunge hit for node {:?}",
                node.id
            );
            let NodeBoundsInit::Incremental(ctx) = init else {
                return st.capture_prop_snap(PropSnapFlags::default());
            };
            Some(ctx)
        } else {
            assert!(matches!(init, NodeBoundsInit::Full));
            None
        };
        let prop = st.propagate_serial_node_domains(env, node.depth, false, inc_ctx);
        assert!(
            matches!(prop, DomainProp::Feasible { .. }),
            "expected feasible propagation for node {:?}",
            node.id
        );
        let DomainProp::Feasible {
            cutoff_tightened,
            obj_at_fixpoint,
        } = prop
        else {
            return st.capture_prop_snap(PropSnapFlags::default());
        };
        st.capture_prop_snap(PropSnapFlags {
            cutoff_tightened,
            obj_at_fixpoint,
        })
    }

    #[test]
    fn incremental_plunge_matches_full_propagation_across_multi_level_chain() {
        let (prob, map, dbg) = make_plunge_chain_mip();
        let cfg = mk_cfg();
        let (mut t_inc, mut t_full) = (TraceLog::default(), TraceLog::default());
        let inc_setup = setup_tree(&prob, &map, &cfg, Some(&dbg), &mut t_inc);
        let full_setup = setup_tree(&prob, &map, &cfg, Some(&dbg), &mut t_full);
        assert!(inc_setup.is_some() && full_setup.is_some());
        let (Some((env_inc, mut st_inc)), Some((env_full, mut st_full))) = (inc_setup, full_setup)
        else {
            return;
        };

        let c1 = BoundChain::empty().push_one(mk_bc(0, true, 1.0));
        let c2 = c1.push_one(mk_bc(3, true, 1.0));
        let c3 = c2.push_one(mk_bc(7, true, 2.0));
        let n1 = mk_node(10, Some(0), 1, c1);
        let n2 = mk_node(11, Some(10), 2, c2);
        let n3 = mk_node(12, Some(11), 3, c3);

        for (idx, node) in [&n1, &n2, &n3].into_iter().enumerate() {
            let snap_i = step_prop(&env_inc, &mut st_inc, node, idx > 0);
            let snap_f = step_prop(&env_full, &mut st_full, node, false);
            assert_eq!(snap_i.cutoff_tightened, snap_f.cutoff_tightened);
            assert_eq!(st_inc.buf.node_lb, st_full.buf.node_lb);
            assert_eq!(st_inc.buf.node_ub, st_full.buf.node_ub);
            st_inc.arm_plunge_cache(node.id, &node.bound_changes, snap_i);
        }
        assert!((st_inc.buf.node_lb[1] - 1.0).abs() < 1e-9);
        assert!(st_inc.buf.node_ub[2].abs() < 1e-9);
        assert!(st_inc.buf.node_ub[4].abs() < 1e-9);
        assert!(st_inc.buf.node_ub[5].abs() < 1e-9);
        assert!((st_inc.buf.node_lb[6] - 1.0).abs() < 1e-9);
        assert!((st_inc.buf.node_ub[6] - 1.0).abs() < 1e-9);
        assert!((st_inc.buf.node_lb[7] - 2.0).abs() < 1e-9);
        assert!((st_inc.buf.node_ub[7] - 4.0).abs() < 1e-9);
    }

    #[test]
    fn incremental_plunge_learns_valid_1uip_conflict_and_matches_obj_cutoff() {
        let (prob, map, dbg) = make_plunge_chain_mip();
        let cfg = mk_cfg();
        let (mut t_inc, mut t_full) = (TraceLog::default(), TraceLog::default());
        let inc_setup = setup_tree(&prob, &map, &cfg, Some(&dbg), &mut t_inc);
        let full_setup = setup_tree(&prob, &map, &cfg, Some(&dbg), &mut t_full);
        assert!(inc_setup.is_some() && full_setup.is_some());
        let (Some((env_inc, mut st_inc)), Some((env_full, mut st_full))) = (inc_setup, full_setup)
        else {
            return;
        };

        // d1 (x0=1 => x1=1, x2=0) -> d2 (y7<=0 => x4=1) -> d3 (x3=1 => r4 conflict!).
        let c1 = BoundChain::empty().push_one(mk_bc(0, true, 1.0));
        let c2 = c1.push_one(mk_bc(7, false, 0.0));
        let c3 = c2.push_one(mk_bc(3, true, 1.0));
        let n1 = mk_node(10, Some(0), 1, c1.clone());
        let n2 = mk_node(20, Some(10), 2, c2);
        let n3 = mk_node(21, Some(20), 3, c3);

        let snap1 = step_prop(&env_inc, &mut st_inc, &n1, false);
        st_inc.arm_plunge_cache(n1.id, &n1.bound_changes, snap1);
        let snap2 = step_prop(&env_inc, &mut st_inc, &n2, true);
        assert!((st_inc.buf.node_lb[4] - 1.0).abs() < 1e-9);
        st_inc.arm_plunge_cache(n2.id, &n2.bound_changes, snap2);

        let init3 = st_inc.init_serial_node_bounds(&n3);
        assert!(matches!(init3, NodeBoundsInit::Incremental(_)));
        let NodeBoundsInit::Incremental(ctx3) = init3 else {
            return;
        };
        assert!(matches!(
            st_inc.propagate_serial_node_domains(&env_inc, n3.depth, false, Some(ctx3)),
            DomainProp::FbbtInfeasible
        ));

        let mut pool = ConflictPool::new(prob.num_vars());
        let (mut rlb, mut rub) = (st_inc.model.root_lb.clone(), st_inc.model.root_ub.clone());
        let model = ConflictModel {
            reduced: &st_inc.model.reduced,
            map: &st_inc.model.map,
            lp: &st_inc.cuts.lp_epoch.lp,
            debug_sol: Some(&dbg),
        };
        let uip = analyze_fbbt_uip_conflict(
            &model,
            &mut rlb,
            &mut rub,
            (&st_inc.buf.node_lb, &st_inc.buf.node_ub),
            &mut st_inc.prop.fbbt.trail,
            &mut pool,
        );
        assert_eq!(uip, UipLearnResult::ClauseAdded);
        assert!(pool.len() + pool.gen_len() >= 1);

        // Objective-cutoff equivalence across incremental plunge vs full propagation.
        // At n1 (x0=1 => x1=1, x2=0): clique min obj = 2 - 5 = -3 <= -2 (feasible).
        // At n2 (x3=1 => y6>=1, x4=0, x5=0, y7>=1): clique min obj = 6 - 5 = +1 > -2 (pruned).
        st_inc.inc = IncumbentTracker::with_cutoff(ObjSense::Minimize, Some(-1.0));
        st_full.inc = IncumbentTracker::with_cutoff(ObjSense::Minimize, Some(-1.0));
        st_inc.invalidate_plunge_cache();
        let osnap1 = step_prop(&env_inc, &mut st_inc, &n1, false);
        let osnap1_f = step_prop(&env_full, &mut st_full, &n1, false);
        assert_eq!(osnap1.cutoff_tightened, osnap1_f.cutoff_tightened);
        assert_eq!(st_inc.buf.node_lb, st_full.buf.node_lb);
        assert_eq!(st_inc.buf.node_ub, st_full.buf.node_ub);
        st_inc.arm_plunge_cache(n1.id, &n1.bound_changes, osnap1);

        let n2_obj = mk_node(30, Some(10), 2, c1.push_one(mk_bc(3, true, 1.0)));
        let oinit2 = st_inc.init_serial_node_bounds(&n2_obj);
        assert!(matches!(oinit2, NodeBoundsInit::Incremental(_)));
        let NodeBoundsInit::Incremental(octx2) = oinit2 else {
            return;
        };
        assert!(matches!(
            st_full.init_serial_node_bounds(&n2_obj),
            NodeBoundsInit::Full
        ));
        assert!(matches!(
            st_inc.propagate_serial_node_domains(&env_inc, n2_obj.depth, false, Some(octx2)),
            DomainProp::CutoffPruned
        ));
        assert!(matches!(
            st_full.propagate_serial_node_domains(&env_full, n2_obj.depth, false, None),
            DomainProp::CutoffPruned
        ));
    }

    #[test]
    fn plunge_cache_invalidates_on_backtrack_epoch_incumbent_conflict_and_rc_fix() {
        let (prob, map, dbg) = make_plunge_chain_mip();
        let cfg = mk_cfg();
        let mut trace = TraceLog::default();
        let setup = setup_tree(&prob, &map, &cfg, Some(&dbg), &mut trace);
        assert!(setup.is_some());
        let Some((env, mut st)) = setup else {
            return;
        };

        let p_chain = BoundChain::empty().push_one(mk_bc(0, true, 1.0));
        let c_chain = p_chain.push_one(mk_bc(3, true, 1.0));
        let p_node = mk_node(10, Some(0), 1, p_chain);
        let c_node = mk_node(11, Some(10), 2, c_chain.clone());
        let other_node = mk_node(12, Some(99), 2, c_chain);

        let arm_parent = |st: &mut TreeState<'_, '_>| {
            st.invalidate_plunge_cache();
            let snap = step_prop(&env, st, &p_node, false);
            st.arm_plunge_cache(p_node.id, &p_node.bound_changes, snap);
            snap
        };

        arm_parent(&mut st);
        assert!(matches!(
            st.init_serial_node_bounds(&other_node),
            NodeBoundsInit::Full
        ));

        arm_parent(&mut st);
        st.inc = IncumbentTracker::with_cutoff(ObjSense::Minimize, Some(10.0));
        assert!(matches!(
            st.init_serial_node_bounds(&c_node),
            NodeBoundsInit::Full
        ));

        arm_parent(&mut st);
        assert!(st.prop.conflicts.add_clause(vec![(0, true), (5, true)]));
        assert!(matches!(
            st.init_serial_node_bounds(&c_node),
            NodeBoundsInit::Full
        ));

        arm_parent(&mut st);
        st.prop.global_unit_fixings += 1;
        assert!(matches!(
            st.init_serial_node_bounds(&c_node),
            NodeBoundsInit::Full
        ));

        // Mid-node LP epoch transition (e.g. tree cuts) must refuse to arm plunge_cache!
        st.invalidate_plunge_cache();
        let snap_before_epoch = step_prop(&env, &mut st, &p_node, false);
        let new_lp = st.lp().clone();
        let active = st.cuts.lp_epoch.active_cuts.to_vec();
        apply_lp_epoch_transition(&mut st, new_lp, active);
        st.arm_plunge_cache(p_node.id, &p_node.bound_changes, snap_before_epoch);
        assert!(matches!(
            st.init_serial_node_bounds(&c_node),
            NodeBoundsInit::Full
        ));
    }

    #[test]
    fn local_rc_fix_and_sb_deductions_stay_invalidated_and_preserve_soundness() {
        let (prob, map, dbg) = make_plunge_chain_mip();
        let cfg = mk_cfg();
        let mut trace = TraceLog::default();
        let setup = setup_tree(&prob, &map, &cfg, Some(&dbg), &mut trace);
        assert!(setup.is_some());
        let Some((env, mut st)) = setup else {
            return;
        };

        let p_chain = BoundChain::empty().push_one(mk_bc(0, true, 1.0));
        let p_node = mk_node(10, Some(0), 1, p_chain.clone());
        st.inc = IncumbentTracker::with_cutoff(ObjSense::Minimize, Some(5.0));
        let _snap = step_prop(&env, &mut st, &p_node, false);
        let n = prob.num_vars();
        let mut rcs = vec![0.0; n];
        rcs[3] = 10.0;
        let lp_sol = LpSolution {
            status: LpStatus::Optimal,
            obj_value: 5.0,
            primal: vec![0.0; n],
            row_duals: Vec::new(),
            reduced_costs: rcs,
            basis: crate::lp::Basis {
                basic_vars: Vec::new(),
                var_status: vec![VarStatus::AT_LOWER; n + st.lp().num_rows],
                dse_weights: None,
            },
            iters: 1,
            farkas_ray: None,
            safe_dual_bound: Some(ExactLpDual(5.0)),
            telemetry: crate::stats::LpTelemetry::default(),
        };
        let mut extra = Vec::new();
        assert!(try_serial_local_rc_fix(&env, &mut st, &lp_sol, &mut extra, false).is_none());
        assert_eq!(extra.len(), 1);
        assert_eq!(extra[0].col, 3);
        assert!(extra[0].from_rc_fix);
        assert!(st.buf.node_ub[3].abs() < 1e-9);
        // Because `extra` is non-empty, `apply_serial_branch_decision` leaves `plunge_cache`
        // unarmed (`None`), so the child cleanly runs full root-to-node propagation.
        let c_rc_chain = p_chain.extend_with(extra).push_one(mk_bc(4, true, 1.0));
        let c_rc_node = mk_node(14, Some(10), 2, c_rc_chain);
        assert!(matches!(
            st.init_serial_node_bounds(&c_rc_node),
            NodeBoundsInit::Full
        ));
        assert!(st.buf.node_ub[3].abs() < 1e-9);
        assert!((st.buf.node_lb[4] - 1.0).abs() < 1e-9);
    }
}

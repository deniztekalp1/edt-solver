use crate::lp::safe_dual::{
    SafeDualEvalRequest, SafeDualInput, SafeDualScratch, add_directed, clamp_row_dual,
    compute_reduced_cost_interval, compute_reduced_cost_interval_fast,
    eval_unscaled_safe_dual_into,
};
use crate::lp::{LpProblem, ScaledLpModel};
use crate::lp::{LpSolution, LpStatus};
use crate::problem::{MipProblem, VarType};
use crate::profiler::{ComponentProfiler, ProfileComponent, ProfileMark};
use crate::reformulate::ObjLattice;
use crate::search::BOUND_TOL;
use crate::search::conflict::simplify_bound_disj;
use crate::search::conflict::{
    ConflictModel, FarkasLearnResult, MAX_CONFLICT_CLAUSE_LEN, learn_farkas_conflict,
};
use crate::search::conflict::{ConflictPool, ConflictStore, MAX_GEN_CLAUSE_LEN};
use crate::search::conflict::{UipLearnResult, commit_learned_disjunction, resolve_to_1uip};
use crate::search::conflict_trail::{BoundDisjLit, FbbtTrail, TrailReason};
use crate::search::leaf::paranoia_assert_node_not_pruned;
use crate::search::obj_prop::ObjCutoff;
use crate::search::obj_prop::mul_directed;
use crate::search::parallel_pool::{RoundSnapshot, StaticTreeData};
use crate::search::{TreeEnv, TreeState};
use crate::stats::BoundPruneSite;
use crate::types::PrimalBound;

const MAX_DUAL_PROOF_WORKING_LEN: usize = 64;
const MAX_CONT_LIFT_STEPS: usize = 64;
pub(super) const MAX_DUAL_PROOF_CLAUSE_LEN: usize = 16;
pub(super) const MAX_DUAL_PROOF_CLAUSE_LEN_SATURATED: usize = 6;
const DUAL_PROOF_WORK_MIN_TOTAL: u64 = 100_000;
const DUAL_PROOF_WORK_CAP_NUM: u64 = 25;
const DUAL_PROOF_WORK_CAP_DEN: u64 = 1_000;

pub(super) struct ExtractedCutoffDualProof {
    pub(super) clause: Option<Vec<BoundDisjLit>>,
    pub(super) lbd: u16,
    pub(super) bumped: Vec<u32>,
    pub(super) cert_failed: bool,
    pub(super) uip_shrunk: bool,
}

impl ExtractedCutoffDualProof {
    const fn empty(cert_failed: bool) -> Self {
        Self {
            clause: None,
            lbd: 0,
            bumped: Vec::new(),
            cert_failed,
            uip_shrunk: false,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct ActivityView<'a> {
    pub(super) max_activity: f64,
    pub(super) activity: &'a [f64],
}

impl ActivityView<'_> {
    #[inline]
    fn normalized(self, col: usize) -> f64 {
        if self.max_activity > 0.0 && col < self.activity.len() {
            self.activity[col] / self.max_activity
        } else {
            0.0
        }
    }
}

pub(super) struct DualProofExtractCtx<'a> {
    pub(super) reduced: &'a MipProblem,
    pub(super) lp: &'a LpProblem,
    pub(super) scaled_model: &'a ScaledLpModel,
    pub(super) store: &'a ConflictStore,
    pub(super) activity: ActivityView<'a>,
}

pub(super) struct DualProofLpData<'a> {
    pub(super) row_duals: &'a [f64],
    pub(super) reduced_costs: &'a [f64],
    pub(super) z_node: f64,
    pub(super) cutoff_rhs: f64,
    pub(super) allow_uip: bool,
    pub(super) max_clause_len: usize,
}

struct DualProofCand {
    col: usize,
    lit_is_lower: bool,
    cur_bnd: f64,
    root_bnd: f64,
    abs_d: f64,
    gain: f64,
    is_binary: bool,
}

struct CertBoxCtx<'a> {
    scaled_model: &'a ScaledLpModel,
    row_duals: &'a [f64],
    z_node: f64,
    cutoff_rhs: f64,
    tightened_cols: &'a [usize],
    root_bounds: (&'a [f64], &'a [f64]),
    node_bounds: (&'a [f64], &'a [f64]),
}

#[inline]
pub(super) fn dual_proof_work_allowed(ca_work: u64, total_work: u64) -> bool {
    total_work < DUAL_PROOF_WORK_MIN_TOTAL
        || ca_work.saturating_mul(DUAL_PROOF_WORK_CAP_DEN)
            <= total_work.saturating_mul(DUAL_PROOF_WORK_CAP_NUM)
}

#[inline]
pub(super) fn dual_proof_max_clause_len(conflicts: &ConflictPool) -> usize {
    let len = conflicts.len();
    let num_cols = conflicts.store().num_cols();
    let cap_saturated = conflicts.max_clauses() > 0
        && len.saturating_mul(4) >= conflicts.max_clauses().saturating_mul(3);
    let dense_cap = num_cols.saturating_mul(4).max(64);
    let very_dense_cap = num_cols.saturating_mul(8).max(128);
    if len >= very_dense_cap {
        4
    } else if cap_saturated || len >= dense_cap {
        MAX_DUAL_PROOF_CLAUSE_LEN_SATURATED
    } else {
        MAX_DUAL_PROOF_CLAUSE_LEN
    }
}

#[inline]
pub(super) fn dual_proof_max_gen_len(conflicts: &ConflictPool) -> usize {
    let saturated = conflicts.max_gen_clauses() > 0
        && conflicts.gen_len().saturating_mul(4) >= conflicts.max_gen_clauses().saturating_mul(3);
    if saturated {
        MAX_DUAL_PROOF_CLAUSE_LEN_SATURATED
    } else {
        MAX_DUAL_PROOF_CLAUSE_LEN.min(MAX_GEN_CLAUSE_LEN)
    }
}

#[inline]
fn delta_lb_down(d_hi: f64, tilde_lb: f64, node_lb: f64) -> Option<f64> {
    if tilde_lb >= node_lb || d_hi <= 0.0 {
        return Some(0.0);
    }
    if !tilde_lb.is_finite() || !node_lb.is_finite() {
        return None;
    }
    let diff = add_directed(tilde_lb, -node_lb, false);
    if !diff.is_finite() || diff > 0.0 {
        return None;
    }
    mul_directed(d_hi, diff, false)
}

#[inline]
fn delta_ub_down(d_lo: f64, tilde_ub: f64, node_ub: f64) -> Option<f64> {
    if tilde_ub <= node_ub || d_lo >= 0.0 {
        return Some(0.0);
    }
    if !tilde_ub.is_finite() || !node_ub.is_finite() {
        return None;
    }
    let diff = add_directed(tilde_ub, -node_ub, true);
    if !diff.is_finite() || diff < 0.0 {
        return None;
    }
    mul_directed(d_lo, diff, false)
}

fn certify_relaxed_box_safe_dual(
    ctx: &CertBoxCtx<'_>,
    cands: &[DualProofCand],
    kept: &[bool],
) -> Option<f64> {
    let (root_lb, root_ub) = ctx.root_bounds;
    let (node_lb, node_ub) = ctx.node_bounds;
    let orig_obj = ctx.scaled_model.orig_obj();
    let col_starts = ctx.scaled_model.col_starts();
    let col_rows = ctx.scaled_model.col_rows();
    let orig_col_vals = ctx.scaled_model.orig_col_vals();

    let mut z_cert = ctx.z_node;
    let mut work = ctx.tightened_cols.len() as u64;
    for &j in ctx.tightened_cols {
        let (mut tl, mut tu) = (root_lb[j], root_ub[j]);
        if let Some(pos) = cands.iter().position(|c| c.col == j)
            && kept[pos]
        {
            let c = &cands[pos];
            if c.lit_is_lower {
                tu = c.cur_bnd;
            } else {
                tl = c.cur_bnd;
            }
        }
        tl = tl.min(node_lb[j]);
        tu = tu.max(node_ub[j]);
        if tl >= node_lb[j] && tu <= node_ub[j] {
            continue;
        }
        let (s, e) = (col_starts[j], col_starts[j + 1]);
        work = work.saturating_add((e - s) as u64 + 1);
        let fast = compute_reduced_cost_interval_fast(
            orig_obj[j],
            &col_rows[s..e],
            &orig_col_vals[s..e],
            ctx.row_duals,
        );
        let needs_exact = match fast {
            None => true,
            Some((_, d_lo, d_hi)) => {
                let width = d_hi - d_lo;
                let inf_ambig = (d_lo < 0.0 && d_hi > 0.0) && (!tl.is_finite() || !tu.is_finite());
                let span = (node_lb[j] - tl)
                    .abs()
                    .max((tu - node_ub[j]).abs())
                    .min(1e12);
                inf_ambig || !span.is_finite() || width * span > 1e-8
            }
        };
        let (_, d_lo, d_hi) = if needs_exact {
            work = work.saturating_add((e - s) as u64 + 1);
            compute_reduced_cost_interval(
                orig_obj[j],
                &col_rows[s..e],
                &orig_col_vals[s..e],
                ctx.row_duals,
            )?
        } else {
            fast?
        };
        let delta = if d_lo >= 0.0 {
            delta_lb_down(d_hi, tl, node_lb[j])?
        } else if d_hi <= 0.0 {
            delta_ub_down(d_lo, tu, node_ub[j])?
        } else {
            delta_lb_down(d_hi, tl, node_lb[j])?.min(delta_ub_down(d_lo, tu, node_ub[j])?)
        };
        z_cert = add_directed(z_cert, delta, false);
        if !z_cert.is_finite() || z_cert <= ctx.cutoff_rhs {
            crate::work::add(work.max(1));
            return None;
        }
    }
    crate::work::add(work.max(1));
    (z_cert.is_finite() && z_cert > ctx.cutoff_rhs).then_some(z_cert)
}

fn certify_with_restore(
    cert_ctx: &CertBoxCtx<'_>,
    cands: &[DualProofCand],
    kept: &mut [bool],
) -> bool {
    if certify_relaxed_box_safe_dual(cert_ctx, cands, kept).is_some() {
        return true;
    }
    let mut restored = 0usize;
    for i in 0..cands.len() {
        if !kept[i] && restored < 2 {
            kept[i] = true;
            restored += 1;
            if certify_relaxed_box_safe_dual(cert_ctx, cands, kept).is_some() {
                return true;
            }
        }
    }
    false
}

fn lift_continuous_duals_along_trail(
    ctx: &DualProofExtractCtx<'_>,
    base_duals: &[f64],
    base_rc: &[f64],
    node_bounds: (&[f64], &[f64]),
    trail: &FbbtTrail,
) -> Option<(Vec<f64>, Vec<f64>, f64)> {
    if trail.entries.is_empty() {
        return None;
    }
    let lp = ctx.lp;
    let mut y = base_duals.to_vec();
    let mut rc = base_rc.to_vec();
    let (mut lifted_steps, mut work) = (0usize, 0u64);

    for e in trail.entries.iter().rev() {
        if lifted_steps >= MAX_CONT_LIFT_STEPS {
            break;
        }
        let c = e.col as usize;
        if c >= ctx.reduced.vars.len() || ctx.reduced.vars[c].var_type != VarType::Continuous {
            continue;
        }
        let TrailReason::Row { row_idx, from_rhs } = e.reason else {
            continue;
        };
        if row_idx >= lp.num_rows || row_idx >= y.len() {
            continue;
        }
        let dj = rc[c];
        if !((e.is_lower && dj > 1e-12) || (!e.is_lower && dj < -1e-12)) {
            continue;
        }
        let (start, end) = (lp.row_starts[row_idx], lp.row_starts[row_idx + 1]);
        work = work.saturating_add((end - start) as u64);
        let Some(a_rc) = (start..end)
            .find(|&pos| lp.row_cols[pos] == c)
            .map(|pos| lp.row_vals[pos])
            .filter(|v| v.abs() > 1e-12)
        else {
            continue;
        };
        let delta_y = dj / a_rc;
        let feasible_dir = delta_y.is_finite()
            && if from_rhs {
                lp.row_rhs[row_idx].is_finite() && delta_y < 0.0
            } else {
                lp.row_lhs[row_idx].is_finite() && delta_y > 0.0
            };
        if !feasible_dir {
            continue;
        }
        let new_y = clamp_row_dual(
            y[row_idx] + delta_y,
            lp.row_lhs[row_idx],
            lp.row_rhs[row_idx],
        );
        let applied_dy = new_y - y[row_idx];
        if applied_dy.abs() <= 1e-15 || !applied_dy.is_finite() {
            continue;
        }
        y[row_idx] = new_y;
        for pos in start..end {
            rc[lp.row_cols[pos]] -= applied_dy * lp.row_vals[pos];
        }
        lifted_steps += 1;
    }
    if lifted_steps == 0 {
        return None;
    }
    crate::work::add(work.max(1));
    let safe_in = SafeDualInput::from_model(ctx.scaled_model, node_bounds.0, node_bounds.1, None);
    let mut scratch = SafeDualScratch::default();
    let (safe_bound, _) = eval_unscaled_safe_dual_into(
        &safe_in,
        &y,
        SafeDualEvalRequest::SafeBoundAndReducedCosts,
        &mut scratch,
    );
    let z_lifted = safe_bound?;
    z_lifted.is_finite().then_some((y, scratch.rc, z_lifted))
}

fn collect_dual_proof_cands(
    reduced: &MipProblem,
    rc: &[f64],
    root_bounds: (&[f64], &[f64]),
    node_bounds: (&[f64], &[f64]),
    tightened_cols: &[usize],
) -> Option<(Vec<DualProofCand>, f64)> {
    let (root_lb, root_ub) = root_bounds;
    let (node_lb, node_ub) = node_bounds;
    let mut cands = Vec::new();
    let mut cont_loss = 0.0_f64;

    for &j in tightened_cols {
        let dj = rc[j];
        if !dj.is_finite() {
            return None;
        }
        let vt = reduced.vars[j].var_type;
        let is_int = matches!(vt, VarType::Binary | VarType::Integer);
        let is_binary = vt == VarType::Binary;

        let side = if node_lb[j] > root_lb[j] && dj > 1e-12 {
            Some((false, node_lb[j], root_lb[j], dj))
        } else if node_ub[j] < root_ub[j] && dj < -1e-12 {
            Some((true, node_ub[j], root_ub[j], -dj))
        } else {
            None
        };
        let Some((lit_is_lower, nb, rb, abs_d)) = side else {
            continue;
        };
        let int_bnd = nb.round();
        let diff = (nb - rb).abs();
        if !is_int || diff <= BOUND_TOL || (nb - int_bnd).abs() > 1e-5 {
            if !rb.is_finite() {
                return None;
            }
            cont_loss += abs_d * diff;
        } else {
            let gain = if rb.is_finite() {
                abs_d * (int_bnd - rb).abs()
            } else {
                f64::INFINITY
            };
            cands.push(DualProofCand {
                col: j,
                lit_is_lower,
                cur_bnd: int_bnd,
                root_bnd: rb,
                abs_d,
                gain,
                is_binary,
            });
        }
    }
    Some((cands, cont_loss))
}

fn shrink_and_widen_cands(
    cands: &mut [DualProofCand],
    activity: ActivityView<'_>,
    mut avail: f64,
) -> Vec<bool> {
    cands.sort_by(|a, b| {
        b.gain
            .total_cmp(&a.gain)
            .then_with(|| {
                activity
                    .normalized(b.col)
                    .total_cmp(&activity.normalized(a.col))
            })
            .then_with(|| a.col.cmp(&b.col))
    });
    let mut kept = vec![true; cands.len()];
    for i in (0..cands.len()).rev() {
        if avail <= 0.0 {
            break;
        }
        let c = &mut cands[i];
        if c.root_bnd.is_finite() {
            let full_cost = c.abs_d * (c.cur_bnd - c.root_bnd).abs();
            if full_cost < avail {
                kept[i] = false;
                avail -= full_cost;
                continue;
            }
        }
        if !c.is_binary && c.abs_d > 1e-12 {
            let max_steps = if c.root_bnd.is_finite() {
                (c.cur_bnd - c.root_bnd).abs().floor()
            } else {
                1e9
            };
            let delta = ((avail - 1e-12) / c.abs_d).floor().min(max_steps);
            if delta >= 1.0 {
                if c.lit_is_lower {
                    c.cur_bnd += delta;
                } else {
                    c.cur_bnd -= delta;
                }
                avail -= c.abs_d * delta;
                if c.root_bnd.is_finite() && (c.cur_bnd - c.root_bnd).abs() <= BOUND_TOL {
                    kept[i] = false;
                }
            }
        }
    }
    kept
}

struct PreparedDualCands {
    lifted_duals: Option<Vec<f64>>,
    active_z: f64,
    cands: Vec<DualProofCand>,
    avail: f64,
}

fn prepare_dual_proof_cands(
    ctx: &DualProofExtractCtx<'_>,
    lp_data: &DualProofLpData<'_>,
    root_bounds: (&[f64], &[f64]),
    node_bounds: (&[f64], &[f64]),
    tightened_cols: &[usize],
    trail: Option<&FbbtTrail>,
) -> Option<PreparedDualCands> {
    let min_margin = 1e-9 * (1.0 + lp_data.cutoff_rhs.abs().max(lp_data.z_node.abs()));
    let first_attempt = collect_dual_proof_cands(
        ctx.reduced,
        lp_data.reduced_costs,
        root_bounds,
        node_bounds,
        tightened_cols,
    );
    let need_lift = match &first_attempt {
        None => true,
        Some((_, cl)) => *cl > 0.0 && (lp_data.z_node - *cl) <= lp_data.cutoff_rhs + min_margin,
    };
    let lifted = if need_lift
        && let Some(tr) = trail
        && let Some((ly, lrc, lz)) = lift_continuous_duals_along_trail(
            ctx,
            lp_data.row_duals,
            lp_data.reduced_costs,
            node_bounds,
            tr,
        )
        && lz > lp_data.cutoff_rhs + min_margin
    {
        Some((ly, lrc, lz))
    } else {
        None
    };

    let (lifted_duals, active_z, cands_opt) = match lifted {
        Some((ly, lrc, lz)) => {
            let c = collect_dual_proof_cands(
                ctx.reduced,
                &lrc,
                root_bounds,
                node_bounds,
                tightened_cols,
            );
            (Some(ly), lz, c)
        }
        None => (None, lp_data.z_node, first_attempt),
    };
    let (cands, cont_loss) = cands_opt?;
    let raw_slack = (active_z - cont_loss) - lp_data.cutoff_rhs;
    if !raw_slack.is_finite() || raw_slack <= min_margin {
        return None;
    }
    let tol = (1e-5 * (1.0 + lp_data.cutoff_rhs.abs().max(active_z.abs()))).min(0.25 * raw_slack);
    let avail = raw_slack - tol;
    (avail.is_finite() && avail > 0.0).then_some(PreparedDualCands {
        lifted_duals,
        active_z,
        cands,
        avail,
    })
}

pub(super) fn extract_dual_proof_clause(
    ctx: &DualProofExtractCtx<'_>,
    lp_data: &DualProofLpData<'_>,
    root_bounds: (&[f64], &[f64]),
    node_bounds: (&[f64], &[f64]),
    trail: Option<&mut FbbtTrail>,
) -> ExtractedCutoffDualProof {
    let (root_lb, root_ub) = root_bounds;
    let (node_lb, node_ub) = node_bounds;
    let n = root_lb.len();
    if ctx.scaled_model.num_cols() != n
        || ctx.scaled_model.num_rows() != lp_data.row_duals.len()
        || lp_data.reduced_costs.len() != n
        || !lp_data.z_node.is_finite()
        || !lp_data.cutoff_rhs.is_finite()
    {
        return ExtractedCutoffDualProof::empty(false);
    }
    let min_margin = 1e-9 * (1.0 + lp_data.cutoff_rhs.abs().max(lp_data.z_node.abs()));
    if lp_data.z_node <= lp_data.cutoff_rhs + min_margin {
        return ExtractedCutoffDualProof::empty(false);
    }

    let tightened_cols: Vec<usize> = (0..n)
        .filter(|&j| node_lb[j] > root_lb[j] || node_ub[j] < root_ub[j])
        .collect();
    crate::work::add((n / 8).max(1) as u64);

    let Some(mut prep) = prepare_dual_proof_cands(
        ctx,
        lp_data,
        root_bounds,
        node_bounds,
        &tightened_cols,
        trail.as_deref(),
    ) else {
        return ExtractedCutoffDualProof::empty(false);
    };

    let mut kept = shrink_and_widen_cands(&mut prep.cands, ctx.activity, prep.avail);
    let kept_cnt = kept.iter().filter(|&&k| k).count();
    let max_pre_uip = if lp_data.allow_uip && trail.is_some() {
        MAX_DUAL_PROOF_WORKING_LEN
    } else {
        lp_data.max_clause_len.max(1)
    };
    if kept_cnt > max_pre_uip {
        return ExtractedCutoffDualProof::empty(false);
    }

    let active_duals = prep.lifted_duals.as_deref().unwrap_or(lp_data.row_duals);
    let cert_ctx = CertBoxCtx {
        scaled_model: ctx.scaled_model,
        row_duals: active_duals,
        z_node: prep.active_z,
        cutoff_rhs: lp_data.cutoff_rhs,
        tightened_cols: &tightened_cols,
        root_bounds,
        node_bounds,
    };
    if !certify_with_restore(&cert_ctx, &prep.cands, &mut kept) {
        return ExtractedCutoffDualProof::empty(true);
    }

    let mut init_clause: Vec<BoundDisjLit> = prep
        .cands
        .iter()
        .zip(&kept)
        .filter_map(|(c, &k)| {
            k.then_some(BoundDisjLit {
                col: c.col as u32,
                is_lower: c.lit_is_lower,
                bound: if c.lit_is_lower {
                    c.cur_bnd + 1.0
                } else {
                    c.cur_bnd - 1.0
                },
            })
        })
        .collect();
    if !simplify_bound_disj(ctx.reduced, root_lb, root_ub, &mut init_clause) {
        return ExtractedCutoffDualProof::empty(false);
    }

    let (final_clause, lbd, bumped, uip_shrunk) = maybe_refine_with_1uip(
        ctx,
        root_bounds,
        node_bounds,
        trail,
        init_clause,
        lp_data.allow_uip,
    );
    if final_clause.len() >= 2 && final_clause.len() > lp_data.max_clause_len {
        return ExtractedCutoffDualProof {
            clause: None,
            lbd: 0,
            bumped: Vec::new(),
            cert_failed: false,
            uip_shrunk,
        };
    }
    ExtractedCutoffDualProof {
        clause: Some(final_clause),
        lbd,
        bumped,
        cert_failed: false,
        uip_shrunk,
    }
}

pub(super) fn dual_proof_cutoff_rhs(
    pb: PrimalBound,
    obj_lattice: Option<ObjLattice>,
    obj_is_integral: bool,
) -> Option<f64> {
    let rhs = match pb {
        PrimalBound::Verified(inc_min) => {
            if let Some(obj_cut) = ObjCutoff::from_incumbent(inc_min, obj_lattice, obj_is_integral)
                && obj_cut.cutoff_rhs < inc_min - 1e-4
            {
                obj_cut.cutoff_rhs
            } else {
                inc_min - 5e-7
            }
        }
        PrimalBound::CutoffOnly(c) => {
            if !c.is_finite() {
                return None;
            }
            c + 1e-6 * (1.0 + c.abs())
        }
    };
    rhs.is_finite().then_some(rhs)
}

pub(super) fn maybe_refine_with_1uip(
    ctx: &DualProofExtractCtx<'_>,
    root_bounds: (&[f64], &[f64]),
    node_bounds: (&[f64], &[f64]),
    trail: Option<&mut FbbtTrail>,
    init_clause: Vec<BoundDisjLit>,
    allow_uip: bool,
) -> (Vec<BoundDisjLit>, u16, Vec<u32>, bool) {
    let init_len = init_clause.len();
    if init_len >= 2
        && allow_uip
        && let Some(tr) = trail
    {
        tr.materialize_levels(ctx.lp, ctx.store);
        let dummy_map = crate::presolve::PresolveMap {
            orig_num_vars: 0,
            reduced_to_orig: Vec::new(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let model = ConflictModel {
            reduced: ctx.reduced,
            map: &dummy_map,
            lp: ctx.lp,
            debug_sol: None,
        };
        if let Some((uip_cl, uip_lbd, uip_bumped)) = resolve_to_1uip(
            &model,
            ctx.store,
            root_bounds,
            node_bounds,
            tr,
            init_clause.clone(),
        ) {
            let uip_fits = uip_cl.len() <= MAX_CONFLICT_CLAUSE_LEN;
            let init_fits = init_len <= MAX_CONFLICT_CLAUSE_LEN;
            if uip_cl.len() < init_len || (uip_fits && !init_fits) || uip_cl.len() == init_len {
                let shrunk = uip_cl.len() < init_len;
                return (uip_cl, uip_lbd, uip_bumped, shrunk);
            }
        }
    }
    let bumped = init_clause.iter().map(|l| l.col).collect();
    let lbd = init_len.min(u16::MAX as usize) as u16;
    (init_clause, lbd, bumped, false)
}

pub(super) struct WorkerCutoffFarkas {
    pub(super) ray: Vec<(usize, f64)>,
    pub(super) node_lb: Vec<f64>,
    pub(super) node_ub: Vec<f64>,
}

pub(super) fn build_worker_cutoff_farkas(
    snap: &RoundSnapshot,
    cut_free_fallback: bool,
    farkas_ray: Option<Vec<(usize, f64)>>,
    node_bounds: (&[f64], &[f64]),
) -> Option<WorkerCutoffFarkas> {
    if cut_free_fallback || !snap.dual_proof_work_allowed() {
        return None;
    }
    farkas_ray.map(|ray| WorkerCutoffFarkas {
        ray,
        node_lb: node_bounds.0.to_vec(),
        node_ub: node_bounds.1.to_vec(),
    })
}

pub(super) fn eval_worker_bound_prune_and_dual_proof(
    tree: (&StaticTreeData, &RoundSnapshot),
    lp_sol: &LpSolution,
    node_safe_min_dual: f64,
    node_bounds: (&[f64], &[f64]),
    trail: &mut FbbtTrail,
    flags: (bool, bool),
    profiler: &mut ComponentProfiler,
) -> (Option<BoundPruneSite>, Option<ExtractedCutoffDualProof>) {
    let (st, snap) = tree;
    let (cutoff_tightened, cut_free_fallback) = flags;
    let site = if lp_sol.status == LpStatus::DualCutoff {
        Some(BoundPruneSite::LpCutoff)
    } else if snap.search.primal_bound.is_some_and(|pb| {
        pb.fathoms_min_dual_with_offset(node_safe_min_dual, snap.search.min_obj_offset)
    }) {
        Some(BoundPruneSite::LpOpt)
    } else {
        None
    };
    if site.is_none() || cut_free_fallback {
        return (site, None);
    }
    let Some(max_clause_len) = snap.policy.dual_proof_max_len else {
        return (site, None);
    };
    let Some(pb) = snap.search.primal_bound else {
        return (site, None);
    };
    let Some(cutoff_rhs) = dual_proof_cutoff_rhs(pb, st.obj_lattice, st.obj_is_integral) else {
        return (site, None);
    };
    let Some(exact_dual) = lp_sol.safe_dual_bound else {
        return (site, None);
    };
    let z_node = exact_dual.to_min(st.orig_sense).value();
    if !z_node.is_finite() || z_node <= cutoff_rhs {
        return (site, None);
    }
    let dp_mark = ProfileMark::start();
    let ctx = DualProofExtractCtx {
        reduced: &st.reduced,
        lp: &snap.model.lp_epoch.lp,
        scaled_model: &snap.model.lp_epoch.model,
        store: &snap.search.conflicts,
        activity: ActivityView {
            max_activity: snap.search.max_activity,
            activity: &snap.search.activity,
        },
    };
    let lp_data = DualProofLpData {
        row_duals: &lp_sol.row_duals,
        reduced_costs: &lp_sol.reduced_costs,
        z_node,
        cutoff_rhs,
        allow_uip: !cutoff_tightened,
        max_clause_len,
    };
    let dp = extract_dual_proof_clause(
        &ctx,
        &lp_data,
        (&snap.model.root_lb, &snap.model.root_ub),
        node_bounds,
        Some(trail),
    );
    profiler.record(ProfileComponent::ConflictAnalysis, dp_mark);
    (site, Some(dp))
}

impl TreeState<'_, '_> {
    pub(super) fn finish_global_fathom(&mut self) {
        self.ctrl.pruned_tree_weight = 1.0;
        self.clear_all_open_nodes();
        self.ctrl.unresolved_nodes.clear();
    }

    #[inline]
    pub(super) fn dual_proof_work_allowed(&self) -> bool {
        dual_proof_work_allowed(
            self.metrics
                .profiler
                .work_units(ProfileComponent::ConflictAnalysis),
            crate::work::current(),
        )
    }

    #[inline]
    pub(super) fn worker_dual_proof_max_len(&self) -> Option<usize> {
        self.dual_proof_work_allowed()
            .then(|| dual_proof_max_clause_len(&self.prop.conflicts))
    }

    pub(super) fn handle_lp_infeasible_after_cutoff(
        &mut self,
        env: &TreeEnv<'_>,
        ray: &[(usize, f64)],
        node_bounds: (&[f64], &[f64]),
    ) -> bool {
        if !self.dual_proof_work_allowed() {
            return false;
        }
        let mark = ProfileMark::start();
        self.metrics.telemetry.search.dual_proof_attempts += 1;
        let dual_proof_dbg = env.debug_sol.filter(|dbg| {
            self.inc
                .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
        });
        let model = ConflictModel {
            reduced: &self.model.reduced,
            map: &self.model.map,
            lp: &self.cuts.lp_epoch.lp,
            debug_sol: dual_proof_dbg,
        };
        let res = learn_farkas_conflict(
            &model,
            ray,
            (&mut self.model.root_lb, &mut self.model.root_ub),
            node_bounds,
            None,
            &mut self.prop.conflict_ws,
            &mut self.prop.conflicts,
        );
        self.metrics
            .profiler
            .record(ProfileComponent::ConflictAnalysis, mark);
        match res {
            FarkasLearnResult::NoClause => false,
            FarkasLearnResult::ClauseAdded => {
                self.mark_root_cutoff_tightened();
                self.metrics.telemetry.search.dual_proof_clauses += 1;
                false
            }
            FarkasLearnResult::UnitFixed => {
                self.mark_root_cutoff_tightened();
                self.metrics.telemetry.search.dual_proof_units += 1;
                self.prop.global_unit_fixings += 1;
                self.refresh_obj_prop_baseline();
                if self.maybe_propagate_global_units() {
                    false
                } else {
                    paranoia_assert_node_not_pruned(
                        dual_proof_dbg.is_some(),
                        "cutoff_farkas_unit_global_fathomed",
                    );
                    self.metrics.telemetry.search.dual_proof_global_fathoms += 1;
                    true
                }
            }
            FarkasLearnResult::GlobalInfeasible => {
                paranoia_assert_node_not_pruned(
                    dual_proof_dbg.is_some(),
                    "cutoff_farkas_global_fathomed",
                );
                self.mark_root_cutoff_tightened();
                self.metrics.telemetry.search.dual_proof_global_fathoms += 1;
                true
            }
        }
    }

    pub(super) fn handle_lp_bound_fathomed(
        &mut self,
        env: &TreeEnv<'_>,
        lp_sol: &LpSolution,
        cutoff_tightened: bool,
    ) -> bool {
        if !self.dual_proof_work_allowed() {
            return false;
        }
        let Some(pb) = self.inc.primal_bound() else {
            return false;
        };
        let Some(cutoff_rhs) = dual_proof_cutoff_rhs(pb, env.obj_lattice, env.obj_is_integral)
        else {
            return false;
        };
        let Some(exact_dual) = lp_sol.safe_dual_bound else {
            return false;
        };
        let z_node = exact_dual.to_min(env.orig_problem.obj_sense).value();
        if !z_node.is_finite() || z_node <= cutoff_rhs {
            return false;
        }

        let mark = ProfileMark::start();
        let (max_activity, activity) = self.prop.conflicts.activity_view();
        let max_clause_len = dual_proof_max_clause_len(&self.prop.conflicts);
        let ctx = DualProofExtractCtx {
            reduced: &self.model.reduced,
            lp: &self.cuts.lp_epoch.lp,
            scaled_model: &self.cuts.lp_epoch.model,
            store: self.prop.conflicts.store(),
            activity: ActivityView {
                max_activity,
                activity,
            },
        };
        let lp_data = DualProofLpData {
            row_duals: &lp_sol.row_duals,
            reduced_costs: &lp_sol.reduced_costs,
            z_node,
            cutoff_rhs,
            allow_uip: !cutoff_tightened,
            max_clause_len,
        };
        let extracted = extract_dual_proof_clause(
            &ctx,
            &lp_data,
            (&self.model.root_lb, &self.model.root_ub),
            (&self.buf.node_lb, &self.buf.node_ub),
            Some(&mut self.prop.fbbt.trail),
        );
        let global_fathomed = self.commit_extracted_dual_proof(env, extracted);
        self.metrics
            .profiler
            .record(ProfileComponent::ConflictAnalysis, mark);
        global_fathomed
    }

    pub(super) fn commit_extracted_dual_proof(
        &mut self,
        env: &TreeEnv<'_>,
        extracted: ExtractedCutoffDualProof,
    ) -> bool {
        self.metrics.telemetry.search.dual_proof_attempts += 1;
        if extracted.cert_failed {
            self.metrics.telemetry.search.dual_proof_cert_failed += 1;
        }
        if extracted.uip_shrunk {
            self.metrics.telemetry.search.dual_proof_uip_shrunk += 1;
        }
        let Some(mut clause) = extracted.clause else {
            return false;
        };
        if !simplify_bound_disj(
            &self.model.reduced,
            &self.model.root_lb,
            &self.model.root_ub,
            &mut clause,
        ) {
            return false;
        }
        let final_len = clause.len();
        if final_len >= 2 {
            let all_bin = clause
                .iter()
                .all(|l| l.to_bin_nogood(&self.model.reduced).is_some());
            let cap = if all_bin {
                dual_proof_max_clause_len(&self.prop.conflicts)
            } else {
                dual_proof_max_gen_len(&self.prop.conflicts)
            };
            if final_len > cap {
                return false;
            }
        }
        let dual_proof_dbg = env.debug_sol.filter(|dbg| {
            self.inc
                .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
        });
        let model = ConflictModel {
            reduced: &self.model.reduced,
            map: &self.model.map,
            lp: &self.cuts.lp_epoch.lp,
            debug_sol: dual_proof_dbg,
        };
        let uip_res = commit_learned_disjunction(
            &model,
            (&mut self.model.root_lb, &mut self.model.root_ub),
            clause,
            extracted.lbd,
            &extracted.bumped,
            &mut self.prop.conflicts,
            "dual_proof_conflict",
        );
        match uip_res {
            UipLearnResult::NoClause => false,
            UipLearnResult::ClauseAdded => {
                self.mark_root_cutoff_tightened();
                self.metrics.telemetry.search.dual_proof_clauses += 1;
                self.metrics.telemetry.search.dual_proof_total_len += final_len as u64;
                false
            }
            UipLearnResult::UnitFixed => {
                self.mark_root_cutoff_tightened();
                self.metrics.telemetry.search.dual_proof_units += 1;
                self.prop.global_unit_fixings += 1;
                self.refresh_obj_prop_baseline();
                if self.maybe_propagate_global_units() {
                    false
                } else {
                    paranoia_assert_node_not_pruned(
                        dual_proof_dbg.is_some(),
                        "dual_proof_unit_global_fathomed",
                    );
                    self.metrics.telemetry.search.dual_proof_global_fathoms += 1;
                    true
                }
            }
            UipLearnResult::GlobalInfeasible => {
                paranoia_assert_node_not_pruned(
                    dual_proof_dbg.is_some(),
                    "dual_proof_global_fathomed",
                );
                self.mark_root_cutoff_tightened();
                self.metrics.telemetry.search.dual_proof_global_fathoms += 1;
                true
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::index::{ColIdx, NodeId};
    use crate::lp::{DualSimplexSolver, LpConfig, LpMethod, LpStatus};
    use crate::paranoia::DebugSolution;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, Variable};
    use crate::search::conflict_trail::apply_node_bounds_trailed;
    use crate::search::fbbt::FbbtWork;
    use crate::search::node::run_serial_node_step;
    use crate::search::root::{RootEnv, RootOutcome, solve_root_with_restarts};
    use crate::search::tree_state::BoundChain;
    use crate::search::types::{
        BoundChange, BranchDir, SearchConfig, SearchNode, SearchProblem, detect_exact_obj_lattice,
        is_objective_integral,
    };
    use crate::search::{LoopControl, TreeEnv, TreeState, run_branch_and_bound};
    use crate::stats::SolveStatus;
    use crate::toggles::{Component, SolverToggles};
    use crate::trace_log::TraceLog;
    use crate::types::PrimalBound;

    fn mk_var(name: &str, vt: VarType, lb: f64, ub: f64, obj: f64) -> Variable {
        Variable {
            name: name.into(),
            var_type: vt,
            lb,
            ub,
            obj,
        }
    }

    fn identity_map(n: usize) -> PresolveMap {
        PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: vec![None; n],
            postsolve_ops: Vec::new(),
        }
    }

    fn mk_cfg(threads: usize) -> SearchConfig {
        let mut toggles = SolverToggles::default();
        toggles.disable(Component::Symmetry);
        toggles.disable(Component::Gmi);
        toggles.disable(Component::Cmir);
        toggles.disable(Component::ZeroHalf);
        toggles.disable(Component::KnapsackCover);
        toggles.disable(Component::CliqueCuts);
        toggles.disable(Component::ImpliedBoundCuts);
        toggles.disable(Component::FlowCover);
        toggles.disable(Component::ObjProp);
        SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads,
            verbosity: crate::search::SearchVerbosity::Quiet,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            role: crate::search::SearchRole::SubMip,
            toggles,
            lp_method: LpMethod::DualSimplex,
            initial_primal_cutoff: None,
            ..SearchConfig::default()
        }
    }

    fn setup_tree<'a, 'b>(
        prob: &'a MipProblem,
        map: &'a PresolveMap,
        cfg: &'a SearchConfig,
        debug_sol: Option<&'a DebugSolution>,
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
            debug_sol,
            budget: Budget::unbounded(),
            obj_is_integral,
            obj_lattice,
        };
        let root_out = solve_root_with_restarts(&root_env, sp, trace, None);
        assert!(matches!(root_out, RootOutcome::Ready(_)));
        let RootOutcome::Ready(ready) = root_out else {
            return None;
        };
        let env = TreeEnv {
            orig_problem: prob,
            config: cfg,
            debug_sol,
            budget: Budget::unbounded(),
            obj_is_integral,
            obj_lattice,
            effective_node_limit: crate::search::NodeLimit::Unlimited,
            num_workers: 1,
        };
        let (st, _, _, _) = TreeState::from_root(*ready, 1, true, trace);
        Some((env, st))
    }

    #[test]
    fn dual_proof_empty_cutoff_clause_proves_optimal_incumbent_not_infeasible() {
        let prob = MipProblem::new(
            "empty_cutoff_opt".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("x0", VarType::Binary, 0.0, 1.0, 1.0),
                mk_var("x1", VarType::Binary, 0.0, 1.0, 1.0),
                mk_var("x2", VarType::Binary, 0.0, 1.0, 1.0),
            ],
            vec![ConstraintRow {
                name: "r0".into(),
                sense: RowSense::Ge,
                lhs: 1.5,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0, 1.0],
            }],
        );
        let map = identity_map(3);
        let cfg = mk_cfg(1);
        let mut trace = TraceLog::default();
        let dbg_equal = DebugSolution::new(vec![1.0, 1.0, 0.0], 1e-6);
        let Some((env, mut st)) = setup_tree(&prob, &map, &cfg, Some(&dbg_equal), &mut trace)
        else {
            return;
        };
        assert!(st.try_accept_incumbent(
            &prob,
            vec![1.0, 1.0, 0.0],
            NodeId(0),
            "test:opt_inc",
            Budget::unbounded(),
        ));
        st.push_open_node(SearchNode {
            id: NodeId(1),
            parent_id: None,
            depth: 1,
            dual_bound: 1.5,
            bound_changes: BoundChain::from_vec(vec![BoundChange {
                col: 0,
                is_lower: true,
                bound: 1.0,
                from_rc_fix: false,
            }]),
            basis: None,
            origin: Some(crate::search::types::PseudocostOrigin {
                var: 0,
                dir: BranchDir::Up,
                parent_lp_obj: 1.5,
                parent_frac: 0.5,
            }),
            branch_origin: crate::search::types::BranchOrigin::Standard,
        });
        st.push_open_node(SearchNode {
            id: NodeId(2),
            parent_id: None,
            depth: 1,
            dual_bound: 1.5,
            bound_changes: BoundChain::from_vec(vec![BoundChange {
                col: 0,
                is_lower: false,
                bound: 0.0,
                from_rc_fix: false,
            }]),
            basis: None,
            origin: Some(crate::search::types::PseudocostOrigin {
                var: 0,
                dir: BranchDir::Down,
                parent_lp_obj: 1.5,
                parent_frac: 0.5,
            }),
            branch_origin: crate::search::types::BranchOrigin::Standard,
        });

        let ctrl = run_serial_node_step(&env, &mut st);
        assert!(matches!(ctrl, LoopControl::Break));
        assert!(st.prop.obj_prop.root_cutoff_tightened);
        assert_eq!(st.metrics.telemetry.search.dual_proof_global_fathoms, 1);
        assert_eq!(st.total_open_nodes(), 0);
        let out = st.finish();
        assert_eq!(out.status, SolveStatus::Optimal);
        assert!((out.primal_bound(&prob).unwrap_or(0.0) - 2.0).abs() < 1e-6);
    }

    fn make_cont_lift_mip() -> MipProblem {
        MipProblem::new(
            "cont_lift_1uip".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("y", VarType::Continuous, 0.0, 10.0, -10.0),
                mk_var("x0", VarType::Binary, 0.0, 1.0, 1.0),
                mk_var("x1", VarType::Binary, 0.0, 1.0, 1.0),
                mk_var("x2", VarType::Binary, 0.0, 1.0, 1.0),
            ],
            vec![
                ConstraintRow {
                    name: "vub".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(0), ColIdx(2)],
                    vals: vec![1.0, -10.0],
                },
                ConstraintRow {
                    name: "imp".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(2), ColIdx(1)],
                    vals: vec![1.0, -1.0],
                },
            ],
        )
    }

    #[test]
    fn dual_proof_continuous_bound_lifting_and_1uip_extract_and_shrink_clause() {
        let prob = make_cont_lift_mip();
        let lp = LpProblem::from_mip(&prob, None, None);
        let mut solver = DualSimplexSolver::new(&lp, true);
        let scaled_model = solver.shared_model();
        let (root_lb, root_ub) = (lp.col_lb.clone(), lp.col_ub.clone());
        let (mut node_lb, mut node_ub) = (root_lb.clone(), root_ub.clone());
        let mut pool = ConflictPool::new(4);
        let mut fbbt = FbbtWork::new(lp.num_rows);
        let changes = vec![BoundChange {
            col: 1,
            is_lower: false,
            bound: 0.0,
            from_rc_fix: false,
        }];
        assert!(apply_node_bounds_trailed(
            &root_lb,
            &root_ub,
            &changes,
            &mut node_lb,
            &mut node_ub,
            &mut fbbt.trail,
        ));
        assert!(fbbt.propagate_trailed(
            &prob,
            &lp,
            &mut node_lb,
            &mut node_ub,
            &changes,
            &mut pool,
        ));
        assert!(node_ub[2] <= BOUND_TOL && node_ub[0] <= BOUND_TOL);

        let sol = solver.solve_with_bounds(&node_lb, &node_ub, None, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!(sol.safe_dual_bound.is_some());
        let Some(exact_dual) = sol.safe_dual_bound else {
            return;
        };
        let z_node = exact_dual.to_min(ObjSense::Minimize).value();
        assert!(z_node > -1e-6);

        let (max_act, act) = pool.activity_view();
        let ctx = DualProofExtractCtx {
            reduced: &prob,
            lp: &lp,
            scaled_model: &scaled_model,
            store: pool.store(),
            activity: ActivityView {
                max_activity: max_act,
                activity: act,
            },
        };
        let lp_data = DualProofLpData {
            row_duals: &sol.row_duals,
            reduced_costs: &sol.reduced_costs,
            z_node,
            cutoff_rhs: -4.0 - 5e-7,
            allow_uip: true,
            max_clause_len: MAX_DUAL_PROOF_CLAUSE_LEN,
        };
        let without_trail = extract_dual_proof_clause(
            &ctx,
            &lp_data,
            (&root_lb, &root_ub),
            (&node_lb, &node_ub),
            None,
        );
        assert!(without_trail.clause.is_none());

        let with_trail = extract_dual_proof_clause(
            &ctx,
            &lp_data,
            (&root_lb, &root_ub),
            (&node_lb, &node_ub),
            Some(&mut fbbt.trail),
        );
        assert!(with_trail.clause.is_some());
        let Some(cl) = with_trail.clause else {
            return;
        };
        assert_eq!(cl.len(), 1);
        assert!(cl[0].is_lower && (cl[0].bound - 1.0).abs() < 1e-9);
        assert!(cl[0].col == 1 || cl[0].col == 2);
    }

    fn make_uip_shrink_mip() -> MipProblem {
        MipProblem::new(
            "uip_shrink_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("x0", VarType::Binary, 0.0, 1.0, 0.0),
                mk_var("x1", VarType::Binary, 0.0, 1.0, 5.0),
                mk_var("x2", VarType::Binary, 0.0, 1.0, 5.0),
                mk_var("x3", VarType::Binary, 0.0, 1.0, 1.0),
            ],
            vec![
                ConstraintRow {
                    name: "r1".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, -1.0],
                },
                ConstraintRow {
                    name: "r2".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(0), ColIdx(2)],
                    vals: vec![1.0, -1.0],
                },
            ],
        )
    }

    #[test]
    fn dual_proof_1uip_resolves_two_propagated_literals_to_single_decision_uip() {
        let prob = make_uip_shrink_mip();
        let lp = LpProblem::from_mip(&prob, None, None);
        let mut solver = DualSimplexSolver::new(&lp, true);
        let scaled_model = solver.shared_model();
        let (root_lb, root_ub) = (lp.col_lb.clone(), lp.col_ub.clone());
        let (mut node_lb, mut node_ub) = (root_lb.clone(), root_ub.clone());
        let mut pool = ConflictPool::new(4);
        let mut fbbt = FbbtWork::new(lp.num_rows);
        let changes = vec![BoundChange {
            col: 0,
            is_lower: true,
            bound: 1.0,
            from_rc_fix: false,
        }];
        assert!(apply_node_bounds_trailed(
            &root_lb,
            &root_ub,
            &changes,
            &mut node_lb,
            &mut node_ub,
            &mut fbbt.trail,
        ));
        assert!(fbbt.propagate_trailed(
            &prob,
            &lp,
            &mut node_lb,
            &mut node_ub,
            &changes,
            &mut pool,
        ));
        assert!(node_lb[1] >= 1.0 - BOUND_TOL && node_lb[2] >= 1.0 - BOUND_TOL);

        let sol = solver.solve_with_bounds(&node_lb, &node_ub, None, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!(sol.safe_dual_bound.is_some());
        let Some(exact_dual) = sol.safe_dual_bound else {
            return;
        };
        let z_node = exact_dual.to_min(ObjSense::Minimize).value();

        let zero_duals = vec![0.0; lp.num_rows];
        let direct_rc = vec![0.0, 5.0, 5.0, 1.0];
        let (max_act, act) = pool.activity_view();
        let ctx = DualProofExtractCtx {
            reduced: &prob,
            lp: &lp,
            scaled_model: &scaled_model,
            store: pool.store(),
            activity: ActivityView {
                max_activity: max_act,
                activity: act,
            },
        };
        let lp_data = DualProofLpData {
            row_duals: &zero_duals,
            reduced_costs: &direct_rc,
            z_node,
            cutoff_rhs: 5.0001,
            allow_uip: true,
            max_clause_len: MAX_DUAL_PROOF_CLAUSE_LEN,
        };
        let out = extract_dual_proof_clause(
            &ctx,
            &lp_data,
            (&root_lb, &root_ub),
            (&node_lb, &node_ub),
            Some(&mut fbbt.trail),
        );
        assert!(out.uip_shrunk);
        assert!(out.clause.is_some());
        let Some(cl) = out.clause else {
            return;
        };
        assert_eq!(cl.len(), 1);
        assert_eq!(cl[0].col, 0);
        assert!(!cl[0].is_lower && cl[0].bound.abs() < 1e-9);
    }

    #[test]
    fn dual_proof_paranoia_preserves_strictly_better_debug_solution_and_ignores_equal() {
        let prob = MipProblem::new(
            "paranoia_better".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("x0", VarType::Binary, 0.0, 1.0, 4.0),
                mk_var("x1", VarType::Binary, 0.0, 1.0, 4.0),
                mk_var("x2", VarType::Binary, 0.0, 1.0, 4.0),
                mk_var("x3", VarType::Binary, 0.0, 1.0, 1.0),
            ],
            vec![ConstraintRow {
                name: "r0".into(),
                sense: RowSense::Ge,
                lhs: 1.5,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 1.0, 1.0, 1.0],
            }],
        );
        let map = identity_map(4);
        let cfg = mk_cfg(1);
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
            block_proj_cert: None,
        };
        let dbg_better = DebugSolution::new(vec![1.0, 0.0, 0.0, 1.0], 1e-6);
        let out = run_branch_and_bound(
            &sp,
            &cfg,
            Some(&dbg_better),
            Budget::unbounded(),
            Vec::new(),
            None,
        );
        assert_eq!(out.status, SolveStatus::Optimal);
        assert!((out.primal_bound(&prob).unwrap_or(0.0) - 5.0).abs() < 1e-6);
        assert!(out.telemetry.search.dual_proof_attempts >= 1);
    }

    #[test]
    fn dual_proof_skips_row_dual_length_mismatch_and_respects_saturation_and_work_caps() {
        assert!(dual_proof_work_allowed(50_000, 99_999));
        assert!(dual_proof_work_allowed(2_500, 100_000));
        assert!(!dual_proof_work_allowed(2_501, 100_000));
        assert!(dual_proof_work_allowed(2_501, 100_040));

        let mut pool = ConflictPool::with_max_clauses(20, 8);
        assert_eq!(dual_proof_max_clause_len(&pool), MAX_DUAL_PROOF_CLAUSE_LEN);
        for i in 0..5u32 {
            assert!(pool.add_clause(vec![(i, true), (i + 10, false)]));
        }
        assert_eq!(dual_proof_max_clause_len(&pool), MAX_DUAL_PROOF_CLAUSE_LEN);
        assert!(pool.add_clause(vec![(5, true), (15, false)]));
        assert_eq!(
            dual_proof_max_clause_len(&pool),
            MAX_DUAL_PROOF_CLAUSE_LEN_SATURATED
        );

        let mut dense_pool = ConflictPool::with_max_clauses(16, 512);
        for a in 0..16u32 {
            for b in (a + 1)..16u32 {
                dense_pool.add_clause(vec![(a, true), (b, true)]);
                if dense_pool.len() == 64 {
                    assert_eq!(
                        dual_proof_max_clause_len(&dense_pool),
                        MAX_DUAL_PROOF_CLAUSE_LEN_SATURATED
                    );
                }
            }
        }
        assert!(dense_pool.len() >= 120);

        let prob = MipProblem::new(
            "mismatch_guard".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("x0", VarType::Binary, 0.0, 1.0, 3.0),
                mk_var("x1", VarType::Binary, 0.0, 1.0, 3.0),
            ],
            vec![ConstraintRow {
                name: "r0".into(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            }],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let solver = DualSimplexSolver::new(&lp, true);
        let scaled_model = solver.shared_model();
        let (max_act, act) = pool.activity_view();
        let ctx = DualProofExtractCtx {
            reduced: &prob,
            lp: &lp,
            scaled_model: &scaled_model,
            store: pool.store(),
            activity: ActivityView {
                max_activity: max_act,
                activity: act,
            },
        };
        let bad_duals = DualProofLpData {
            row_duals: &[],
            reduced_costs: &[3.0, 3.0],
            z_node: 6.0,
            cutoff_rhs: 3.0,
            allow_uip: false,
            max_clause_len: MAX_DUAL_PROOF_CLAUSE_LEN,
        };
        let res = extract_dual_proof_clause(
            &ctx,
            &bad_duals,
            (&[0.0, 0.0], &[1.0, 1.0]),
            (&[1.0, 1.0], &[1.0, 1.0]),
            None,
        );
        assert!(res.clause.is_none());
        assert!(!res.cert_failed);
        assert!(
            dual_proof_cutoff_rhs(PrimalBound::Verified(10.0), None, false)
                .is_some_and(|rhs| (rhs - (10.0 - 5e-7)).abs() < 1e-12)
        );
    }

    fn make_par_dual_proof_mip() -> MipProblem {
        let weights = [
            7.0, 7.0, 6.0, 6.0, 5.0, 5.0, 4.0, 4.0, 3.0, 3.0, 5.0, 4.0, 6.0, 5.0,
        ];
        let profits = [
            -10.0, -10.0, -9.0, -9.0, -7.0, -7.0, -6.0, -6.0, -4.0, -4.0, -7.0, -6.0, -9.0, -7.0,
        ];
        let vars: Vec<Variable> = profits
            .iter()
            .enumerate()
            .map(|(i, &p)| mk_var(&format!("x{i}"), VarType::Binary, 0.0, 1.0, p))
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "cap".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 22.0,
                cols: (0..vars.len()).map(|i| ColIdx(i as u32)).collect(),
                vals: weights.to_vec(),
            },
            ConstraintRow {
                name: "g1".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(12)],
                vals: vec![1.0, 1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "g2".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(3), ColIdx(4), ColIdx(5), ColIdx(13)],
                vals: vec![1.0, 1.0, 1.0, 1.0],
            },
        ];
        MipProblem::new(
            "par_dual_proof".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn dual_proof_parallel_2t_matches_1t_and_is_bit_exact_deterministic() {
        let prob = make_par_dual_proof_mip();
        let map = identity_map(prob.vars.len());
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
            block_proj_cert: None,
        };
        let mk_par_cfg = |threads: usize| {
            let mut c = mk_cfg(threads);
            c.enable_heuristics = true;
            c
        };
        let out_1t = run_branch_and_bound(
            &sp,
            &mk_par_cfg(1),
            None,
            Budget::unbounded(),
            Vec::new(),
            None,
        );
        let out_2a = run_branch_and_bound(
            &sp,
            &mk_par_cfg(2),
            None,
            Budget::unbounded(),
            Vec::new(),
            None,
        );
        let out_2b = run_branch_and_bound(
            &sp,
            &mk_par_cfg(2),
            None,
            Budget::unbounded(),
            Vec::new(),
            None,
        );
        assert_eq!(out_1t.status, SolveStatus::Optimal);
        assert_eq!(out_2a.status, SolveStatus::Optimal);
        assert_eq!(out_2b.status, SolveStatus::Optimal);
        assert!(
            (out_1t.primal_bound(&prob).unwrap_or(0.0) - out_2a.primal_bound(&prob).unwrap_or(0.0))
                .abs()
                < 1e-6
        );
        assert!(out_1t.telemetry.search.dual_proof_attempts >= 1);
        assert!(out_2a.telemetry.search.dual_proof_attempts >= 1);
        assert_eq!(out_2a.nodes, out_2b.nodes);
        assert_eq!(out_2a.lp_iters, out_2b.lp_iters);
        assert_eq!(out_2a.primal_bound(&prob), out_2b.primal_bound(&prob));
        assert_eq!(out_2a.dual_bound, out_2b.dual_bound);
        assert_eq!(
            out_2a.telemetry.search.dual_proof_attempts,
            out_2b.telemetry.search.dual_proof_attempts
        );
        assert_eq!(
            out_2a.telemetry.search.dual_proof_clauses,
            out_2b.telemetry.search.dual_proof_clauses
        );
        assert_eq!(
            out_2a.telemetry.search.dual_proof_units,
            out_2b.telemetry.search.dual_proof_units
        );
    }
}

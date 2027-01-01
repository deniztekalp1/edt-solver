use crate::budget::{Budget, Timer};
use crate::index::NodeId;
use crate::lp::LpProblem;
use crate::problem::{MipProblem, RowSense};
use crate::reformulate::lattice::to_min_val;
use crate::reformulate::rational::Rat128;
use crate::row_activity::{compute_row_activity, implied_var_bounds};
use crate::search::assign_pricing_master::disable_reformulation_components;
use crate::search::heuristics::verify_original_solution;
use crate::search::leaf::paranoia_assert_node_not_pruned;
use crate::search::root::{RootEnv, RootReformOutcome, RootState};
use crate::search::root_lp::finish_root_infeasible;
use crate::search::target_reform_detect::{
    AggregateCert, AggregateCertRow, AuxPairWitness, CommonTargetModel, CrossLinearRow,
    FixedLocalVar, LocalLeRow, MAX_BLOCK_VARS, PairImplication, TargetDir, build_cert_from_rows,
    compute_exact_other_box_min, compute_initial_target_bound, detect_common_target_model_screened,
    fixed_binary_val, is_binary_domain_01, is_integer_col, local_le_to_agg_row,
    match_aux_parent_row, match_forced_sum_row, match_target_row, normalize_row_side_to_int_le,
    normalize_row_to_int_ranged, passes_cheap_screen, row_has_no_dup_cols,
    singleton_row_fixes_binary, singleton_row_forces_strictly_positive,
    target_violates_opposite_bound,
};
use crate::search::target_reform_enum::{
    BlockEnumInput, BlockPattern, EnumLimits, PatternEnumResult, enumerate_all_blocks_patterns,
    enumerate_block_patterns, find_primal_block_patterns,
};
use crate::search::target_reform_search::{ProjectedMaster, ProjectedSearchResult};
use crate::search::types::{ObjLattice, round_min_dual_to_lattice};
use crate::solve::{SolveConfig, solve_mip};
use crate::stats::{HeurCallRecord, HeurOutcome, HeurPhase, TraceEvent};
use crate::toggles::{Component, SolverToggles};
use std::collections::{BTreeMap, BTreeSet};

const TARGET_REFORM_WORK_CAP: u64 = 10_000_000;
const TARGET_REFORM_TIME_CAP_S: f64 = 5.0;
const SEARCH_MAX_VISITS: usize = 250_000;
const REPLAY_MAX_VISITS: usize = 250_000;
const MAX_EXCLUSION_STEPS: usize = 8;
const FBBT_MAX_PASSES: usize = 64;
const LIFT_SUBMIP_WORK_CAP: u64 = 2_000_000;
const LIFT_SUBMIP_TIME_CAP_S: f64 = 3.0;

#[derive(Debug, Clone)]
pub struct CertBlock {
    pub cols: Vec<usize>,
    pub target_row: usize,
    pub agg_rows: Vec<(usize, i8, i64)>,
    pub extra_local_rows: Vec<(usize, i8)>,
    pub fixed_local: Vec<FixedLocalVar>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExcludedTargetStep {
    pub target: i64,
    pub relax_fixed_local: bool,
}

#[derive(Debug, Clone)]
pub struct TargetExclusionCert {
    pub target_col: usize,
    pub dir: TargetDir,
    pub blocks: Vec<CertBlock>,
    pub cross_row_indices: Vec<usize>,
    pub pair_implications: Vec<PairImplication>,
    pub excluded_steps: Vec<ExcludedTargetStep>,
    pub certified_target_bound: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifiedTargetBound {
    Infeasible,
    LowerBound {
        certified_target_bound: i64,
        exact_min_bound: Rat128,
    },
}

#[derive(Debug, Clone)]
pub struct TargetReformOutcome {
    pub detected: bool,
    pub verified_bound: Option<VerifiedTargetBound>,
    pub primal_solution: Option<Vec<f64>>,
}

#[must_use]
pub fn build_target_exclusion_cert(
    model: &CommonTargetModel,
    excluded_steps: Vec<ExcludedTargetStep>,
    certified_target_bound: i64,
) -> TargetExclusionCert {
    TargetExclusionCert {
        target_col: model.target_col,
        dir: model.dir,
        blocks: model
            .blocks
            .iter()
            .map(|b| CertBlock {
                cols: b.cols.clone(),
                target_row: b.target_row,
                agg_rows: b
                    .agg_cert
                    .rows
                    .iter()
                    .map(|r| (r.orig_row, r.le_sign, r.lambda))
                    .collect(),
                extra_local_rows: b
                    .local_le_rows
                    .iter()
                    .map(|r| (r.orig_row, r.sign))
                    .collect(),
                fixed_local: b.fixed_local.clone(),
            })
            .collect(),
        cross_row_indices: model.cross_rows.iter().map(|cr| cr.orig_row).collect(),
        pair_implications: model.pair_implications.clone(),
        excluded_steps,
        certified_target_bound,
    }
}

fn verify_local_le_row(
    prob: &MipProblem,
    orig_row: usize,
    sign: i8,
    col_to_local: &BTreeMap<usize, u8>,
) -> Option<LocalLeRow> {
    let row = prob.rows.get(orig_row)?;
    let bound = match row.sense {
        RowSense::Free => return None,
        RowSense::Le | RowSense::Ge | RowSense::Eq => match sign {
            1 => row.rhs,
            -1 => row.lhs,
            _ => return None,
        },
    };
    bound.is_finite().then_some(())?;
    let (orig_terms, rhs) = normalize_row_side_to_int_le(row, prob.num_vars(), bound, sign)?;
    let mut terms: Vec<(u8, i64)> = orig_terms
        .into_iter()
        .map(|(c, a)| col_to_local.get(&c).map(|&l| (l, a)))
        .collect::<Option<_>>()?;
    terms.sort_unstable_by_key(|&(l, _)| l);
    Some(LocalLeRow {
        orig_row,
        sign,
        terms,
        rhs,
    })
}

fn verify_pair_implications(
    prob: &MipProblem,
    num_blocks: usize,
    col_block: &[Option<(usize, u8)>],
    claimed: &[PairImplication],
) -> Option<Vec<PairImplication>> {
    let num_vars = prob.num_vars();
    claimed
        .iter()
        .map(|imp| {
            (imp.block_u < imp.block_v
                && imp.block_v < num_blocks
                && imp.z_col < num_vars
                && col_block[imp.z_col].is_none())
            .then_some(())?;
            let force_ok = match imp.force_row {
                None => prob.vars[imp.z_col].lb.is_finite() && prob.vars[imp.z_col].lb > 0.0,
                Some(r_idx) => singleton_row_forces_strictly_positive(
                    prob.rows.get(r_idx)?,
                    imp.z_col,
                    num_vars,
                ),
            };
            force_ok.then_some(())?;
            let req_ys =
                match_forced_sum_row(prob, prob.rows.get(imp.sum_row)?, imp.z_col, col_block)?;
            let witness_by_y: BTreeMap<usize, AuxPairWitness> = imp
                .witnesses
                .iter()
                .map(|&w| {
                    (w.y_col < num_vars && col_block[w.y_col].is_none()).then_some((w.y_col, w))
                })
                .collect::<Option<_>>()?;
            let (mut pairs, mut checked) = (
                Vec::with_capacity(req_ys.len()),
                Vec::with_capacity(req_ys.len()),
            );
            for y in req_ys {
                let &w = witness_by_y.get(&y)?;
                let (bu, lu, yu) =
                    match_aux_parent_row(prob, prob.rows.get(w.parent_row_u)?, col_block)?;
                let (bv, lv, yv) =
                    match_aux_parent_row(prob, prob.rows.get(w.parent_row_v)?, col_block)?;
                (bu == imp.block_u
                    && lu == w.local_u
                    && yu.contains(&y)
                    && bv == imp.block_v
                    && lv == w.local_v
                    && yv.contains(&y))
                .then_some(())?;
                pairs.push((lu, lv));
                checked.push(w);
            }
            pairs.sort_unstable();
            pairs.dedup();
            Some(PairImplication {
                allowed_pairs: pairs,
                witnesses: checked,
                ..imp.clone()
            })
        })
        .collect()
}

struct VerifiedBlockData {
    n_w: usize,
    target_row_is_eq: bool,
    agg_cert: AggregateCert,
    all_local_le: Vec<LocalLeRow>,
    fixed_local: Vec<FixedLocalVar>,
}

type VerifiedBlocks = (Vec<Option<(usize, u8)>>, Vec<VerifiedBlockData>);

fn verify_cert_blocks(prob: &MipProblem, cert: &TargetExclusionCert) -> Option<VerifiedBlocks> {
    let num_vars = prob.num_vars();
    let mut col_block = vec![None; num_vars];
    let verified_blocks: Vec<VerifiedBlockData> = cert
        .blocks
        .iter()
        .enumerate()
        .map(|(b_id, cb)| {
            let n_w = cb.cols.len();
            (2..=MAX_BLOCK_VARS).contains(&n_w).then_some(())?;
            let mut col_to_local = BTreeMap::new();
            for (loc, &col) in cb.cols.iter().enumerate() {
                (col < num_vars
                    && col != cert.target_col
                    && col_block[col].is_none()
                    && is_binary_domain_01(&prob.vars[col]))
                .then_some(())?;
                let loc_u8 = u8::try_from(loc).ok()?;
                col_block[col] = Some((b_id, loc_u8));
                col_to_local.insert(col, loc_u8);
            }
            let t_row = prob.rows.get(cb.target_row)?;
            let (matched_cols, is_eq) = row_has_no_dup_cols(t_row, num_vars)
                .then(|| match_target_row(prob, t_row, cert.target_col, cert.dir))
                .flatten()?;
            let mut expected = cb.cols.clone();
            expected.sort_unstable();
            (matched_cols == expected).then_some(())?;
            let cert_rows: Vec<AggregateCertRow> = cb
                .agg_rows
                .iter()
                .map(|&(orig_row, le_sign, lambda)| {
                    local_le_to_agg_row(
                        verify_local_le_row(prob, orig_row, le_sign, &col_to_local)?,
                        cert.dir,
                        lambda,
                    )
                })
                .collect::<Option<_>>()?;
            Some(VerifiedBlockData {
                n_w,
                target_row_is_eq: is_eq,
                agg_cert: build_cert_from_rows(n_w, cert.dir, cert_rows)?,
                all_local_le: cb
                    .extra_local_rows
                    .iter()
                    .map(|&(r, s)| verify_local_le_row(prob, r, s, &col_to_local))
                    .collect::<Option<_>>()?,
                fixed_local: cb.fixed_local.clone(),
            })
        })
        .collect::<Option<_>>()?;
    Some((col_block, verified_blocks))
}

fn verify_excluded_steps(
    prob: &MipProblem,
    cert: &TargetExclusionCert,
    col_block: &[Option<(usize, u8)>],
    verified_blocks: &[VerifiedBlockData],
    mut proven_bound: i64,
    max_visits: usize,
    budget: Budget,
) -> Option<i64> {
    let num_vars = prob.num_vars();
    let verified_cross: Vec<CrossLinearRow> = cert
        .cross_row_indices
        .iter()
        .map(|&r_idx| {
            let (orig_terms, lhs, rhs) =
                normalize_row_to_int_ranged(prob.rows.get(r_idx)?, num_vars)?;
            let mut touched = BTreeSet::new();
            let mut terms: Vec<(usize, u8, i64)> = orig_terms
                .into_iter()
                .map(|(col, a)| {
                    let (b, l) = col_block[col]?;
                    touched.insert(b);
                    Some((b, l, a))
                })
                .collect::<Option<_>>()?;
            (touched.len() >= 2).then(|| {
                terms.sort_unstable_by_key(|&(b, l, _)| (b, l));
                CrossLinearRow {
                    orig_row: r_idx,
                    terms,
                    lhs,
                    rhs,
                }
            })
        })
        .collect::<Option<_>>()?;
    let verified_pairs = verify_pair_implications(
        prob,
        verified_blocks.len(),
        col_block,
        &cert.pair_implications,
    )?;
    let limits = EnumLimits::default();
    for step in &cert.excluded_steps {
        let fixed_ok = step.relax_fixed_local
            || cert.blocks.iter().zip(verified_blocks).all(|(cb, vb)| {
                vb.fixed_local.iter().all(|fv| {
                    fv.val <= 1
                        && cb.cols.get(usize::from(fv.local_idx)).is_some_and(|&col| {
                            match fv.witness_row {
                                None => fixed_binary_val(&prob.vars[col]) == Some(fv.val),
                                Some(r) => prob.rows.get(r).is_some_and(|row| {
                                    singleton_row_fixes_binary(row, col, num_vars) == Some(fv.val)
                                }),
                            }
                        })
                })
            });
        (step.target == proven_bound
            && fixed_ok
            && verified_blocks
                .iter()
                .all(|vb| vb.target_row_is_eq || vb.agg_cert.bound == step.target))
        .then_some(())?;
        let block_patterns: Vec<Vec<BlockPattern>> = verified_blocks
            .iter()
            .map(|vb| {
                match enumerate_block_patterns(
                    BlockEnumInput {
                        n_w: vb.n_w,
                        cert: &vb.agg_cert,
                        all_local_le: &vb.all_local_le,
                        fixed_local: &vb.fixed_local,
                    },
                    step.target,
                    !step.relax_fixed_local,
                    limits,
                    budget,
                ) {
                    PatternEnumResult::Complete(p) => Some(p),
                    PatternEnumResult::Incomplete => None,
                }
            })
            .collect::<Option<_>>()?;
        if block_patterns.iter().all(|p| !p.is_empty())
            && !matches!(
                ProjectedMaster::build(&block_patterns, &verified_cross, &verified_pairs)
                    .solve(max_visits, budget),
                ProjectedSearchResult::Infeasible { .. }
            )
        {
            return None;
        }
        proven_bound = match cert.dir {
            TargetDir::MaxTarget => proven_bound.checked_sub(1)?,
            TargetDir::MinTarget => proven_bound.checked_add(1)?,
        };
    }
    Some(proven_bound)
}

#[must_use]
pub fn verify_target_exclusion_certificate(
    prob: &MipProblem,
    cert: &TargetExclusionCert,
    max_visits: usize,
    budget: Budget,
) -> Option<VerifiedTargetBound> {
    let target_var = (cert.blocks.len() >= 2)
        .then(|| prob.vars.get(cert.target_col))
        .flatten()?;
    is_integer_col(target_var).then_some(())?;
    let target_obj_min = Rat128::from_f64_exact(to_min_val(prob.obj_sense, target_var.obj))?;
    match cert.dir {
        TargetDir::MaxTarget => target_obj_min.is_negative(),
        TargetDir::MinTarget => target_obj_min.is_positive(),
    }
    .then_some(())?;
    let obj_offset_min = Rat128::from_f64_exact(to_min_val(prob.obj_sense, prob.obj_offset))?;
    let other_box_min = compute_exact_other_box_min(prob, cert.target_col)?;
    let (col_block, verified_blocks) = verify_cert_blocks(prob, cert)?;
    let (tlb, tub) = (
        Rat128::from_f64_exact(target_var.lb).and_then(Rat128::ceil_i64),
        Rat128::from_f64_exact(target_var.ub).and_then(Rat128::floor_i64),
    );
    let mut proven_bound = compute_initial_target_bound(
        cert.dir,
        verified_blocks.iter().map(|vb| vb.agg_cert.bound),
        tlb,
        tub,
    )?;
    if !cert.excluded_steps.is_empty() {
        proven_bound = verify_excluded_steps(
            prob,
            cert,
            &col_block,
            &verified_blocks,
            proven_bound,
            max_visits,
            budget,
        )?;
    }
    (proven_bound == cert.certified_target_bound).then_some(())?;
    if target_violates_opposite_bound(cert.dir, proven_bound, tlb, tub) {
        return Some(VerifiedTargetBound::Infeasible);
    }
    Some(VerifiedTargetBound::LowerBound {
        certified_target_bound: proven_bound,
        exact_min_bound: obj_offset_min
            .checked_add(target_obj_min.checked_mul_i64(proven_bound)?)?
            .checked_add(other_box_min)?,
    })
}

enum ExclusionTrial {
    Infeasible { relax_fixed_local: bool },
    Feasible(Vec<BlockPattern>),
    Stop,
}

fn try_exclude_target(
    model: &CommonTargetModel,
    target: i64,
    limits: EnumLimits,
    budget: Budget,
) -> ExclusionTrial {
    if model
        .blocks
        .iter()
        .any(|b| !b.target_row_is_eq && b.agg_cert.bound != target)
    {
        return ExclusionTrial::Stop;
    }
    let any_fixed = model.blocks.iter().any(|b| !b.fixed_local.is_empty());
    let run_mode = |apply_fixed: bool| -> Option<ExclusionTrial> {
        let pats =
            enumerate_all_blocks_patterns(&model.blocks, target, apply_fixed, limits, budget)?;
        if pats.iter().any(Vec::is_empty) {
            return Some(ExclusionTrial::Infeasible {
                relax_fixed_local: !apply_fixed,
            });
        }
        Some(
            match ProjectedMaster::build(&pats, &model.cross_rows, &model.pair_implications)
                .solve(SEARCH_MAX_VISITS, budget)
            {
                ProjectedSearchResult::Infeasible { .. } => ExclusionTrial::Infeasible {
                    relax_fixed_local: !apply_fixed,
                },
                ProjectedSearchResult::Feasible(assign) => ExclusionTrial::Feasible(
                    assign
                        .iter()
                        .enumerate()
                        .map(|(b, &p)| pats[b][p])
                        .collect(),
                ),
                ProjectedSearchResult::LimitReached { .. } => ExclusionTrial::Stop,
            },
        )
    };
    if any_fixed {
        match run_mode(false) {
            None => return ExclusionTrial::Stop,
            Some(res @ ExclusionTrial::Infeasible { .. }) => return res,
            Some(ExclusionTrial::Feasible(_) | ExclusionTrial::Stop) => {}
        }
    }
    run_mode(any_fixed).unwrap_or(ExclusionTrial::Stop)
}

fn run_fast_fbbt_fixpoint(prob: &mut MipProblem, budget: Budget) -> bool {
    let (mut lb, mut ub): (Vec<f64>, Vec<f64>) = prob.vars.iter().map(|v| (v.lb, v.ub)).unzip();
    let (mut cols_buf, mut work_acc) = (Vec::new(), 0_u64);
    let flush = |acc: &mut u64| {
        if *acc > 0 {
            crate::work::add(*acc);
            *acc = 0;
        }
    };
    for _ in 0..FBBT_MAX_PASSES {
        if budget.is_stopped() {
            break;
        }
        let mut changed = false;
        for row in prob
            .rows
            .iter()
            .filter(|r| r.sense != RowSense::Free && !r.cols.is_empty())
        {
            work_acc += row.cols.len() as u64;
            let lhs = if row.sense == RowSense::Le && !row.lhs.is_finite() {
                f64::NEG_INFINITY
            } else {
                row.lhs
            };
            let rhs = if row.sense == RowSense::Ge && !row.rhs.is_finite() {
                f64::INFINITY
            } else {
                row.rhs
            };
            cols_buf.clear();
            cols_buf.extend(row.cols.iter().map(|c| c.as_usize()));
            let act = compute_row_activity(&cols_buf, &row.vals, &lb, &ub);
            if (rhs.is_finite() && act.inf_min == 0 && act.fin_min > rhs + 1e-6)
                || (lhs.is_finite() && act.inf_max == 0 && act.fin_max < lhs - 1e-6)
            {
                flush(&mut work_acc);
                return false;
            }
            if (rhs.is_finite() && act.inf_min <= 1) || (lhs.is_finite() && act.inf_max <= 1) {
                for (&j, &a) in cols_buf.iter().zip(&row.vals) {
                    if a != 0.0
                        && let Some((nl, nu)) = implied_var_bounds(
                            prob.vars[j].var_type,
                            act,
                            lhs,
                            rhs,
                            a,
                            lb[j],
                            ub[j],
                        )
                    {
                        (lb[j], ub[j], changed) = (nl, nu, true);
                        if lb[j] > ub[j] + 1e-6 {
                            flush(&mut work_acc);
                            return false;
                        }
                    }
                }
            }
            if work_acc >= 4096 {
                flush(&mut work_acc);
            }
        }
        if !changed {
            break;
        }
    }
    flush(&mut work_acc);
    for (j, var) in prob.vars.iter_mut().enumerate() {
        if lb[j] > ub[j] + 1e-6 {
            return false;
        }
        let mid = f64::midpoint(lb[j], ub[j]);
        (var.lb, var.ub) = if lb[j] > ub[j] {
            (mid, mid)
        } else {
            (lb[j], ub[j])
        };
    }
    true
}

fn lift_block_assignment_to_original(
    prob: &MipProblem,
    model: &CommonTargetModel,
    target: i64,
    chosen_masks: &[BlockPattern],
    toggles: &SolverToggles,
    seed: u64,
    budget: Budget,
) -> Option<Vec<f64>> {
    (chosen_masks.len() == model.blocks.len() && !budget.is_stopped()).then_some(())?;
    let mut residual = prob.clone();
    let fix = |res: &mut MipProblem, col: usize, v: f64| -> Option<()> {
        (v >= res.vars[col].lb - 1e-9 && v <= res.vars[col].ub + 1e-9).then(|| {
            res.vars[col].lb = v;
            res.vars[col].ub = v;
        })
    };
    fix(&mut residual, model.target_col, target as f64)?;
    for (blk, &pat) in model.blocks.iter().zip(chosen_masks) {
        for (loc, &col) in blk.cols.iter().enumerate() {
            fix(&mut residual, col, f64::from(((pat.mask >> loc) & 1) as u8))?;
        }
    }
    run_fast_fbbt_fixpoint(&mut residual, budget).then_some(())?;
    let cand: Vec<f64> = residual
        .vars
        .iter()
        .map(|var| {
            let is_int = is_integer_col(var);
            if (var.ub - var.lb).abs() <= 1e-9 {
                if is_int { var.lb.round() } else { var.lb }
            } else if var.lb <= 0.0 && 0.0 <= var.ub {
                0.0
            } else if var.lb.is_finite() {
                if is_int { var.lb.ceil() } else { var.lb }
            } else if var.ub.is_finite() {
                if is_int { var.ub.floor() } else { var.ub }
            } else {
                0.0
            }
        })
        .collect();
    if verify_original_solution(prob, &cand).is_some() {
        return Some(cand);
    }
    let rem_s = budget.remaining_secs();
    let rem_work = budget
        .work_limit()
        .map_or(Some(LIFT_SUBMIP_WORK_CAP), |lim| {
            let r = lim.saturating_sub(crate::work::current());
            (r > 0).then_some(r.min(LIFT_SUBMIP_WORK_CAP))
        })?;
    (!budget.is_stopped() && (budget.is_deterministic() || rem_s > 0.05)).then_some(())?;
    let mut child_toggles = toggles.without_tree_cuts();
    disable_reformulation_components(&mut child_toggles);
    let out = solve_mip(
        &residual,
        &SolveConfig {
            time_limit_s: if budget.is_deterministic() {
                60.0
            } else {
                rem_s.min(LIFT_SUBMIP_TIME_CAP_S)
            },
            threads: 1,
            seed: seed.wrapping_add(0x517C_C1B7),
            deterministic: budget.is_deterministic(),
            work_limit: Some(rem_work),
            toggles: child_toggles,
            ..SolveConfig::default()
        },
    );
    crate::work::add(out.stats.work_units);
    let sol = out.solution?;
    verify_original_solution(prob, &sol.values)?;
    Some(sol.values)
}

fn run_target_reform_screened(
    prob: &MipProblem,
    toggles: &SolverToggles,
    enable_primal: bool,
    seed: u64,
    budget: Budget,
) -> TargetReformOutcome {
    let Some(model) = detect_common_target_model_screened(prob) else {
        return TargetReformOutcome {
            detected: false,
            verified_bound: None,
            primal_solution: None,
        };
    };
    let (limits, mut active_steps, mut cur_bound, mut feasible_hint) = (
        EnumLimits::default(),
        Vec::new(),
        model.initial_target_bound,
        None,
    );
    for _ in 0..MAX_EXCLUSION_STEPS {
        if budget.is_stopped()
            || target_violates_opposite_bound(
                model.dir,
                cur_bound,
                model.target_lb_int,
                model.target_ub_int,
            )
        {
            break;
        }
        match try_exclude_target(&model, cur_bound, limits, budget) {
            ExclusionTrial::Infeasible { relax_fixed_local } => {
                active_steps.push(ExcludedTargetStep {
                    target: cur_bound,
                    relax_fixed_local,
                });
                let Some(next_b) = (match model.dir {
                    TargetDir::MaxTarget => cur_bound.checked_sub(1),
                    TargetDir::MinTarget => cur_bound.checked_add(1),
                }) else {
                    break;
                };
                cur_bound = next_b;
            }
            ExclusionTrial::Feasible(masks) => {
                feasible_hint = Some((cur_bound, masks));
                break;
            }
            ExclusionTrial::Stop => break,
        }
    }
    let (mut verified_bound, mut active_bound) = (None, cur_bound);
    loop {
        let cert = build_target_exclusion_cert(&model, active_steps.clone(), active_bound);
        if let Some(vb) =
            verify_target_exclusion_certificate(prob, &cert, REPLAY_MAX_VISITS, budget)
        {
            verified_bound = Some(vb);
            break;
        }
        let Some(last) = active_steps.pop() else {
            break;
        };
        active_bound = last.target;
    }
    let primal_solution = (enable_primal
        && !matches!(verified_bound, Some(VerifiedTargetBound::Infeasible))
        && !budget.is_stopped())
    .then(|| {
        feasible_hint
            .as_ref()
            .and_then(|(ht, masks)| {
                (*ht == active_bound).then(|| {
                    lift_block_assignment_to_original(
                        prob, &model, *ht, masks, toggles, seed, budget,
                    )
                })?
            })
            .or_else(|| {
                (!target_violates_opposite_bound(
                    model.dir,
                    active_bound,
                    model.target_lb_int,
                    model.target_ub_int,
                ))
                .then(|| {
                    let masks = find_primal_block_patterns(&model, active_bound, seed, budget)?;
                    lift_block_assignment_to_original(
                        prob,
                        &model,
                        active_bound,
                        &masks,
                        toggles,
                        seed,
                        budget,
                    )
                })
                .flatten()
            })
    })
    .flatten();
    TargetReformOutcome {
        detected: true,
        verified_bound,
        primal_solution,
    }
}

#[must_use]
pub fn run_target_reform_standalone(
    prob: &MipProblem,
    toggles: &SolverToggles,
    enable_primal: bool,
    seed: u64,
    budget: Budget,
) -> TargetReformOutcome {
    if budget.is_stopped() || !passes_cheap_screen(prob) {
        return TargetReformOutcome {
            detected: false,
            verified_bound: None,
            primal_solution: None,
        };
    }
    run_target_reform_screened(prob, toggles, enable_primal, seed, budget)
}

pub(super) fn lift_exact_bound_to_min_f64(
    exact_min: Rat128,
    ceil_lattice: Option<ObjLattice>,
    round_lattice: Option<ObjLattice>,
    lattice_enabled: bool,
) -> f64 {
    let lifted = if lattice_enabled {
        ceil_lattice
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
        round_min_dual_to_lattice(lifted.to_f64_down(), round_lattice)
    } else {
        lifted.to_f64_down()
    }
}

pub(super) fn record_certified_root_dual(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    cert_min: f64,
    ctx: &str,
) -> bool {
    if !cert_min.is_finite() {
        return false;
    }
    st.dual.min_dual = st.dual.min_dual.max(cert_min);
    st.dual.certified_min_dual = Some(
        st.dual
            .certified_min_dual
            .map_or(cert_min, |p| p.max(cert_min)),
    );
    if let Some(dbg) = st.debug_sol.as_ref()
        && st
            .inc
            .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
    {
        dbg.check_min_dual(env.orig_problem, cert_min, ctx);
    }
    true
}

pub(super) fn finish_pre_lp_reform_call(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lean_lp: &LpProblem,
    phase: HeurPhase,
    component: Component,
    timing: (u64, Timer, Option<f64>),
    outcome_flags: (bool, bool),
) -> RootReformOutcome {
    let (work_before, t0, primal_before) = timing;
    let (proven_infeas, improved) = outcome_flags;
    let (dt, work_used) = (
        t0.elapsed_s(),
        crate::work::current().saturating_sub(work_before),
    );
    st.metrics.heuristics_s += dt;
    st.metrics.telemetry.record_heur_call(
        HeurCallRecord {
            termination: None,
            phase,
            component: component.as_str().to_string(),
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
        return RootReformOutcome::Finished(finish_root_infeasible(st, 0));
    }
    if st.is_certified_root_optimal() {
        if let (Some(inc_min), Some(cert_dual)) =
            (st.inc.verified_min_obj(), st.dual.certified_min_dual)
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
        return RootReformOutcome::Finished(st.finish_root_bound_closed(lean_lp, env.budget, true));
    }
    RootReformOutcome::Continue
}

pub(super) fn check_paranoia_infeasible(env: &RootEnv<'_>, st: &RootState<'_, '_>, ctx: &str) {
    if let Some(dbg) = st.debug_sol.as_ref()
        && st
            .inc
            .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
    {
        paranoia_assert_node_not_pruned(true, ctx);
    }
}

fn apply_verified_target_bound(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    bound: Option<VerifiedTargetBound>,
) -> bool {
    match bound {
        Some(VerifiedTargetBound::Infeasible) => {
            check_paranoia_infeasible(env, st, "target_reform_infeasible");
            true
        }
        Some(VerifiedTargetBound::LowerBound {
            exact_min_bound, ..
        }) => {
            let cert_min = lift_exact_bound_to_min_f64(
                exact_min_bound,
                st.dual.obj_lattice,
                st.dual.obj_lattice,
                env.config.toggles.is_enabled(Component::Lattice),
            );
            record_certified_root_dual(env, st, cert_min, "target_reform_certified_dual");
            false
        }
        None => false,
    }
}

pub(super) fn run_pre_lp_target_reform(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lean_lp: &LpProblem,
) -> RootReformOutcome {
    if !env.config.toggles.is_enabled(Component::TargetReform)
        || !env.config.allows_submip()
        || env.budget.is_stopped()
        || !passes_cheap_screen(env.orig_problem)
    {
        return RootReformOutcome::Continue;
    }
    let timing = (crate::work::current(), Timer::start(), st.inc.orig_obj());
    let sub_budget = env.budget.sub_budget_with_work(
        env.budget.remaining_secs().min(TARGET_REFORM_TIME_CAP_S),
        TARGET_REFORM_WORK_CAP,
    );
    let outcome = run_target_reform_screened(
        env.orig_problem,
        &env.config.toggles,
        env.config.enable_heuristics,
        env.config.seed,
        sub_budget,
    );
    if !outcome.detected {
        return RootReformOutcome::Continue;
    }
    let proven_infeas = apply_verified_target_bound(env, st, outcome.verified_bound);
    let improved = outcome.primal_solution.is_some_and(|s| {
        st.inc
            .try_accept_obj(
                env.orig_problem,
                s,
                NodeId(0),
                "root_pre_lp:target_reform",
                env.budget,
                st.trace,
            )
            .is_some()
    });
    finish_pre_lp_reform_call(
        env,
        st,
        lean_lp,
        HeurPhase::RootPreCut,
        Component::TargetReform,
        timing,
        (proven_infeas, improved),
    )
}

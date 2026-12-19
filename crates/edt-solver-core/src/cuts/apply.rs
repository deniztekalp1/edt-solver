use crate::budget::Budget;
use crate::cuts::manage::AppliedRound;
use crate::cuts::parallel_sep::separate_cut_pool_dispatch;
use crate::cuts::pool::{RootCutPrecomp, select_fair_orthogonal_indices};
use crate::cuts::root_loop::{CutLoopProfileCtx, RoundCutLimits, RoundTarget};
use crate::cuts::store::{CutId, GlobalCut};
use crate::cuts::{Cut, CutEnv, CutScope, RootCutCache};
use crate::index::ColIdx;
use crate::lp::LpProblem;
use crate::toggles::Component;

pub(crate) fn compute_cut_score(cut: &Cut, obj: &[f64], obj_norm: f64, max_cut_nnz: usize) -> f64 {
    let nnz = cut.cols.len() as f64;
    let denom_nnz = max_cut_nnz.max(1) as f64;
    let density = (nnz / denom_nnz).clamp(0.0, 1.0);
    let sparsity_mult = 1.0 - 0.15 * density;

    let obj_parallel = if obj_norm > 1e-12 && cut.norm > 1e-12 {
        let mut dot = 0.0_f64;
        for (&c, &v) in cut.cols.iter().zip(cut.vals.iter()) {
            dot += obj[c] * v;
        }
        (dot.abs() / (obj_norm * cut.norm)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let obj_mult = 1.0 + 0.25 * obj_parallel;

    cut.efficacy * sparsity_mult * obj_mult
}

pub(super) fn active_cut_scope(use_cutoff_scope: bool, cur_inc_min_obj: Option<f64>) -> CutScope {
    if use_cutoff_scope && let Some(cutoff_min_obj) = cur_inc_min_obj {
        CutScope::CutoffDependent { cutoff_min_obj }
    } else {
        CutScope::Global
    }
}

pub(super) fn sync_existing_lp_cuts(
    lp: &LpProblem,
    cache: &mut RootCutCache,
    orig_num_rows: usize,
    scope: CutScope,
    pool_enabled: bool,
) {
    let cur_cuts = lp.num_rows.saturating_sub(orig_num_rows);
    if cache.active.orig_num_rows == orig_num_rows && cache.active.row_cuts.len() == cur_cuts {
        return;
    }
    cache.active.orig_num_rows = orig_num_rows;
    if cache.active.row_cuts.len() > cur_cuts {
        for id in cache.active.truncate_to_lp_rows(lp.num_rows) {
            cache.pool.retire_from_lp(id, false);
        }
    }
    for r in (orig_num_rows + cache.active.row_cuts.len())..lp.num_rows {
        if let Some(id) = cache
            .pool
            .insert_lp_row(lp, r, "prior", scope, pool_enabled)
        {
            cache.active.push(id);
        }
    }
}

fn verify_cut_paranoia(env: &CutEnv<'_>, cut: &Cut, label: &str) {
    if let Some(dbg) = env.debug_sol {
        let orig_cols: Vec<ColIdx> = cut
            .cols
            .iter()
            .map(|&c| ColIdx(env.map.reduced_to_orig[c] as u32))
            .collect();
        dbg.check_le_cut(&orig_cols, &cut.vals, cut.rhs, label);
    }
}

pub(super) fn verify_cuts_paranoia(env: &CutEnv<'_>, cuts: &[Cut], label: &str) {
    if env.debug_sol.is_some() {
        for cut in cuts {
            verify_cut_paranoia(env, cut, label);
        }
    }
}

fn verify_selected_cuts_paranoia(env: &CutEnv<'_>, selected: &[(Option<CutId>, Cut)], label: &str) {
    if env.debug_sol.is_some() {
        for (_, cut) in selected {
            verify_cut_paranoia(env, cut, label);
        }
    }
}

enum SelectedCutSource {
    Pooled(CutId),
    Fresh(Cut),
}

fn apply_selected_cuts(
    env: &CutEnv<'_>,
    target: &mut RoundTarget<'_>,
    selected: Vec<(Option<CutId>, Cut)>,
    scope: CutScope,
    pool_enabled: bool,
) -> AppliedRound {
    let first_new_row = target.lp.num_rows;
    let empty = AppliedRound {
        added: 0,
        first_new_row,
        mean_efficacy: 0.0,
        row_efficacies: Vec::new(),
        families: Vec::new(),
        row_families: Vec::new(),
    };
    verify_selected_cuts_paranoia(env, &selected, "root_cut_plane");

    let prev_infeas = target.lp.trivially_infeasible;
    let mut row_families = Vec::with_capacity(selected.len());
    let mut row_efficacies = Vec::with_capacity(selected.len());
    let mut batch = Vec::with_capacity(selected.len());
    let mut kept_sources: Vec<SelectedCutSource> = Vec::with_capacity(selected.len());
    for (pool_id_opt, cut) in selected {
        if !cut.vals.iter().any(|v| v.abs() > 1e-15) {
            continue;
        }
        row_families.push(cut.family);
        row_efficacies.push(cut.efficacy);
        let source = match pool_id_opt {
            Some(id) => SelectedCutSource::Pooled(id),
            None => SelectedCutSource::Fresh(cut.clone()),
        };
        kept_sources.push(source);
        batch.push((cut.cols, cut.vals, f64::NEG_INFINITY, cut.rhs));
    }
    let added = target.lp.add_rows_batch(&batch);
    if added == 0 {
        if !prev_infeas && target.lp.trivially_infeasible {
            let fam = row_families.first().copied().unwrap_or("root_cut");
            return AppliedRound {
                added: 1,
                first_new_row,
                mean_efficacy: 1.0,
                row_efficacies: vec![1.0],
                families: vec![(fam, 1)],
                row_families: Vec::new(),
            };
        }
        return empty;
    }

    for (k, source) in kept_sources.into_iter().take(added).enumerate() {
        let lp_row = first_new_row + k;
        let id = match source {
            SelectedCutSource::Pooled(existing_id) => {
                target.cache.pool.mark_in_lp(existing_id, lp_row, true);
                existing_id
            }
            SelectedCutSource::Fresh(cut) => {
                let Some(gcut) = GlobalCut::try_certify(cut, scope) else {
                    continue;
                };
                target.cache.pool.insert_in_lp(gcut, lp_row, pool_enabled)
            }
        };
        target.cache.active.push(id);
    }
    row_families.truncate(added);
    row_efficacies.truncate(added);
    let mean_efficacy = row_efficacies.iter().sum::<f64>() / (added as f64);
    let mut fam_counts: Vec<(&'static str, usize)> = Vec::new();
    for &fam in &row_families {
        if let Some((_, cnt)) = fam_counts.iter_mut().find(|(f, _)| *f == fam) {
            *cnt += 1;
        } else {
            fam_counts.push((fam, 1));
        }
    }
    target.basis.extend_for_new_rows(target.lp.num_cols, added);
    AppliedRound {
        added,
        first_new_row,
        mean_efficacy,
        row_efficacies,
        families: fam_counts,
        row_families,
    }
}

pub(super) fn separate_and_apply_round(
    env: &CutEnv<'_>,
    pre: &mut RootCutPrecomp,
    target: &mut RoundTarget<'_>,
    cur_primal: &[f64],
    limits: RoundCutLimits,
    round_budget: &Budget,
    pctx: &mut CutLoopProfileCtx<'_, '_, '_>,
) -> AppliedRound {
    let empty = AppliedRound {
        added: 0,
        first_new_row: target.lp.num_rows,
        mean_efficacy: 0.0,
        row_efficacies: Vec::new(),
        families: Vec::new(),
        row_families: Vec::new(),
    };
    let pool_enabled = env.cut_cfg.toggles.is_enabled(Component::CutPool);
    let scope = active_cut_scope(pctx.use_cutoff_scope, pctx.cur_inc_min_obj);

    let mut candidates = separate_cut_pool_dispatch(
        env,
        pre,
        target.lp,
        target.basis,
        cur_primal,
        round_budget,
        pctx.telemetry,
    );
    let mut cand_pool_id: Vec<Option<CutId>> = vec![None; candidates.len()];
    if pool_enabled {
        let pooled =
            target
                .cache
                .pool
                .separate(cur_primal, pctx.cur_inc_min_obj, limits.max_per_round * 2);
        for (id, cut) in pooled {
            candidates.push(cut);
            cand_pool_id.push(Some(id));
        }
    }
    if candidates.is_empty() {
        return empty;
    }

    let scores: Vec<f64> = candidates
        .iter()
        .map(|cut| compute_cut_score(cut, &target.lp.obj, pre.obj_norm, pre.max_cut_nnz))
        .collect();
    let remaining_slots =
        (pre.orig_num_rows + limits.max_active).saturating_sub(target.lp.num_rows);
    let budget = limits.max_per_round.min(remaining_slots);
    if budget == 0 {
        return empty;
    }

    let (selected_idx, selected_mask) =
        select_fair_orthogonal_indices(&candidates, &scores, budget, &mut pre.cos_work);
    if let Some(shadow) = pctx.shadow.as_deref_mut() {
        shadow.record_unselected(&candidates, &selected_mask);
    }
    crate::work::add((candidates.len() * 8 + selected_idx.len() * 16) as u64);
    let applied = if selected_idx.is_empty() {
        empty
    } else {
        let selected: Vec<(Option<CutId>, Cut)> = selected_idx
            .iter()
            .map(|&i| (cand_pool_id[i], candidates[i].clone()))
            .collect();
        apply_selected_cuts(env, target, selected, scope, pool_enabled)
    };
    if pool_enabled {
        for (i, cut) in candidates.iter().enumerate() {
            if !selected_mask[i]
                && cand_pool_id[i].is_none()
                && let Some(gcut) = GlobalCut::try_certify(cut.clone(), scope)
            {
                let _ = target.cache.pool.insert(gcut);
            }
        }
    }
    applied
}

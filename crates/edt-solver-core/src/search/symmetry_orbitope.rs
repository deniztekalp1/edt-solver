use crate::index::NodeId;
use crate::lp::LpProblem;
use crate::paranoia::DebugSolution;
use crate::presolve::{PresolveMap, PresolveStatus, presolve_mip_with_options};
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::root::{RootEnv, RootState};
use crate::search::root_lp::finish_root_infeasible;
use crate::search::root_rc::apply_root_restart_model;
use crate::search::symmetry::{SymmetryData, detect_and_apply_root_symmetry};
use crate::search::symmetry_model::{BlockFamily, SymmetryModel, canon_f64_bits};
use crate::search::symmetry_remap::{remap_lex_block_families, remap_lex_pairs};
use crate::search::types::{BoundChange, SearchOutput};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn order_block_binary_rows(
    model: &SymmetryModel,
    full_blocks: &[Vec<u32>],
    bin_positions: &[usize],
) -> (Vec<usize>, usize) {
    let m = full_blocks.len();
    let mut packing: Vec<(usize, bool, usize)> = Vec::new();
    let mut non_packing: Vec<usize> = Vec::new();

    for &t in bin_positions {
        let cols_t: Vec<u32> = full_blocks.iter().map(|b| b[t]).collect();
        if let Some(is_eq) = check_packing_row(model, &cols_t) {
            let c0 = cols_t[0] as usize;
            packing.push((t, is_eq, model.col_starts[c0 + 1] - model.col_starts[c0]));
        } else {
            non_packing.push(t);
        }
    }

    let num_packing = packing.len();
    if num_packing >= 2 && m >= 2 {
        let mut chosen = pick_clique_packing_prefix(model, full_blocks, &packing, m);
        let in_chosen: BTreeSet<usize> = chosen.iter().copied().collect();
        packing.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        for (t, _, _) in packing {
            if !in_chosen.contains(&t) {
                chosen.push(t);
            }
        }
        chosen.extend(non_packing);
        (chosen, num_packing)
    } else {
        let mut out: Vec<usize> = packing.into_iter().map(|(t, _, _)| t).collect();
        out.extend(non_packing);
        (out, num_packing)
    }
}

fn check_packing_row(model: &SymmetryModel, cols_t: &[u32]) -> Option<bool> {
    if cols_t.len() < 2 {
        return None;
    }
    let c0 = cols_t[0] as usize;
    for pos in model.col_starts[c0]..model.col_starts[c0 + 1] {
        let r = model.col_rows[pos] as usize;
        if row_is_packing_on_cols(model, r, cols_t) {
            return Some((model.row_lhs[r] - model.row_rhs[r]).abs() <= 1e-9);
        }
    }
    None
}

fn other_row_activity_bound(
    model: &SymmetryModel,
    r: usize,
    exclude: &[u32],
    want_min: bool,
) -> Option<f64> {
    let mut sum = 0.0_f64;
    for pos in model.row_starts[r]..model.row_starts[r + 1] {
        let cj = model.row_cols[pos];
        if exclude.contains(&cj) {
            continue;
        }
        let aj = model.row_vals[pos];
        let bnd = if (aj > 0.0) == want_min {
            f64::from_bits(model.col_lb_bits[cj as usize])
        } else {
            f64::from_bits(model.col_ub_bits[cj as usize])
        };
        let term = aj * bnd;
        if !term.is_finite() {
            return None;
        }
        sum += term;
    }
    Some(sum)
}

fn pick_clique_packing_prefix(
    model: &SymmetryModel,
    full_blocks: &[Vec<u32>],
    packing: &[(usize, bool, usize)],
    m: usize,
) -> Vec<usize> {
    let mut row_hits: BTreeMap<usize, Vec<(usize, u32)>> = BTreeMap::new();
    for &(t, _, _) in packing {
        let c0 = full_blocks[0][t];
        let c0_i = c0 as usize;
        for pos in model.col_starts[c0_i]..model.col_starts[c0_i + 1] {
            let r = model.col_rows[pos] as usize;
            if model.row_starts[r + 1] - model.row_starts[r] <= 64 {
                let entry = row_hits.entry(r).or_default();
                if entry.len() < m {
                    entry.push((t, c0));
                }
            }
        }
    }
    row_hits
        .into_iter()
        .filter(|&(r, ref hits)| {
            if hits.len() < 2 {
                return false;
            }
            let cols: Vec<u32> = hits.iter().map(|&(_, c)| c).collect();
            row_is_packing_on_cols(model, r, &cols)
        })
        .max_by(|a, b| a.1.len().cmp(&b.1.len()).then_with(|| b.0.cmp(&a.0)))
        .map_or_default(|(_, hits)| hits.into_iter().map(|(t, _)| t).collect())
}

fn row_is_packing_on_cols(model: &SymmetryModel, r: usize, cols: &[u32]) -> bool {
    let slice = &model.row_cols[model.row_starts[r]..model.row_starts[r + 1]];
    let Ok(off) = slice.binary_search(&cols[0]) else {
        return false;
    };
    let a0 = model.row_vals[model.row_starts[r] + off];
    if a0.abs() <= 1e-12 {
        return false;
    }
    let a0_bits = canon_f64_bits(a0);
    if !cols[1..]
        .iter()
        .all(|&ck| model.row_has_col_val(r, ck as usize, a0_bits))
    {
        return false;
    }
    if a0 > 0.0 && model.row_rhs[r].is_finite() {
        other_row_activity_bound(model, r, cols, true)
            .is_some_and(|min_o| 2.0 * a0 + min_o > model.row_rhs[r] + 1e-6)
    } else if a0 < 0.0 && model.row_lhs[r].is_finite() {
        other_row_activity_bound(model, r, cols, false)
            .is_some_and(|max_o| 2.0 * a0 + max_o < model.row_lhs[r] - 1e-6)
    } else {
        false
    }
}

pub(super) fn apply_root_orbitope_fixings(
    families: &[BlockFamily],
    lp: &mut LpProblem,
    map: &PresolveMap,
    debug_sol: Option<&DebugSolution>,
) -> Result<(bool, BTreeSet<usize>), ()> {
    let mut used_cols = vec![false; lp.num_cols];
    let mut fixed_any = false;
    let mut lex_fam_indices = BTreeSet::new();

    let mut order: Vec<usize> = (0..families.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        let fa = &families[a];
        let fb = &families[b];
        let pa = fa.num_packing_rows.min(fa.blocks.len().saturating_sub(1));
        let pb = fb.num_packing_rows.min(fb.blocks.len().saturating_sub(1));
        pb.cmp(&pa)
            .then_with(|| fb.blocks.len().cmp(&fa.blocks.len()))
            .then_with(|| fb.all_block_cols.len().cmp(&fa.all_block_cols.len()))
            .then_with(|| a.cmp(&b))
    });

    for fam_idx in order {
        let fam = &families[fam_idx];
        let m = fam.blocks.len();
        let p = fam.num_packing_rows.min(m.saturating_sub(1));
        if p == 0 || fam.all_block_cols.iter().any(|&c| used_cols[c as usize]) {
            continue;
        }
        for &c in &fam.all_block_cols {
            used_cols[c as usize] = true;
        }
        lex_fam_indices.insert(fam_idx);
        if let Some(dbg) = debug_sol
            && orbitope_cuts_debug_sol(fam, map, dbg)
        {
            continue;
        }
        if !orbitopal_fixing_pass(fam, &mut lp.col_lb, &mut lp.col_ub, None, &mut fixed_any) {
            return Err(());
        }
    }
    Ok((fixed_any, lex_fam_indices))
}

pub(super) fn orbitopal_fixing_pass(
    fam: &BlockFamily,
    lb: &mut [f64],
    ub: &mut [f64],
    mut newly_fixed: Option<&mut Vec<BoundChange>>,
    fixed_any: &mut bool,
) -> bool {
    let m = fam.blocks.len();
    let p = fam.num_packing_rows;
    if m < 2 || p == 0 {
        return true;
    }
    let mut min_row = 0usize;
    for blk in &fam.blocks {
        let stop = min_row.min(p);
        for &col_u32 in &blk[..stop] {
            let c = col_u32 as usize;
            if lb[c] > 0.5 {
                return false;
            }
            if ub[c] > 0.5 {
                ub[c] = 0.0;
                *fixed_any = true;
                if let Some(ref mut out) = newly_fixed {
                    out.push(BoundChange {
                        col: col_u32,
                        is_lower: false,
                        bound: 0.0,
                        from_rc_fix: false,
                    });
                }
            }
        }
        if min_row >= p {
            continue;
        }
        if let Some(off) = blk[min_row..p].iter().position(|&c| ub[c as usize] > 0.5) {
            min_row = min_row + off + 1;
        } else {
            min_row = p;
        }
    }
    true
}

pub(super) fn orbitope_cuts_debug_sol(
    fam: &BlockFamily,
    map: &PresolveMap,
    dbg: &DebugSolution,
) -> bool {
    let val = |c: u32| -> bool {
        let orig_c = map.reduced_to_orig[c as usize];
        dbg.values.get(orig_c).copied().unwrap_or(0.0) > 0.5
    };
    for win in fam.blocks.windows(2) {
        for (&cp, &cq) in win[0].iter().zip(win[1].iter()) {
            let (vp, vq) = (val(cp), val(cq));
            if vp != vq {
                if !vp && vq {
                    return true;
                }
                break;
            }
        }
    }
    false
}

pub(super) fn try_root_symmetry_represolve(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lp: &mut LpProblem,
    orig_sym: SymmetryData,
) -> Result<SymmetryData, Box<SearchOutput>> {
    if env.budget.remaining_secs() <= 0.25 || env.budget.is_work_exceeded() {
        return Ok(orig_sym);
    }
    let rp_mark = ProfileMark::start();
    let mut tightened = st.reduced.clone();
    for j in 0..tightened.num_vars() {
        tightened.vars[j].lb = lp.col_lb[j];
        tightened.vars[j].ub = lp.col_ub[j];
    }
    let sub_dbg = st.debug_sol.as_ref().map(|d| {
        d.check_lp_feasible(&st.map.reduced_to_orig, lp, "root_sym_represolve");
        d.project(&st.map.reduced_to_orig)
    });
    let re_toggles = env.config.toggles.primal_exact_presolve();
    let re_pre = presolve_mip_with_options(&tightened, sub_dbg.as_ref(), env.budget, &re_toggles);
    st.metrics
        .profiler
        .record(ProfileComponent::RootRestartPresolve, rp_mark);
    match re_pre.status {
        PresolveStatus::Infeasible => Err(finish_root_infeasible(st, 0)),
        PresolveStatus::Solved => {
            if let Some(sub_sol) = re_pre.fixed_solution {
                let orig_vals = st.map.unmap_solution(&sub_sol);
                st.inc.try_accept(
                    env.orig_problem,
                    orig_vals,
                    NodeId(0),
                    "root_sym_represolve:fixed",
                    env.budget,
                    st.trace,
                );
            }
            Err(st.finish_root_bound_closed(lp, env.budget, true))
        }
        PresolveStatus::Reduced
            if re_pre.reduced.num_vars() < st.reduced.num_vars()
                || re_pre.reduced.num_rows() < st.reduced.num_rows() =>
        {
            let remapped = remap_lex_block_families(
                &orig_sym.lex_block_families,
                &re_pre.map,
                &re_pre.reduced,
            );
            let remapped_lex = remap_lex_pairs(&orig_sym.lex_pairs, &re_pre.map, &re_pre.reduced);
            apply_root_restart_model(env, st, re_pre);
            st.metrics.telemetry.search.root_restarts += 1;
            *lp = LpProblem::from_mip(&st.reduced, None, None);
            let mut new_sym = if remapped.is_empty() && remapped_lex.is_empty() {
                let sym_mark = ProfileMark::start();
                let sym_res = detect_and_apply_root_symmetry(
                    &st.reduced,
                    lp,
                    &st.map,
                    st.debug_sol.as_ref(),
                    &mut st.init_conflicts,
                );
                st.metrics
                    .profiler
                    .record(ProfileComponent::SymmetryProp, sym_mark);
                sym_res
                    .map(|(sym, _)| sym)
                    .map_err(|()| finish_root_infeasible(st, 0))?
            } else {
                SymmetryData::default()
            };
            new_sym.remapped_orbitopes = remapped;
            new_sym.remapped_lex_pairs = remapped_lex;
            Ok(new_sym)
        }
        PresolveStatus::Reduced => Ok(orig_sym),
    }
}

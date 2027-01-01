//! Bit-exact generator verification, interchangeable orbit detection, star-cluster block-family
//! assembly, packing-row ordering, and paranoia invariance checks.

use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::problem::MipProblem;
use crate::search::symmetry_ir::VerifiedPerm;
use crate::search::symmetry_model::{BlockFamily, SymmetryModel, VerifiedInvolution};
use crate::search::symmetry_orbitope::order_block_binary_rows;
use std::collections::{BTreeMap, BTreeSet};

/// Detects all exact interchangeable free `[0, 1]` binary column orbits.
pub(super) fn detect_interchangeable_orbits(model: &SymmetryModel) -> Vec<Vec<u32>> {
    let mut keyed: Vec<(u64, usize, u64, u32)> = Vec::new();
    for j in 0..model.num_cols {
        if !model.is_free_binary(j) {
            continue;
        }
        let (s, e) = (model.col_starts[j], model.col_starts[j + 1]);
        let mut h = model.col_obj_bits[j] ^ ((e - s) as u64).rotate_left(17);
        for pos in s..e {
            let entry = (u64::from(model.col_rows[pos]) << 32) ^ model.col_val_bits[pos];
            h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ entry;
        }
        keyed.push((model.col_obj_bits[j], e - s, h, j as u32));
    }
    keyed.sort_unstable();

    let mut orbits: Vec<Vec<u32>> = Vec::new();
    let mut idx = 0usize;
    while idx < keyed.len() {
        let mut end = idx + 1;
        while end < keyed.len()
            && keyed[end].0 == keyed[idx].0
            && keyed[end].1 == keyed[idx].1
            && keyed[end].2 == keyed[idx].2
        {
            end += 1;
        }
        if end - idx >= 2 {
            let mut used = vec![false; end - idx];
            for a in 0..(end - idx) {
                if used[a] {
                    continue;
                }
                let ca = keyed[idx + a].3 as usize;
                let mut orb = vec![ca as u32];
                used[a] = true;
                for b in (a + 1)..(end - idx) {
                    if !used[b] && cols_identical(model, ca, keyed[idx + b].3 as usize) {
                        used[b] = true;
                        orb.push(keyed[idx + b].3);
                    }
                }
                if orb.len() >= 2 {
                    orb.sort_unstable();
                    orbits.push(orb);
                }
            }
        }
        idx = end;
    }
    orbits.sort_unstable_by_key(|o| o[0]);
    orbits
}

#[inline]
fn cols_identical(model: &SymmetryModel, a: usize, b: usize) -> bool {
    if model.col_type[a] != model.col_type[b]
        || model.col_obj_bits[a] != model.col_obj_bits[b]
        || model.col_lb_bits[a] != model.col_lb_bits[b]
        || model.col_ub_bits[a] != model.col_ub_bits[b]
    {
        return false;
    }
    let (sa, ea) = (model.col_starts[a], model.col_starts[a + 1]);
    let (sb, eb) = (model.col_starts[b], model.col_starts[b + 1]);
    model.col_rows[sa..ea] == model.col_rows[sb..eb]
        && model.col_val_bits[sa..ea] == model.col_val_bits[sb..eb]
}

/// Mathematically verifies bit-for-bit that `(col_pairs, row_pairs)` is an exact MIP involution.
#[must_use]
pub(super) fn verify_involution(
    model: &SymmetryModel,
    col_pairs: &[(u32, u32)],
    row_pairs: &[(u32, u32)],
) -> bool {
    if col_pairs.is_empty() {
        return false;
    }
    let mut col_map: BTreeMap<u32, u32> = BTreeMap::new();
    for &(u, v) in col_pairs {
        let (iu, iv) = (u as usize, v as usize);
        if u == v
            || iu >= model.num_cols
            || iv >= model.num_cols
            || col_map.insert(u, v).is_some()
            || col_map.insert(v, u).is_some()
            || model.col_type[iu] != model.col_type[iv]
            || model.col_obj_bits[iu] != model.col_obj_bits[iv]
            || model.col_lb_bits[iu] != model.col_lb_bits[iv]
            || model.col_ub_bits[iu] != model.col_ub_bits[iv]
        {
            return false;
        }
    }

    let mut row_map: BTreeMap<u32, u32> = BTreeMap::new();
    let mut affected_rows: BTreeSet<u32> = BTreeSet::new();
    for &(r1, r2) in row_pairs {
        let (i1, i2) = (r1 as usize, r2 as usize);
        if r1 == r2
            || i1 >= model.num_rows
            || i2 >= model.num_rows
            || row_map.insert(r1, r2).is_some()
            || row_map.insert(r2, r1).is_some()
        {
            return false;
        }
        affected_rows.insert(r1);
        affected_rows.insert(r2);
    }
    for &c in col_map.keys() {
        let ci = c as usize;
        for &r in &model.col_rows[model.col_starts[ci]..model.col_starts[ci + 1]] {
            affected_rows.insert(r);
        }
    }

    verify_row_mapping(model, &col_map, &row_map, affected_rows)
}

#[must_use]
pub(super) fn verify_permutation(
    model: &SymmetryModel,
    col_moves: &[(u32, u32)],
    row_moves: &[(u32, u32)],
) -> bool {
    if col_moves.is_empty() {
        return false;
    }
    let mut col_map: BTreeMap<u32, u32> = BTreeMap::new();
    let mut col_imgs: BTreeSet<u32> = BTreeSet::new();
    for &(u, v) in col_moves {
        let (iu, iv) = (u as usize, v as usize);
        if u == v
            || iu >= model.num_cols
            || iv >= model.num_cols
            || col_map.insert(u, v).is_some()
            || !col_imgs.insert(v)
            || model.col_type[iu] != model.col_type[iv]
            || model.col_obj_bits[iu] != model.col_obj_bits[iv]
            || model.col_lb_bits[iu] != model.col_lb_bits[iv]
            || model.col_ub_bits[iu] != model.col_ub_bits[iv]
        {
            return false;
        }
    }
    if !col_imgs.iter().all(|v| col_map.contains_key(v)) {
        return false;
    }

    let mut row_map: BTreeMap<u32, u32> = BTreeMap::new();
    let mut row_imgs: BTreeSet<u32> = BTreeSet::new();
    let mut affected_rows: BTreeSet<u32> = BTreeSet::new();
    for &(r1, r2) in row_moves {
        let (i1, i2) = (r1 as usize, r2 as usize);
        if r1 == r2
            || i1 >= model.num_rows
            || i2 >= model.num_rows
            || row_map.insert(r1, r2).is_some()
            || !row_imgs.insert(r2)
        {
            return false;
        }
        affected_rows.insert(r1);
        affected_rows.insert(r2);
    }
    if !row_imgs.iter().all(|r| row_map.contains_key(r)) {
        return false;
    }
    for &c in col_map.keys() {
        let ci = c as usize;
        for &r in &model.col_rows[model.col_starts[ci]..model.col_starts[ci + 1]] {
            affected_rows.insert(r);
        }
    }
    verify_row_mapping(model, &col_map, &row_map, affected_rows)
}

fn verify_row_mapping(
    model: &SymmetryModel,
    col_map: &BTreeMap<u32, u32>,
    row_map: &BTreeMap<u32, u32>,
    affected_rows: BTreeSet<u32>,
) -> bool {
    let mut permuted: Vec<(u32, u64)> = Vec::new();
    for r_u32 in affected_rows {
        let r = r_u32 as usize;
        let r_img = row_map.get(&r_u32).copied().unwrap_or(r_u32) as usize;
        if model.row_lhs_bits[r] != model.row_lhs_bits[r_img]
            || model.row_rhs_bits[r] != model.row_rhs_bits[r_img]
        {
            return false;
        }
        let (s1, e1) = (model.row_starts[r], model.row_starts[r + 1]);
        let (s2, e2) = (model.row_starts[r_img], model.row_starts[r_img + 1]);
        if e1 - s1 != e2 - s2 {
            return false;
        }
        permuted.clear();
        for pos in s1..e1 {
            let c = model.row_cols[pos];
            permuted.push((
                col_map.get(&c).copied().unwrap_or(c),
                model.row_val_bits[pos],
            ));
        }
        permuted.sort_unstable();
        for (off, &(pc, pvb)) in permuted.iter().enumerate() {
            if model.row_cols[s2 + off] != pc || model.row_val_bits[s2 + off] != pvb {
                return false;
            }
        }
    }
    true
}

/// Partitions star involutions from a single seed `s0` into disjoint `S_m` block families
/// (handling 2D grid symmetries such as `S_items x S_bins` cleanly) and residual involutions.
pub(super) fn assemble_block_families(
    model: &SymmetryModel,
    invs: Vec<VerifiedInvolution>,
) -> (Vec<BlockFamily>, Vec<VerifiedInvolution>) {
    if invs.is_empty() {
        return (Vec::new(), Vec::new());
    }
    // Group involutions by support size (number of column pairs).
    let mut by_len: BTreeMap<usize, Vec<VerifiedInvolution>> = BTreeMap::new();
    for inv in invs {
        by_len.entry(inv.col_pairs.len()).or_default().push(inv);
    }

    let mut families = Vec::new();
    let mut residuals = Vec::new();
    for (block_len, group) in by_len {
        let mut used = vec![false; group.len()];
        let mut star_non_disjoint: Vec<VerifiedInvolution> = Vec::new();
        for i in 0..group.len() {
            if used[i] {
                continue;
            }
            let supp_i = inv_support(&group[i]);
            let mut cluster_idx = vec![i];
            let mut center: Option<BTreeSet<u32>> = None;

            for j in (i + 1)..group.len() {
                if used[j] {
                    continue;
                }
                let supp_j = inv_support(&group[j]);
                let inter: BTreeSet<u32> = supp_i.intersection(&supp_j).copied().collect();
                if inter.len() != block_len {
                    continue;
                }
                if let Some(ref c_set) = center {
                    if *c_set == inter {
                        cluster_idx.push(j);
                    }
                } else {
                    center = Some(inter);
                    cluster_idx.push(j);
                }
            }

            let cluster: Vec<VerifiedInvolution> =
                cluster_idx.iter().map(|&idx| group[idx].clone()).collect();
            if let Some(fam) = build_single_block_family(model, &cluster, center.as_ref())
                && (fam.blocks.len() >= 3 || fam.num_packing_rows > 0)
            {
                for &idx in &cluster_idx {
                    used[idx] = true;
                }
                families.push(fam);
            } else {
                used[i] = true;
                if group[i].has_moved_free_binary(model) {
                    star_non_disjoint.push(group[i].clone());
                }
            }
        }
        expand_star_conjugates(model, &star_non_disjoint, &mut residuals);
    }
    families.sort_unstable_by(|a, b| {
        let pa = a.num_packing_rows.min(a.blocks.len().saturating_sub(1));
        let pb = b.num_packing_rows.min(b.blocks.len().saturating_sub(1));
        pb.cmp(&pa)
            .then_with(|| b.blocks.len().cmp(&a.blocks.len()))
            .then_with(|| b.all_block_cols.len().cmp(&a.all_block_cols.len()))
    });
    (families, residuals)
}

/// Completes a star of verified involutions `(0 <-> a)` with verified conjugates
/// `(a <-> b) = g_a o g_b o g_a` so stabilizer orbits stay active after variable 0 is fixed.
fn expand_star_conjugates(
    model: &SymmetryModel,
    star: &[VerifiedInvolution],
    out: &mut Vec<VerifiedInvolution>,
) {
    let mut seen: BTreeSet<Vec<(u32, u32)>> = BTreeSet::new();
    for inv in star {
        if seen.insert(inv.col_pairs.clone()) {
            out.push(inv.clone());
        }
    }
    if star.len() < 2 {
        return;
    }
    let limit = star.len().min(12);
    for a in 0..limit {
        for b in (a + 1)..limit {
            if out.len() >= 96 {
                return;
            }
            if let Some(conj) = conjugate_involution(model, &star[a], &star[b])
                && seen.insert(conj.col_pairs.clone())
            {
                out.push(conj);
            }
        }
    }
}

fn conjugate_involution(
    model: &SymmetryModel,
    ga: &VerifiedInvolution,
    gb: &VerifiedInvolution,
) -> Option<VerifiedInvolution> {
    let col_pairs = conjugate_pairs(&ga.col_pairs, &gb.col_pairs);
    if col_pairs.is_empty() {
        return None;
    }
    let row_pairs = conjugate_pairs(&ga.row_pairs, &gb.row_pairs);
    verify_involution(model, &col_pairs, &row_pairs).then_some(VerifiedInvolution {
        col_pairs,
        row_pairs,
    })
}

fn conjugate_pairs(pa: &[(u32, u32)], pb: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut ma: BTreeMap<u32, u32> = BTreeMap::new();
    let mut mb: BTreeMap<u32, u32> = BTreeMap::new();
    let mut dom: BTreeSet<u32> = BTreeSet::new();
    for &(u, v) in pa {
        ma.insert(u, v);
        ma.insert(v, u);
        dom.insert(u);
        dom.insert(v);
    }
    for &(u, v) in pb {
        mb.insert(u, v);
        mb.insert(v, u);
        dom.insert(u);
        dom.insert(v);
    }
    let apply = |m: &BTreeMap<u32, u32>, x: u32| m.get(&x).copied().unwrap_or(x);
    let mut out = Vec::new();
    for x in dom {
        let y = apply(&ma, apply(&mb, apply(&ma, x)));
        if x < y {
            out.push((x, y));
        }
    }
    out
}

fn inv_support(inv: &VerifiedInvolution) -> BTreeSet<u32> {
    let mut s = BTreeSet::new();
    for &(u, v) in &inv.col_pairs {
        s.insert(u);
        s.insert(v);
    }
    s
}

fn build_single_block_family(
    model: &SymmetryModel,
    invs: &[VerifiedInvolution],
    center: Option<&BTreeSet<u32>>,
) -> Option<BlockFamily> {
    let block0_all: Vec<u32> = match center {
        Some(c_set) => c_set.iter().copied().collect(),
        None => invs[0].col_pairs.iter().map(|&(u, _)| u).collect(),
    };
    let block_len = block0_all.len();
    if block_len == 0 {
        return None;
    }

    let mut full_blocks: Vec<Vec<u32>> = Vec::with_capacity(invs.len() + 1);
    full_blocks.push(block0_all);
    let mut seen: BTreeSet<u32> = full_blocks[0].iter().copied().collect();

    for inv in invs {
        let mut map = BTreeMap::new();
        for &(u, v) in &inv.col_pairs {
            map.insert(u, v);
            map.insert(v, u);
        }
        let mut blk = Vec::with_capacity(block_len);
        for &c0 in &full_blocks[0] {
            let &ck = map.get(&c0)?;
            if !seen.insert(ck) {
                return None;
            }
            blk.push(ck);
        }
        full_blocks.push(blk);
    }

    let bin_positions: Vec<usize> = (0..block_len)
        .filter(|&t| {
            full_blocks
                .iter()
                .all(|b| model.is_free_binary(b[t] as usize))
        })
        .collect();
    if bin_positions.is_empty() {
        return None;
    }
    let (ordered_positions, num_packing_rows) =
        order_block_binary_rows(model, &full_blocks, &bin_positions);
    let blocks: Vec<Vec<u32>> = full_blocks
        .iter()
        .map(|fb| ordered_positions.iter().map(|&t| fb[t]).collect())
        .collect();
    let all_block_cols: Vec<u32> = full_blocks.iter().flatten().copied().collect();

    Some(BlockFamily {
        blocks,
        full_blocks,
        all_block_cols,
        num_packing_rows,
        #[cfg(feature = "paranoia")]
        star_involutions: invs.to_vec(),
    })
}

#[cfg(feature = "paranoia")]
pub(super) struct ParanoiaSymCtx<'a> {
    pub(super) reduced: &'a MipProblem,
    pub(super) root_lb: &'a [f64],
    pub(super) root_ub: &'a [f64],
    pub(super) x_red: &'a [f64],
    pub(super) orig_obj: f64,
    pub(super) tol: f64,
}

#[derive(Clone, Copy)]
pub(super) struct DetectedSymmetries<'a> {
    pub(super) orbits: &'a [Vec<u32>],
    pub(super) families: &'a [BlockFamily],
    pub(super) invs: &'a [VerifiedInvolution],
    pub(super) ir_perms: &'a [VerifiedPerm],
}

/// Verifies under `--features paranoia` that every detected generator maps `debug_sol`
/// to a feasible equal-objective solution.
pub(super) fn verify_debug_sol_under_symmetries(
    reduced: &MipProblem,
    root_lb: &[f64],
    root_ub: &[f64],
    map: &PresolveMap,
    dbg: &DebugSolution,
    detected: DetectedSymmetries<'_>,
) {
    #[cfg(feature = "paranoia")]
    {
        let DetectedSymmetries {
            orbits,
            families,
            invs,
            ir_perms,
        } = detected;
        let x_red = dbg.project(&map.reduced_to_orig).values;
        let ctx = ParanoiaSymCtx {
            reduced,
            root_lb,
            root_ub,
            x_red: &x_red,
            orig_obj: reduced.eval_obj(&x_red),
            tol: dbg.tol,
        };

        for orb in orbits {
            for win in orb.windows(2) {
                verify_single_generator_on_debug_sol(
                    &ctx,
                    &[(win[0], win[1])],
                    "interchangeable_orbit",
                );
            }
        }
        for fam in families {
            for inv in &fam.star_involutions {
                verify_single_generator_on_debug_sol(
                    &ctx,
                    &inv.col_pairs,
                    "block_family_star_involution",
                );
            }
        }
        for inv in invs {
            verify_single_generator_on_debug_sol(&ctx, &inv.col_pairs, "general_involution");
        }
        for perm in ir_perms {
            verify_perm_on_debug_sol(&ctx, perm.col_moves(), "ir_automorphism");
        }
    }
    #[cfg(not(feature = "paranoia"))]
    {
        let DetectedSymmetries {
            orbits,
            families,
            invs,
            ir_perms,
        } = detected;
        let _ = (
            reduced, root_lb, root_ub, map, dbg, orbits, families, invs, ir_perms,
        );
    }
}

#[cfg(feature = "paranoia")]
pub(super) fn verify_single_generator_on_debug_sol(
    ctx: &ParanoiaSymCtx<'_>,
    col_pairs: &[(u32, u32)],
    label: &str,
) {
    let mut x_perm = ctx.x_red.to_vec();
    for &(u, v) in col_pairs {
        x_perm.swap(u as usize, v as usize);
    }
    check_permuted_debug_sol(ctx, &x_perm, label);
}

#[cfg(feature = "paranoia")]
fn verify_perm_on_debug_sol(ctx: &ParanoiaSymCtx<'_>, col_moves: &[(u32, u32)], label: &str) {
    let mut x_perm = ctx.x_red.to_vec();
    for &(u, v) in col_moves {
        x_perm[v as usize] = ctx.x_red[u as usize];
    }
    check_permuted_debug_sol(ctx, &x_perm, label);
}

#[cfg(feature = "paranoia")]
fn check_permuted_debug_sol(ctx: &ParanoiaSymCtx<'_>, x_perm: &[f64], label: &str) {
    let perm_obj = ctx.reduced.eval_obj(&x_perm);
    let obj_tol = (ctx.tol * 10.0).max(1e-5) * (1.0 + ctx.orig_obj.abs());
    assert!(
        (perm_obj - ctx.orig_obj).abs() <= obj_tol,
        "PARANOIA: symmetry {label} changed debug_sol objective: {} -> {perm_obj}",
        ctx.orig_obj
    );
    for j in 0..ctx.reduced.num_vars() {
        assert!(
            x_perm[j] + ctx.tol >= ctx.root_lb[j] && x_perm[j] - ctx.tol <= ctx.root_ub[j],
            "PARANOIA: symmetry {label} violated bound on col={j}: x_perm={} not in [{}, {}]",
            x_perm[j],
            ctx.root_lb[j],
            ctx.root_ub[j]
        );
    }
    for (r_idx, row) in ctx.reduced.rows.iter().enumerate() {
        if row.sense == crate::problem::RowSense::Free {
            continue;
        }
        let act: f64 = row
            .cols
            .iter()
            .zip(row.vals.iter())
            .map(|(&c, &a)| a * x_perm[c.as_usize()])
            .sum();
        if row.lhs.is_finite() {
            let sc = 1.0_f64.max(row.lhs.abs());
            assert!(
                act + ctx.tol * sc >= row.lhs,
                "PARANOIA: symmetry {label} violated row {r_idx} LHS: act={act} < {}",
                row.lhs
            );
        }
        if row.rhs.is_finite() {
            let sc = 1.0_f64.max(row.rhs.abs());
            assert!(
                act - ctx.tol * sc <= row.rhs,
                "PARANOIA: symmetry {label} violated row {r_idx} RHS: act={act} > {}",
                row.rhs
            );
        }
    }
}

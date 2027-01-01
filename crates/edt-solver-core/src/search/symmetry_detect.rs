//! Exact 1-WL color refinement and work-budgeted verified involution search.

use crate::search::symmetry_ir::{VerifiedPerm, detect_ir_generators};
use crate::search::symmetry_model::{
    BlockFamily, SymmetryModel, VerifiedInvolution, diff_sorted_incidence, hash_pairs_128,
    match_buckets, run_wl_refinement, select_seed_classes,
};
use crate::search::symmetry_verify::{assemble_block_families, verify_involution};

const MAX_SYM_OPS: u64 = 6_000_000;
const MAX_SEED_CLASSES: usize = 24;
const MAX_INV_ATTEMPTS: usize = 96;
const UNMAPPED: u32 = u32::MAX;

#[derive(Debug, Default)]
pub(super) struct StructuralSymmetries {
    pub(super) block_families: Vec<BlockFamily>,
    pub(super) involutions: Vec<VerifiedInvolution>,
    pub(super) ir_perms: Vec<VerifiedPerm>,
}

pub(super) fn detect_structural_symmetries(
    model: &SymmetryModel,
    interchangeable_col: &[bool],
) -> StructuralSymmetries {
    let mut ops = 0u64;
    let Some((col_color, row_color)) = run_wl_refinement(model, &mut ops, MAX_SYM_OPS / 2) else {
        crate::work::add(ops.max(1));
        return StructuralSymmetries::default();
    };
    let seed_classes = select_seed_classes(model, &col_color, interchangeable_col);

    let mut ctx = SeedSearchCtx {
        ws: InvolutionWork::new(model.num_cols, model.num_rows),
        col_covered: vec![false; model.num_cols],
        ops,
        attempts: 0,
        out: StructuralSymmetries::default(),
    };
    let mut explored_classes = 0usize;
    for class_cols in seed_classes {
        if explored_classes >= MAX_SEED_CLASSES
            || ctx.ops >= MAX_SYM_OPS
            || ctx.attempts >= MAX_INV_ATTEMPTS
        {
            break;
        }
        if class_cols.iter().all(|&c| ctx.col_covered[c]) {
            continue;
        }
        explored_classes += 1;
        explore_seed_class(model, (&col_color, &row_color), &class_cols, &mut ctx);
    }

    if has_uncovered_nontrivial_binary_class(
        model,
        &col_color,
        interchangeable_col,
        &ctx.col_covered,
    ) {
        ctx.out.ir_perms = detect_ir_generators(model, &col_color, &row_color, &mut ctx.ops);
    }

    crate::work::add(ctx.ops.max(1));
    ctx.out
}

fn has_uncovered_nontrivial_binary_class(
    model: &SymmetryModel,
    col_color: &[u32],
    interchangeable_col: &[bool],
    col_covered: &[bool],
) -> bool {
    let max_c = col_color.iter().copied().max().unwrap_or(0) as usize;
    let mut counts = vec![0u32; max_c + 1];
    for j in 0..model.num_cols {
        if model.is_free_binary(j) && !interchangeable_col[j] && !col_covered[j] {
            let c = col_color[j] as usize;
            counts[c] += 1;
            if counts[c] >= 2 {
                return true;
            }
        }
    }
    false
}

struct InvolutionWork {
    col_img: Vec<u32>,
    row_img: Vec<u32>,
    touched_cols: Vec<usize>,
    touched_rows: Vec<usize>,
    col_q: Vec<usize>,
    row_q: Vec<usize>,
    row_mark: Vec<u32>,
    mark_stamp: u32,
}

impl InvolutionWork {
    fn new(num_cols: usize, num_rows: usize) -> Self {
        Self {
            col_img: vec![UNMAPPED; num_cols],
            row_img: vec![UNMAPPED; num_rows],
            touched_cols: Vec::new(),
            touched_rows: Vec::new(),
            col_q: Vec::new(),
            row_q: Vec::new(),
            row_mark: vec![0; num_rows],
            mark_stamp: 1,
        }
    }

    fn reset(&mut self) {
        for &c in &self.touched_cols {
            self.col_img[c] = UNMAPPED;
        }
        for &r in &self.touched_rows {
            self.row_img[r] = UNMAPPED;
        }
        self.touched_cols.clear();
        self.touched_rows.clear();
        self.col_q.clear();
        self.row_q.clear();
    }

    fn next_stamp(&mut self) -> u32 {
        self.mark_stamp = self.mark_stamp.wrapping_add(1);
        if self.mark_stamp == 0 {
            self.row_mark.fill(0);
            self.mark_stamp = 1;
        }
        self.mark_stamp
    }

    fn map_col_pair(&mut self, u: usize, v: usize) -> bool {
        let (cu, cv) = (self.col_img[u], self.col_img[v]);
        if cu != UNMAPPED || cv != UNMAPPED {
            return cu == v as u32 && cv == u as u32;
        }
        self.col_img[u] = v as u32;
        self.touched_cols.push(u);
        if u != v {
            self.col_img[v] = u as u32;
            self.touched_cols.push(v);
            self.col_q.push(u);
        }
        true
    }

    fn map_row_pair(&mut self, r1: usize, r2: usize) -> bool {
        let (m1, m2) = (self.row_img[r1], self.row_img[r2]);
        if m1 != UNMAPPED || m2 != UNMAPPED {
            return m1 == r2 as u32 && m2 == r1 as u32;
        }
        self.row_img[r1] = r2 as u32;
        self.touched_rows.push(r1);
        if r1 != r2 {
            self.row_img[r2] = r1 as u32;
            self.touched_rows.push(r2);
            self.row_q.push(r1);
        }
        true
    }
}

struct SeedSearchCtx {
    ws: InvolutionWork,
    col_covered: Vec<bool>,
    ops: u64,
    attempts: usize,
    out: StructuralSymmetries,
}

fn explore_seed_class(
    model: &SymmetryModel,
    colors: (&[u32], &[u32]),
    class_cols: &[usize],
    ctx: &mut SeedSearchCtx,
) {
    let mut consumed = vec![false; class_cols.len()];
    let mut class_fails = 0usize;
    let mut class_found = 0usize;
    for i in 0..class_cols.len() {
        if consumed[i] || ctx.col_covered[class_cols[i]] {
            continue;
        }
        if ctx.ops >= MAX_SYM_OPS
            || ctx.attempts >= MAX_INV_ATTEMPTS
            || (class_found == 0 && class_fails >= 12)
        {
            break;
        }
        let s0 = class_cols[i];
        consumed[i] = true;
        let mut group_invs: Vec<VerifiedInvolution> = Vec::new();
        let mut fail_streak = 0usize;

        for k in (i + 1)..class_cols.len() {
            if consumed[k] || ctx.ops >= MAX_SYM_OPS || ctx.attempts >= MAX_INV_ATTEMPTS {
                break;
            }
            ctx.attempts += 1;
            if let Some(inv) =
                find_involution(model, colors, s0, class_cols[k], &mut ctx.ws, &mut ctx.ops)
            {
                consumed[k] = true;
                fail_streak = 0;
                class_found += 1;
                group_invs.push(inv);
            } else {
                fail_streak += 1;
                class_fails += 1;
                if (fail_streak >= 8 && group_invs.is_empty())
                    || (class_found == 0 && class_fails >= 12)
                {
                    break;
                }
            }
        }
        let (families, residuals) = assemble_block_families(model, group_invs);
        for fam in families {
            for &c in &fam.all_block_cols {
                ctx.col_covered[c as usize] = true;
            }
            ctx.out.block_families.push(fam);
        }
        for inv in residuals {
            for &(u, v) in &inv.col_pairs {
                ctx.col_covered[u as usize] = true;
                ctx.col_covered[v as usize] = true;
            }
            ctx.out.involutions.push(inv);
        }
    }
}

fn find_involution(
    model: &SymmetryModel,
    colors: (&[u32], &[u32]),
    seed_a: usize,
    seed_b: usize,
    ws: &mut InvolutionWork,
    ops: &mut u64,
) -> Option<VerifiedInvolution> {
    let (col_color, row_color) = colors;
    if seed_a == seed_b || col_color[seed_a] != col_color[seed_b] {
        return None;
    }
    ws.reset();
    if !ws.map_col_pair(seed_a, seed_b) {
        return None;
    }

    let attempt_cap = (*ops).saturating_add(1_500_000).min(MAX_SYM_OPS);
    let (mut cq_head, mut rq_head) = (0usize, 0usize);
    while cq_head < ws.col_q.len() || rq_head < ws.row_q.len() {
        if *ops >= attempt_cap {
            return None;
        }
        if cq_head < ws.col_q.len() {
            let u = ws.col_q[cq_head];
            cq_head += 1;
            let v = ws.col_img[u] as usize;
            if !propagate_col_pair(model, row_color, u, v, ws, ops) {
                return None;
            }
        } else {
            let r1 = ws.row_q[rq_head];
            rq_head += 1;
            let r2 = ws.row_img[r1] as usize;
            if !propagate_row_pair(model, col_color, r1, r2, ws, ops) {
                return None;
            }
        }
    }

    let mut col_pairs: Vec<(u32, u32)> = ws
        .touched_cols
        .iter()
        .filter_map(|&c| {
            let img = ws.col_img[c] as usize;
            (c < img).then_some((c as u32, img as u32))
        })
        .collect();
    if col_pairs.is_empty() {
        return None;
    }
    let mut row_pairs: Vec<(u32, u32)> = ws
        .touched_rows
        .iter()
        .filter_map(|&r| {
            let img = ws.row_img[r] as usize;
            (r < img).then_some((r as u32, img as u32))
        })
        .collect();
    col_pairs.sort_unstable();
    row_pairs.sort_unstable();
    *ops += (col_pairs.len() + row_pairs.len()) as u64;

    verify_involution(model, &col_pairs, &row_pairs).then_some(VerifiedInvolution {
        col_pairs,
        row_pairs,
    })
}

fn propagate_col_pair(
    model: &SymmetryModel,
    row_color: &[u32],
    u: usize,
    v: usize,
    ws: &mut InvolutionWork,
    ops: &mut u64,
) -> bool {
    let (us, ue) = (model.col_starts[u], model.col_starts[u + 1]);
    let (vs, ve) = (model.col_starts[v], model.col_starts[v + 1]);
    *ops += ((ue - us) as u64) + 1;
    let Some((u_rem, v_rem)) = diff_sorted_incidence(
        &model.col_rows[us..ue],
        &model.col_val_bits[us..ue],
        &model.col_rows[vs..ve],
        &model.col_val_bits[vs..ve],
        row_color,
        |r| ws.map_row_pair(r, r),
    ) else {
        return false;
    };

    let (mut u_unm, mut v_unm) = (Vec::new(), Vec::new());
    for (rc, vb, r) in u_rem {
        if ws.row_img[r] == UNMAPPED {
            u_unm.push((rc, vb, r));
        } else if !model.col_has_row_val(v, ws.row_img[r] as usize, vb) {
            return false;
        }
    }
    for (rc, vb, r) in v_rem {
        if ws.row_img[r] == UNMAPPED {
            v_unm.push((rc, vb, r));
        } else if !model.col_has_row_val(u, ws.row_img[r] as usize, vb) {
            return false;
        }
    }
    match_buckets(u_unm, v_unm, |su, sv| {
        if su.len() == 1 {
            ws.map_row_pair(su[0].2, sv[0].2)
        } else {
            match_tied_rows(model, su, sv, ws, ops)
        }
    })
}

fn match_tied_rows(
    model: &SymmetryModel,
    u_slice: &[(u32, u64, usize)],
    v_slice: &[(u32, u64, usize)],
    ws: &mut InvolutionWork,
    ops: &mut u64,
) -> bool {
    let k = u_slice.len();
    let use_two_hop = k <= 8_192 && *ops < MAX_SYM_OPS;
    let shared_stamp = if use_two_hop {
        mark_shared_two_hop_rows(model, u_slice, v_slice, ws, ops)
    } else {
        0
    };
    let mut buf: Vec<(u32, u64)> = Vec::new();
    let mut u_keys: Vec<((u64, u64), usize)> = u_slice
        .iter()
        .map(|&(_, _, r)| {
            let h1 = row_mapped_col_sig(model, r, true, &ws.col_img, &mut buf);
            let h2 = if use_two_hop {
                row_two_hop_sig(model, r, shared_stamp, &ws.col_img, &ws.row_mark, ops)
            } else {
                0
            };
            ((h1, h2), r)
        })
        .collect();
    let mut v_keys: Vec<((u64, u64), usize)> = v_slice
        .iter()
        .map(|&(_, _, r)| {
            let h1 = row_mapped_col_sig(model, r, false, &ws.col_img, &mut buf);
            let h2 = if use_two_hop {
                row_two_hop_sig(model, r, shared_stamp, &ws.col_img, &ws.row_mark, ops)
            } else {
                0
            };
            ((h1, h2), r)
        })
        .collect();
    u_keys.sort_unstable();
    v_keys.sort_unstable();
    (0..k).all(|i| u_keys[i].0 == v_keys[i].0 && ws.map_row_pair(u_keys[i].1, v_keys[i].1))
}

fn mark_shared_two_hop_rows(
    model: &SymmetryModel,
    u_slice: &[(u32, u64, usize)],
    v_slice: &[(u32, u64, usize)],
    ws: &mut InvolutionWork,
    ops: &mut u64,
) -> u32 {
    let s_excl = ws.next_stamp();
    let s_u = ws.next_stamp();
    let s_both = ws.next_stamp();
    for &(_, _, r) in u_slice.iter().chain(v_slice.iter()) {
        ws.row_mark[r] = s_excl;
    }
    for &(_, _, r) in u_slice {
        if model.row_starts[r + 1] - model.row_starts[r] > 128 {
            continue;
        }
        for pos in model.row_starts[r]..model.row_starts[r + 1] {
            let c = model.row_cols[pos] as usize;
            if ws.col_img[c] != UNMAPPED && ws.col_img[c] != c as u32 {
                continue;
            }
            let deg = model.col_starts[c + 1] - model.col_starts[c];
            if deg > 32 {
                continue;
            }
            for &r2_u32 in &model.col_rows[model.col_starts[c]..model.col_starts[c + 1]] {
                let r2 = r2_u32 as usize;
                if ws.row_mark[r2] != s_excl
                    && (ws.row_img[r2] == UNMAPPED || ws.row_img[r2] == r2 as u32)
                {
                    ws.row_mark[r2] = s_u;
                }
            }
            *ops += deg as u64;
        }
    }
    for &(_, _, r) in v_slice {
        if model.row_starts[r + 1] - model.row_starts[r] > 128 {
            continue;
        }
        for pos in model.row_starts[r]..model.row_starts[r + 1] {
            let c = model.row_cols[pos] as usize;
            if ws.col_img[c] != UNMAPPED && ws.col_img[c] != c as u32 {
                continue;
            }
            let deg = model.col_starts[c + 1] - model.col_starts[c];
            if deg > 32 {
                continue;
            }
            for &r2_u32 in &model.col_rows[model.col_starts[c]..model.col_starts[c + 1]] {
                let r2 = r2_u32 as usize;
                if ws.row_mark[r2] == s_u {
                    ws.row_mark[r2] = s_both;
                }
            }
            *ops += deg as u64;
        }
    }
    s_both
}

fn row_mapped_col_sig(
    model: &SymmetryModel,
    r: usize,
    use_img: bool,
    col_img: &[u32],
    buf: &mut Vec<(u32, u64)>,
) -> u64 {
    buf.clear();
    for pos in model.row_starts[r]..model.row_starts[r + 1] {
        let c = model.row_cols[pos] as usize;
        let img = col_img[c];
        if img != UNMAPPED {
            buf.push((
                if use_img { img } else { c as u32 },
                model.row_val_bits[pos],
            ));
        }
    }
    buf.sort_unstable();
    hash_pairs_128(0, buf).0
}

fn row_two_hop_sig(
    model: &SymmetryModel,
    r: usize,
    shared_stamp: u32,
    col_img: &[u32],
    row_mark: &[u32],
    ops: &mut u64,
) -> u64 {
    if model.row_starts[r + 1] - model.row_starts[r] > 128 {
        return 0;
    }
    let mut nbrs: Vec<(u32, u64)> = Vec::new();
    for pos in model.row_starts[r]..model.row_starts[r + 1] {
        let c = model.row_cols[pos] as usize;
        if col_img[c] != UNMAPPED && col_img[c] != c as u32 {
            continue;
        }
        let deg = model.col_starts[c + 1] - model.col_starts[c];
        if deg > 32 {
            continue;
        }
        let vc = model.row_val_bits[pos];
        for cpos in model.col_starts[c]..model.col_starts[c + 1] {
            let r2 = model.col_rows[cpos] as usize;
            if r2 != r && row_mark[r2] == shared_stamp {
                nbrs.push((r2 as u32, vc ^ model.col_val_bits[cpos].rotate_left(11)));
            }
        }
        *ops += deg as u64;
    }
    nbrs.sort_unstable();
    hash_pairs_128(1, &nbrs).0
}

fn propagate_row_pair(
    model: &SymmetryModel,
    col_color: &[u32],
    r1: usize,
    r2: usize,
    ws: &mut InvolutionWork,
    ops: &mut u64,
) -> bool {
    let (s1, e1) = (model.row_starts[r1], model.row_starts[r1 + 1]);
    let (s2, e2) = (model.row_starts[r2], model.row_starts[r2 + 1]);
    *ops += ((e1 - s1) as u64) + 1;
    let Some((u_rem, v_rem)) = diff_sorted_incidence(
        &model.row_cols[s1..e1],
        &model.row_val_bits[s1..e1],
        &model.row_cols[s2..e2],
        &model.row_val_bits[s2..e2],
        col_color,
        |c| ws.map_col_pair(c, c),
    ) else {
        return false;
    };

    let (mut u_unm, mut v_unm) = (Vec::new(), Vec::new());
    for (cc, vb, c) in u_rem {
        if ws.col_img[c] == UNMAPPED {
            u_unm.push((cc, vb, c));
        } else if !model.row_has_col_val(r2, ws.col_img[c] as usize, vb) {
            return false;
        }
    }
    for (cc, vb, c) in v_rem {
        if ws.col_img[c] == UNMAPPED {
            v_unm.push((cc, vb, c));
        } else if !model.row_has_col_val(r1, ws.col_img[c] as usize, vb) {
            return false;
        }
    }
    match_buckets(u_unm, v_unm, |su, sv| {
        if su.len() == 1 {
            ws.map_col_pair(su[0].2, sv[0].2)
        } else {
            match_tied_cols(model, su, sv, ws, ops)
        }
    })
}

fn match_tied_cols(
    model: &SymmetryModel,
    u_slice: &[(u32, u64, usize)],
    v_slice: &[(u32, u64, usize)],
    ws: &mut InvolutionWork,
    ops: &mut u64,
) -> bool {
    let k = u_slice.len();
    let s_u = ws.next_stamp();
    let s_both = ws.next_stamp();
    for &(_, _, c) in u_slice {
        for &r_u32 in &model.col_rows[model.col_starts[c]..model.col_starts[c + 1]] {
            let r = r_u32 as usize;
            if ws.row_img[r] == UNMAPPED {
                ws.row_mark[r] = s_u;
            }
        }
        *ops += (model.col_starts[c + 1] - model.col_starts[c]) as u64;
    }
    for &(_, _, c) in v_slice {
        for &r_u32 in &model.col_rows[model.col_starts[c]..model.col_starts[c + 1]] {
            let r = r_u32 as usize;
            if ws.row_mark[r] == s_u {
                ws.row_mark[r] = s_both;
            }
        }
        *ops += (model.col_starts[c + 1] - model.col_starts[c]) as u64;
    }

    let mut buf: Vec<(u32, u64)> = Vec::new();
    let mut u_keys: Vec<((u64, u64), usize)> = u_slice
        .iter()
        .map(|&(_, _, c)| (col_tie_sig(model, c, true, s_both, ws, &mut buf), c))
        .collect();
    let mut v_keys: Vec<((u64, u64), usize)> = v_slice
        .iter()
        .map(|&(_, _, c)| (col_tie_sig(model, c, false, s_both, ws, &mut buf), c))
        .collect();
    u_keys.sort_unstable();
    v_keys.sort_unstable();
    (0..k).all(|i| u_keys[i].0 == v_keys[i].0 && ws.map_col_pair(u_keys[i].1, v_keys[i].1))
}

fn col_tie_sig(
    model: &SymmetryModel,
    c: usize,
    use_img: bool,
    shared_stamp: u32,
    ws: &InvolutionWork,
    buf: &mut Vec<(u32, u64)>,
) -> (u64, u64) {
    buf.clear();
    for pos in model.col_starts[c]..model.col_starts[c + 1] {
        let r = model.col_rows[pos] as usize;
        let img = ws.row_img[r];
        if img != UNMAPPED {
            buf.push((
                if use_img { img } else { r as u32 },
                model.col_val_bits[pos],
            ));
        }
    }
    buf.sort_unstable();
    let h_mapped = hash_pairs_128(0, buf).0;

    buf.clear();
    for pos in model.col_starts[c]..model.col_starts[c + 1] {
        let r = model.col_rows[pos] as usize;
        if ws.row_mark[r] == shared_stamp {
            buf.push((r as u32, model.col_val_bits[pos]));
        }
    }
    buf.sort_unstable();
    (h_mapped, hash_pairs_128(1, buf).0)
}

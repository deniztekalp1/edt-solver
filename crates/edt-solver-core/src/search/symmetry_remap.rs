use crate::presolve::{PostsolveOp, PresolveMap};
use crate::problem::{MipProblem, VarType};
use crate::search::symmetry_model::{BlockFamily, propagate_lex_pair};
use crate::search::types::BoundChange;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct LexPairConstraint {
    pub(super) leader: Vec<u32>,
    pub(super) follower: Vec<u32>,
}

#[derive(Debug, Clone)]
pub(super) struct RemappedLexPair {
    pub(super) leader: Vec<SymEntry>,
    pub(super) follower: Vec<SymEntry>,
}

impl RemappedLexPair {
    pub(super) fn propagate(
        &self,
        lb: &mut [f64],
        ub: &mut [f64],
        newly_fixed: &mut Vec<BoundChange>,
    ) -> bool {
        propagate_lex_entries(&self.leader, &self.follower, lb, ub, newly_fixed)
    }
}

pub(super) fn propagate_lex_constraints(
    pairs: &[LexPairConstraint],
    lb: &mut [f64],
    ub: &mut [f64],
    newly_fixed: &mut Vec<BoundChange>,
) -> bool {
    pairs
        .iter()
        .all(|p| propagate_lex_pair(&p.leader, &p.follower, lb, ub, newly_fixed))
}

pub(super) fn remap_lex_pairs(
    pairs: &[LexPairConstraint],
    re_map: &PresolveMap,
    re_reduced: &MipProblem,
) -> Vec<RemappedLexPair> {
    if pairs.is_empty() {
        return Vec::new();
    }
    let col_map = build_entry_map(re_map, re_reduced);
    let mut out = Vec::new();
    for p in pairs {
        let len = p.leader.len().min(p.follower.len());
        let (mut leader, mut follower, mut has_var) = (Vec::new(), Vec::new(), false);
        for k in 0..len {
            let (Some(el), Some(er)) = (
                col_map.get(p.leader[k] as usize).copied().flatten(),
                col_map.get(p.follower[k] as usize).copied().flatten(),
            ) else {
                break;
            };
            if el == er {
                continue;
            }
            has_var |= matches!(el, SymEntry::Var(_) | SymEntry::NegVar(_))
                || matches!(er, SymEntry::Var(_) | SymEntry::NegVar(_));
            leader.push(el);
            follower.push(er);
        }
        if has_var && !leader.is_empty() {
            out.push(RemappedLexPair { leader, follower });
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SymEntry {
    ConstZero,
    ConstOne,
    Var(u32),
    NegVar(u32),
}

impl SymEntry {
    #[inline]
    const fn negate(self) -> Self {
        match self {
            Self::ConstZero => Self::ConstOne,
            Self::ConstOne => Self::ConstZero,
            Self::Var(c) => Self::NegVar(c),
            Self::NegVar(c) => Self::Var(c),
        }
    }

    #[inline]
    fn is_one(self, lb: &[f64], ub: &[f64]) -> bool {
        match self {
            Self::ConstOne => true,
            Self::ConstZero => false,
            Self::Var(c) => lb[c as usize] > 0.5,
            Self::NegVar(c) => ub[c as usize] < 0.5,
        }
    }

    #[inline]
    fn is_zero(self, lb: &[f64], ub: &[f64]) -> bool {
        match self {
            Self::ConstZero => true,
            Self::ConstOne => false,
            Self::Var(c) => ub[c as usize] < 0.5,
            Self::NegVar(c) => lb[c as usize] > 0.5,
        }
    }

    #[inline]
    fn fix_zero(self, lb: &mut [f64], ub: &mut [f64], newly_fixed: &mut Vec<BoundChange>) -> bool {
        match self {
            Self::ConstZero => true,
            Self::ConstOne => false,
            Self::Var(c) => {
                let ci = c as usize;
                if lb[ci] > 0.5 {
                    return false;
                }
                if ub[ci] > 0.5 {
                    ub[ci] = 0.0;
                    newly_fixed.push(BoundChange {
                        col: c,
                        is_lower: false,
                        bound: 0.0,
                        from_rc_fix: false,
                    });
                }
                true
            }
            Self::NegVar(c) => {
                let ci = c as usize;
                if ub[ci] < 0.5 {
                    return false;
                }
                if lb[ci] < 0.5 {
                    lb[ci] = 1.0;
                    newly_fixed.push(BoundChange {
                        col: c,
                        is_lower: true,
                        bound: 1.0,
                        from_rc_fix: false,
                    });
                }
                true
            }
        }
    }

    #[inline]
    fn fix_one(self, lb: &mut [f64], ub: &mut [f64], newly_fixed: &mut Vec<BoundChange>) -> bool {
        self.negate().fix_zero(lb, ub, newly_fixed)
    }
}

#[derive(Debug, Clone)]
pub(super) struct RemappedOrbitope {
    pub(super) blocks: Vec<Vec<SymEntry>>,
    pub(super) num_packing_rows: usize,
}

impl RemappedOrbitope {
    pub(super) fn propagate(
        &self,
        lb: &mut [f64],
        ub: &mut [f64],
        newly_fixed: &mut Vec<BoundChange>,
    ) -> bool {
        let m = self.blocks.len();
        if m < 2 {
            return true;
        }
        let p = self.num_packing_rows;
        if p > 0 {
            let mut min_row = 0usize;
            for blk in &self.blocks {
                let stop = min_row.min(p);
                for &entry in &blk[..stop] {
                    if !entry.fix_zero(lb, ub, newly_fixed) {
                        return false;
                    }
                }
                if min_row >= p {
                    continue;
                }
                if let Some(off) = blk[min_row..p].iter().position(|&e| !e.is_zero(lb, ub)) {
                    min_row = min_row + off + 1;
                } else {
                    min_row = p;
                }
            }
        }
        for i in 0..m {
            for j in (i + 1)..m {
                if !propagate_lex_entries(&self.blocks[i], &self.blocks[j], lb, ub, newly_fixed) {
                    return false;
                }
            }
        }
        true
    }
}

pub(super) fn propagate_lex_entries(
    vec_p: &[SymEntry],
    vec_q: &[SymEntry],
    lb: &mut [f64],
    ub: &mut [f64],
    newly_fixed: &mut Vec<BoundChange>,
) -> bool {
    let len = vec_p.len().min(vec_q.len());
    for t in 0..len {
        let (ep, eq) = (vec_p[t], vec_q[t]);
        let (p_one, p_zero) = (ep.is_one(lb, ub), ep.is_zero(lb, ub));
        let (q_one, q_zero) = (eq.is_one(lb, ub), eq.is_zero(lb, ub));
        if p_one && q_zero {
            return true;
        }
        if p_zero && q_one {
            return false;
        }
        if p_zero && !q_zero {
            if !eq.fix_zero(lb, ub, newly_fixed) {
                return false;
            }
            continue;
        }
        if !p_one && q_one {
            if !ep.fix_one(lb, ub, newly_fixed) {
                return false;
            }
            continue;
        }
        if (p_one && q_one) || (p_zero && q_zero) {
            continue;
        }
        for t2 in (t + 1)..len {
            let (ep2, eq2) = (vec_p[t2], vec_q[t2]);
            let (p2_one, p2_zero) = (ep2.is_one(lb, ub), ep2.is_zero(lb, ub));
            let (q2_one, q2_zero) = (eq2.is_one(lb, ub), eq2.is_zero(lb, ub));
            if (p2_one && q2_one) || (p2_zero && q2_zero) {
                continue;
            }
            if p2_zero
                && q2_one
                && (!ep.fix_one(lb, ub, newly_fixed) || !eq.fix_zero(lb, ub, newly_fixed))
            {
                return false;
            }
            break;
        }
        return true;
    }
    true
}

pub(super) fn remap_lex_block_families(
    families: &[BlockFamily],
    re_map: &PresolveMap,
    re_reduced: &MipProblem,
) -> Vec<RemappedOrbitope> {
    if families.is_empty() {
        return Vec::new();
    }
    let col_map = build_entry_map(re_map, re_reduced);
    let mut out = Vec::new();
    for fam in families {
        let m = fam.blocks.len();
        if m < 2 || fam.blocks[0].is_empty() {
            continue;
        }
        let rows = fam.blocks[0].len();
        let mut valid_prefix = 0usize;
        for t in 0..rows {
            if fam
                .blocks
                .iter()
                .all(|blk| col_map.get(blk[t] as usize).copied().flatten().is_some())
            {
                valid_prefix = t + 1;
            } else {
                break;
            }
        }
        if valid_prefix == 0 {
            continue;
        }
        let mut kept_rows: Vec<usize> = Vec::new();
        for t in 0..valid_prefix {
            let all_zero = fam
                .blocks
                .iter()
                .all(|blk| col_map[blk[t] as usize] == Some(SymEntry::ConstZero));
            let all_one = fam
                .blocks
                .iter()
                .all(|blk| col_map[blk[t] as usize] == Some(SymEntry::ConstOne));
            if !all_zero && !all_one {
                kept_rows.push(t);
            }
        }
        let num_packing = kept_rows
            .iter()
            .take_while(|&&t| t < fam.num_packing_rows)
            .count();
        if kept_rows.is_empty() {
            continue;
        }
        let mut blocks: Vec<Vec<SymEntry>> = Vec::with_capacity(m);
        let mut has_any_var = false;
        let mut last_non_zero = 0usize;
        for blk in &fam.blocks {
            let entries: Vec<SymEntry> = kept_rows
                .iter()
                .filter_map(|&t| col_map[blk[t] as usize])
                .collect();
            if entries.len() != kept_rows.len() {
                blocks.clear();
                break;
            }
            if entries
                .iter()
                .any(|e| matches!(e, SymEntry::Var(_) | SymEntry::NegVar(_)))
            {
                has_any_var = true;
            }
            if entries.iter().any(|&e| e != SymEntry::ConstZero) {
                last_non_zero = blocks.len() + 1;
            }
            blocks.push(entries);
        }
        blocks.truncate(last_non_zero);
        if has_any_var && blocks.len() >= 2 {
            out.push(RemappedOrbitope {
                blocks,
                num_packing_rows: num_packing,
            });
        }
    }
    out
}

pub(super) fn build_entry_map(
    re_map: &PresolveMap,
    re_reduced: &MipProblem,
) -> Vec<Option<SymEntry>> {
    let mut mapped = vec![None; re_map.orig_num_vars];
    for (new_j, &old_c) in re_map.reduced_to_orig.iter().enumerate() {
        if old_c < mapped.len()
            && let Some(v) = re_reduced.vars.get(new_j)
            && v.var_type == VarType::Binary
            && v.lb >= -1e-9
            && v.ub <= 1.0 + 1e-9
        {
            mapped[old_c] = Some(SymEntry::Var(new_j as u32));
        }
    }
    for (old_c, fv) in re_map.fixed_values.iter().enumerate() {
        if let Some(v) = *fv
            && old_c < mapped.len()
        {
            if v.abs() <= 1e-9 {
                mapped[old_c] = Some(SymEntry::ConstZero);
            } else if (v - 1.0).abs() <= 1e-9 {
                mapped[old_c] = Some(SymEntry::ConstOne);
            }
        }
    }
    for op in re_map.postsolve_ops.iter().rev() {
        let PostsolveOp::Linear(sub) = op else {
            continue;
        };
        if sub.elim_orig >= mapped.len() {
            continue;
        }
        if sub.terms.is_empty() {
            if sub.offset.abs() <= 1e-9 {
                mapped[sub.elim_orig] = Some(SymEntry::ConstZero);
            } else if (sub.offset - 1.0).abs() <= 1e-9 {
                mapped[sub.elim_orig] = Some(SymEntry::ConstOne);
            }
        } else if sub.terms.len() == 1 {
            let (dep, coeff) = sub.terms[0];
            if let Some(Some(dep_e)) = mapped.get(dep).copied() {
                if sub.offset.abs() <= 1e-9 && (coeff - 1.0).abs() <= 1e-9 {
                    mapped[sub.elim_orig] = Some(dep_e);
                } else if (sub.offset - 1.0).abs() <= 1e-9 && (coeff + 1.0).abs() <= 1e-9 {
                    mapped[sub.elim_orig] = Some(dep_e.negate());
                }
            }
        }
    }
    mapped
}

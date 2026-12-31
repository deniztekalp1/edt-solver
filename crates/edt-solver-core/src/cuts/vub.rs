use crate::cuts::{VlbInfo, VubInfo};
use crate::lp::LpProblem;
use crate::problem::{MipProblem, VarType};

fn is_bin01_col(reduced: &MipProblem, lp: &LpProblem, col: usize) -> bool {
    matches!(
        reduced.vars[col].var_type,
        VarType::Binary | VarType::Integer
    ) && lp.col_lb[col] >= -1e-9
        && lp.col_ub[col] <= 1.0 + 1e-9
}

fn try_pair_vub_or_vlb(
    reduced: &MipProblem,
    lp: &LpProblem,
    pair: (usize, f64, usize, f64, f64),
    vubs: &mut [Option<VubInfo>],
    vlbs: &mut [Option<VlbInfo>],
) {
    let (cont, a_cont, bin, a_bin, rhs) = pair;
    if reduced.vars[cont].var_type != VarType::Continuous || !is_bin01_col(reduced, lp, bin) {
        return;
    }
    if a_cont > 1e-9 && a_bin < -1e-9 {
        let mut coeff = -a_bin / a_cont;
        if a_cont * coeff < -a_bin {
            coeff = coeff.next_up();
        }
        let mut const_ub = rhs / a_cont;
        if a_cont * const_ub < rhs {
            const_ub = const_ub.next_up();
        }
        if coeff.is_finite()
            && coeff > 1e-9
            && coeff <= 1e9
            && const_ub.is_finite()
            && const_ub.abs() <= 1e9
        {
            let lb = lp.col_lb[cont];
            let anchored = lb.is_finite() && (const_ub - lb).abs() <= 1e-8;
            let replace = vubs[cont].is_none_or(|prev| {
                let prev_anchored = lb.is_finite() && (prev.const_ub - lb).abs() <= 1e-8;
                if anchored && !prev_anchored {
                    true
                } else if !anchored && prev_anchored {
                    false
                } else {
                    coeff < prev.coeff
                }
            });
            if replace {
                vubs[cont] = Some(VubInfo {
                    bin_col: bin,
                    coeff,
                    const_ub,
                });
            }
        }
    } else if a_cont < -1e-9 && a_bin.abs() > 1e-9 {
        let p = -a_cont;
        let mut coeff = a_bin / p;
        if p * coeff > a_bin {
            coeff = coeff.next_down();
        }
        let mut const_lb = -rhs / p;
        if p * const_lb > -rhs {
            const_lb = const_lb.next_down();
        }
        if coeff.is_finite()
            && coeff.abs() > 1e-9
            && coeff.abs() <= 1e9
            && const_lb.is_finite()
            && const_lb.abs() <= 1e9
        {
            let mid = const_lb + 0.5 * coeff;
            let replace =
                vlbs[cont].is_none_or(|prev| mid > prev.const_lb + 0.5 * prev.coeff + 1e-9);
            if replace {
                vlbs[cont] = Some(VlbInfo {
                    bin_col: bin,
                    coeff,
                    const_lb,
                });
            }
        }
    }
}

fn detect_multivar_vubs_on_row(
    reduced: &MipProblem,
    lp: &LpProblem,
    start: usize,
    end: usize,
    side: (f64, f64),
    vubs: &mut [Option<VubInfo>],
) {
    let (sign, rhs) = side;
    if !rhs.is_finite() || rhs.abs() > 1e9 {
        return;
    }
    let mut bin_term: Option<(usize, f64)> = None;
    for pos in start..end {
        let c = lp.row_cols[pos];
        let a = sign * lp.row_vals[pos];
        if a.abs() <= 1e-12 {
            continue;
        }
        if a < -1e-9 && is_bin01_col(reduced, lp, c) {
            if bin_term.is_some() {
                return;
            }
            bin_term = Some((c, -a));
        } else if !(a > 1e-9
            && reduced.vars[c].var_type == VarType::Continuous
            && lp.col_lb[c].is_finite())
        {
            return;
        }
    }
    let Some((bin, cap_b)) = bin_term else {
        return;
    };
    for pos in start..end {
        let c = lp.row_cols[pos];
        let a = sign * lp.row_vals[pos];
        if a <= 1e-9 || reduced.vars[c].var_type != VarType::Continuous {
            continue;
        }
        let mut rem_rhs = rhs;
        let mut err_acc = rhs.abs();
        for pos2 in start..end {
            if pos2 == pos {
                continue;
            }
            let c2 = lp.row_cols[pos2];
            let a2 = sign * lp.row_vals[pos2];
            if a2 <= 1e-9 {
                continue;
            }
            let term = a2 * lp.col_lb[c2];
            rem_rhs -= term;
            err_acc += term.abs();
        }
        if err_acc > 0.0 && rem_rhs != 0.0 {
            rem_rhs += 4.0 * f64::EPSILON * err_acc;
        }
        let mut coeff = cap_b / a;
        if a * coeff < cap_b {
            coeff = coeff.next_up();
        }
        let mut const_ub = rem_rhs / a;
        if a * const_ub < rem_rhs {
            const_ub = const_ub.next_up();
        }
        if coeff.is_finite()
            && coeff > 1e-9
            && coeff <= 1e9
            && const_ub.is_finite()
            && const_ub.abs() <= 1e9
        {
            let lb = lp.col_lb[c];
            let anchored = lb.is_finite() && (const_ub - lb).abs() <= 1e-8;
            let replace = vubs[c].is_none_or(|prev| {
                let prev_anchored = lb.is_finite() && (prev.const_ub - lb).abs() <= 1e-8;
                if prev_anchored && !anchored {
                    return false;
                }
                const_ub <= prev.const_ub + 1e-9
                    && coeff + const_ub < prev.coeff + prev.const_ub - 1e-9
            });
            if replace {
                vubs[c] = Some(VubInfo {
                    bin_col: bin,
                    coeff,
                    const_ub,
                });
            }
        }
    }
}

pub(super) fn detect_vubs_and_vlbs_in_prefix(
    reduced: &MipProblem,
    lp: &LpProblem,
    orig_num_rows: usize,
) -> (Vec<Option<VubInfo>>, Vec<Option<VlbInfo>>) {
    let mut vubs: Vec<Option<VubInfo>> = vec![None; lp.num_cols];
    let mut vlbs: Vec<Option<VlbInfo>> = vec![None; lp.num_cols];

    for r in 0..orig_num_rows.min(lp.num_rows) {
        let start = lp.row_starts[r];
        let end = lp.row_starts[r + 1];
        let len = end - start;
        if len == 2 {
            let c0 = lp.row_cols[start];
            let a0 = lp.row_vals[start];
            let c1 = lp.row_cols[start + 1];
            let a1 = lp.row_vals[start + 1];
            if lp.row_rhs[r].is_finite() {
                try_pair_vub_or_vlb(
                    reduced,
                    lp,
                    (c0, a0, c1, a1, lp.row_rhs[r]),
                    &mut vubs,
                    &mut vlbs,
                );
                try_pair_vub_or_vlb(
                    reduced,
                    lp,
                    (c1, a1, c0, a0, lp.row_rhs[r]),
                    &mut vubs,
                    &mut vlbs,
                );
            }
            if lp.row_lhs[r].is_finite() {
                try_pair_vub_or_vlb(
                    reduced,
                    lp,
                    (c0, -a0, c1, -a1, -lp.row_lhs[r]),
                    &mut vubs,
                    &mut vlbs,
                );
                try_pair_vub_or_vlb(
                    reduced,
                    lp,
                    (c1, -a1, c0, -a0, -lp.row_lhs[r]),
                    &mut vubs,
                    &mut vlbs,
                );
            }
        } else if (3..=32).contains(&len) {
            detect_multivar_vubs_on_row(reduced, lp, start, end, (1.0, lp.row_rhs[r]), &mut vubs);
            detect_multivar_vubs_on_row(reduced, lp, start, end, (-1.0, -lp.row_lhs[r]), &mut vubs);
        }
    }

    (vubs, vlbs)
}

use crate::lp::LpProblem;
use crate::problem::{MipProblem, VarType};

pub(super) const HALF_ROW_TOL: f64 = 5e-7;
pub(super) const COEFF_EPS: f64 = 1e-12;
pub(super) const MAX_VAR_MAG: f64 = 1e12;
pub(super) const MAX_WEIGHT: f64 = 1e8;
const BOUND_EPS: f64 = 1e-12;

#[derive(Debug, Clone, Copy)]
pub(super) struct SplitMix64(u64);

impl SplitMix64 {
    pub(super) const fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    #[inline]
    pub(super) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub(super) fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }
}

#[derive(Debug)]
pub(super) struct HalfRowModel {
    pub(super) num_cols: usize,
    pub(super) num_rows: usize,
    pub(super) lb: Vec<f64>,
    pub(super) ub: Vec<f64>,
    pub(super) is_int: Vec<bool>,
    pub(super) is_fixed: Vec<bool>,
    pub(super) has_continuous: bool,
    pub(super) cost: Vec<f64>,
    pub(super) obj_offset: f64,
    pub(super) max_abs_cost: f64,
    pub(super) obj_vars: Vec<usize>,
    pub(super) rhs: Vec<f64>,
    pub(super) row_starts: Vec<usize>,
    pub(super) row_cols: Vec<usize>,
    pub(super) row_vals: Vec<f64>,
    pub(super) col_starts: Vec<usize>,
    pub(super) col_rows: Vec<usize>,
    pub(super) col_vals: Vec<f64>,
}

impl HalfRowModel {
    pub(super) fn from_lp(reduced: &MipProblem, lp: &LpProblem) -> Option<Self> {
        let num_cols = lp.num_cols;
        if num_cols == 0 || lp.num_rows == 0 || reduced.num_vars() != num_cols {
            return None;
        }
        let mut is_int = Vec::with_capacity(num_cols);
        let mut is_fixed = Vec::with_capacity(num_cols);
        let mut obj_vars = Vec::new();
        let mut has_continuous = false;
        let mut max_abs_cost = 1.0_f64;

        for j in 0..num_cols {
            let (l, u) = (lp.col_lb[j], lp.col_ub[j]);
            if l.is_finite() && u.is_finite() && l > u + 1e-9 {
                return None;
            }
            let int_j = matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer);
            has_continuous |= !int_j;
            let fixed_j = l.is_finite() && u.is_finite() && (u - l).abs() <= BOUND_EPS;
            let c = lp.obj[j];
            max_abs_cost = max_abs_cost.max(c.abs());
            if !fixed_j && c.abs() > COEFF_EPS {
                obj_vars.push(j);
            }
            is_int.push(int_j);
            is_fixed.push(fixed_j);
        }

        let mut csr = HalfRowCsrBuilder::with_capacity(num_cols, lp.num_rows, lp.row_vals.len());
        for r in 0..lp.num_rows {
            let (s, e) = (lp.row_starts[r], lp.row_starts[r + 1]);
            if s == e {
                continue;
            }
            if lp.row_rhs[r].is_finite() {
                csr.push_row(&lp.row_cols[s..e], &lp.row_vals[s..e], 1.0, lp.row_rhs[r]);
            }
            if lp.row_lhs[r].is_finite() {
                csr.push_row(&lp.row_cols[s..e], &lp.row_vals[s..e], -1.0, -lp.row_lhs[r]);
            }
        }

        let num_rows = csr.rhs.len();
        if num_rows == 0 {
            return None;
        }
        let (col_starts, col_rows, col_vals) = csr.build_csc(num_cols, num_rows);

        Some(Self {
            num_cols,
            num_rows,
            lb: lp.col_lb.clone(),
            ub: lp.col_ub.clone(),
            is_int,
            is_fixed,
            has_continuous,
            cost: lp.obj.clone(),
            obj_offset: lp.min_obj_offset,
            max_abs_cost,
            obj_vars,
            rhs: csr.rhs,
            row_starts: csr.row_starts,
            row_cols: csr.row_cols,
            row_vals: csr.row_vals,
            col_starts,
            col_rows,
            col_vals,
        })
    }
}

struct HalfRowCsrBuilder {
    rhs: Vec<f64>,
    row_starts: Vec<usize>,
    row_cols: Vec<usize>,
    row_vals: Vec<f64>,
    col_counts: Vec<usize>,
}

impl HalfRowCsrBuilder {
    fn with_capacity(num_cols: usize, orig_rows: usize, orig_nnz: usize) -> Self {
        let mut row_starts = Vec::with_capacity(orig_rows * 2 + 1);
        row_starts.push(0);
        Self {
            rhs: Vec::with_capacity(orig_rows * 2),
            row_starts,
            row_cols: Vec::with_capacity(orig_nnz * 2),
            row_vals: Vec::with_capacity(orig_nnz * 2),
            col_counts: vec![0usize; num_cols],
        }
    }

    fn push_row(&mut self, cols: &[usize], vals: &[f64], sign: f64, bound: f64) {
        let before = self.row_cols.len();
        for (&c, &v) in cols.iter().zip(vals.iter()) {
            let coeff = sign * v;
            if coeff.abs() > COEFF_EPS {
                self.row_cols.push(c);
                self.row_vals.push(coeff);
                self.col_counts[c] += 1;
            }
        }
        if self.row_cols.len() > before {
            self.rhs.push(bound);
            self.row_starts.push(self.row_cols.len());
        }
    }

    fn build_csc(&self, num_cols: usize, num_rows: usize) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let mut col_starts = Vec::with_capacity(num_cols + 1);
        let mut acc = 0usize;
        col_starts.push(0);
        for &cnt in &self.col_counts {
            acc += cnt;
            col_starts.push(acc);
        }
        let mut col_rows = vec![0usize; acc];
        let mut col_vals = vec![0.0_f64; acc];
        let mut cursor = col_starts[..num_cols].to_vec();
        for r in 0..num_rows {
            for pos in self.row_starts[r]..self.row_starts[r + 1] {
                let c = self.row_cols[pos];
                let dst = cursor[c];
                col_rows[dst] = r;
                col_vals[dst] = self.row_vals[pos];
                cursor[c] = dst + 1;
            }
        }
        (col_starts, col_rows, col_vals)
    }
}

#[inline]
pub(super) fn strict_obj_target(min_obj: f64) -> f64 {
    min_obj - 1e-5 * (1.0 + min_obj.abs())
}

#[inline]
pub(super) fn clamp_bounds(val: f64, lb: f64, ub: f64) -> f64 {
    let mut v = val;
    if lb.is_finite() && v < lb {
        v = lb;
    }
    if ub.is_finite() && v > ub {
        v = ub;
    }
    v
}

#[inline]
pub(super) fn snap_to_domain(raw: f64, lb: f64, ub: f64, is_int: bool) -> f64 {
    let mut v = if raw.is_finite() && raw.abs() <= MAX_VAR_MAG {
        raw
    } else {
        0.0
    };
    v = clamp_bounds(v, lb, ub);
    if is_int {
        let r = clamp_bounds(v.round(), lb, ub);
        if lb.is_finite() && r < lb - 1e-9 {
            v = clamp_bounds(lb.ceil(), lb, ub);
        } else if ub.is_finite() && r > ub + 1e-9 {
            v = clamp_bounds(ub.floor(), lb, ub);
        } else {
            v = r;
        }
    }
    if v.is_finite() && v.abs() <= MAX_VAR_MAG {
        v
    } else {
        clamp_bounds(0.0, lb, ub)
    }
}

pub(super) fn restart_cost_seed(lb: f64, ub: f64, cost: f64, rng: &mut SplitMix64) -> f64 {
    if rng.gen_range(4) == 0 && lb.is_finite() && ub.is_finite() && (ub - lb) <= 1e6 {
        let frac = (rng.next_u64() & 0xFFFF) as f64 / 65535.0;
        return lb + frac * (ub - lb);
    }
    if cost > COEFF_EPS && lb.is_finite() {
        lb
    } else if cost < -COEFF_EPS && ub.is_finite() {
        ub
    } else {
        0.0
    }
}

pub(super) fn restart_random_seed(
    lb: f64,
    ub: f64,
    init_v: Option<f64>,
    rng: &mut SplitMix64,
) -> f64 {
    if lb.is_finite() && ub.is_finite() && (ub - lb) <= 1e6 {
        let frac = (rng.next_u64() & 0xFFFF) as f64 / 65535.0;
        lb + frac * (ub - lb)
    } else {
        init_v.unwrap_or(0.0)
    }
}

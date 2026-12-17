//! Exact reverse-order postsolve map reconstructing original-space solutions from reduced space.

/// Linear variable substitution `x[elim_orig] = offset + sum_k (coeff_k * x[col_k])`
/// recorded during presolve for exact reverse-order postsolve reconstruction.
#[derive(Debug, Clone)]
pub struct LinearSub {
    pub elim_orig: usize,
    pub offset: f64,
    pub terms: Vec<(usize, f64)>,
}

/// Single reversible postsolve operation replayed in reverse chronological order.
#[derive(Debug, Clone)]
pub enum PostsolveOp {
    /// Linear variable substitution `x[elim_orig] = offset + sum_k (coeff_k * x[col_k])`.
    Linear(LinearSub),
    /// Reverses a parallel-column merge `z = x[keep_orig] + scale * x[drop_orig]` (`scale > 0`).
    ParallelColSplit {
        keep_orig: usize,
        drop_orig: usize,
        scale: f64,
        keep_lb: f64,
        keep_ub: f64,
        drop_lb: f64,
        drop_ub: f64,
        is_int: bool,
    },
}

/// Exact mapping from presolved variable indices back to original `MipProblem` variable space.
#[derive(Debug, Clone)]
pub struct PresolveMap {
    pub orig_num_vars: usize,
    /// For each variable in the reduced problem, its original column index.
    pub reduced_to_orig: Vec<usize>,
    /// For each original variable, `Some(val)` if fixed during presolve, else `None`.
    pub fixed_values: Vec<Option<f64>>,
    /// Ordered postsolve operations replayed in reverse during solution reconstruction.
    pub postsolve_ops: Vec<PostsolveOp>,
}

fn split_parallel_value(
    z: f64,
    scale: f64,
    keep_b: (f64, f64),
    drop_b: (f64, f64),
    is_int: bool,
) -> (f64, f64) {
    let (kl, ku) = keep_b;
    let (dl, du) = drop_b;
    let x1 = if kl.is_finite() && ku.is_finite() && dl.is_finite() && du.is_finite() {
        kl.max(z - scale * du).clamp(kl, ku)
    } else if ku.is_infinite() && dl.is_finite() {
        (z - scale * dl).max(kl)
    } else if kl.is_infinite() && du.is_finite() {
        (z - scale * du).min(ku)
    } else if kl.is_finite() && ku.is_finite() {
        kl
    } else if dl.is_finite() {
        z - scale * dl
    } else if du.is_finite() {
        z - scale * du
    } else {
        z
    };
    let x1 = if is_int {
        x1.round().clamp(kl, ku)
    } else {
        x1.clamp(kl, ku)
    };
    let mut x2 = (z - x1) / scale;
    if is_int {
        x2 = x2.round();
    }
    x2 = x2.clamp(dl, du);
    (x1, x2)
}

impl PresolveMap {
    /// Reconstructs a full original-space solution vector from a reduced-space vector.
    #[must_use]
    pub fn unmap_solution(&self, reduced_vals: &[f64]) -> Vec<f64> {
        let mut orig = vec![0.0_f64; self.orig_num_vars];
        for (j, fixed) in self.fixed_values.iter().enumerate() {
            if let Some(val) = fixed {
                orig[j] = *val;
            }
        }
        for (&orig_j, &val) in self.reduced_to_orig.iter().zip(reduced_vals.iter()) {
            orig[orig_j] = val;
        }
        for op in self.postsolve_ops.iter().rev() {
            match op {
                PostsolveOp::Linear(sub) => {
                    let mut val = sub.offset;
                    for &(col, coeff) in &sub.terms {
                        val += coeff * orig[col];
                    }
                    orig[sub.elim_orig] = val;
                }
                &PostsolveOp::ParallelColSplit {
                    keep_orig,
                    drop_orig,
                    scale,
                    keep_lb,
                    keep_ub,
                    drop_lb,
                    drop_ub,
                    is_int,
                } => {
                    let (x1, x2) = split_parallel_value(
                        orig[keep_orig],
                        scale,
                        (keep_lb, keep_ub),
                        (drop_lb, drop_ub),
                        is_int,
                    );
                    orig[keep_orig] = x1;
                    orig[drop_orig] = x2;
                }
            }
        }
        orig
    }

    /// Composes `self` (outer `orig -> mid`) with `inner` (`mid -> reduced`) into `orig -> reduced`.
    #[must_use]
    pub fn compose(&self, inner: &Self) -> Self {
        let reduced_to_orig: Vec<usize> = inner
            .reduced_to_orig
            .iter()
            .map(|&mid_j| self.reduced_to_orig[mid_j])
            .collect();
        let mut fixed_values = self.fixed_values.clone();
        for (mid_j, fixed) in inner.fixed_values.iter().enumerate() {
            if let Some(val) = fixed {
                fixed_values[self.reduced_to_orig[mid_j]] = Some(*val);
            }
        }
        let mut postsolve_ops = self.postsolve_ops.clone();
        for op in &inner.postsolve_ops {
            let mapped = match op {
                PostsolveOp::Linear(sub) => PostsolveOp::Linear(LinearSub {
                    elim_orig: self.reduced_to_orig[sub.elim_orig],
                    offset: sub.offset,
                    terms: sub
                        .terms
                        .iter()
                        .map(|&(c, w)| (self.reduced_to_orig[c], w))
                        .collect(),
                }),
                &PostsolveOp::ParallelColSplit {
                    keep_orig,
                    drop_orig,
                    scale,
                    keep_lb,
                    keep_ub,
                    drop_lb,
                    drop_ub,
                    is_int,
                } => PostsolveOp::ParallelColSplit {
                    keep_orig: self.reduced_to_orig[keep_orig],
                    drop_orig: self.reduced_to_orig[drop_orig],
                    scale,
                    keep_lb,
                    keep_ub,
                    drop_lb,
                    drop_ub,
                    is_int,
                },
            };
            postsolve_ops.push(mapped);
        }
        Self {
            orig_num_vars: self.orig_num_vars,
            reduced_to_orig,
            fixed_values,
            postsolve_ops,
        }
    }
}

//! Deterministic builders for unit-cost binary bin-packing test fixtures.

use edt_solver_core::index::ColIdx;
use edt_solver_core::presolve::PresolveMap;
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub fn next_range(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

pub fn bin_var(name: String, obj: f64) -> Variable {
    Variable {
        name,
        var_type: VarType::Binary,
        lb: 0.0,
        ub: 1.0,
        obj,
    }
}

/// Builds a unit-cost binary bin-packing `MipProblem` from item weights, capacity,
/// and per-item eligible bin lists. Optionally writes odd bins as `RowSense::Ge`.
pub fn build_packing_problem(
    name: &str,
    capacity: f64,
    weights: &[f64],
    num_bins: usize,
    eligible: &[Vec<usize>],
    mix_ge_rows: bool,
) -> MipProblem {
    let mut vars = Vec::new();
    let mut open_cols = Vec::with_capacity(num_bins);
    for b in 0..num_bins {
        open_cols.push(vars.len());
        vars.push(bin_var(format!("y_{b}"), 1.0));
    }

    let mut bin_entries: Vec<Vec<(ColIdx, f64)>> = vec![Vec::new(); num_bins];
    let mut rows = Vec::with_capacity(weights.len() + num_bins);

    for (i, (&w, bins)) in weights.iter().zip(eligible.iter()).enumerate() {
        let mut cols = Vec::with_capacity(bins.len());
        let mut vals = Vec::with_capacity(bins.len());
        for &b in bins {
            let col = vars.len();
            vars.push(bin_var(format!("x_{i}_{b}"), 0.0));
            cols.push(ColIdx(col as u32));
            vals.push(1.0);
            bin_entries[b].push((ColIdx(col as u32), w));
        }
        rows.push(ConstraintRow {
            name: format!("item_{i}"),
            sense: RowSense::Eq,
            lhs: 1.0,
            rhs: 1.0,
            cols,
            vals,
        });
    }

    for (b, entries) in bin_entries.into_iter().enumerate() {
        let use_ge = mix_ge_rows && b % 2 == 1;
        let mut cols = Vec::with_capacity(entries.len() + 1);
        let mut vals = Vec::with_capacity(entries.len() + 1);
        for (c, w) in entries {
            cols.push(c);
            vals.push(if use_ge { -w } else { w });
        }
        cols.push(ColIdx(open_cols[b] as u32));
        vals.push(if use_ge { capacity } else { -capacity });
        rows.push(ConstraintRow {
            name: format!("cap_{b}"),
            sense: if use_ge { RowSense::Ge } else { RowSense::Le },
            lhs: if use_ge { 0.0 } else { f64::NEG_INFINITY },
            rhs: if use_ge { f64::INFINITY } else { 0.0 },
            cols,
            vals,
        });
    }

    MipProblem::new(
        name.to_string(),
        "obj".to_string(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
}

pub fn build_complete_packing(
    name: &str,
    capacity: f64,
    weights: &[f64],
    num_bins: usize,
) -> MipProblem {
    let eligible: Vec<Vec<usize>> = (0..weights.len())
        .map(|_| (0..num_bins).collect())
        .collect();
    build_packing_problem(name, capacity, weights, num_bins, &eligible, false)
}

pub fn identity_map(prob: &MipProblem) -> PresolveMap {
    let n = prob.num_vars();
    PresolveMap {
        orig_num_vars: n,
        reduced_to_orig: (0..n).collect(),
        fixed_values: vec![None; n],
        postsolve_ops: Vec::new(),
    }
}

/// Builds a planted-feasible sparse-eligibility packing instance (~50% absent edges)
/// where every item is eligible for its planted bin plus a deterministic sparse subset
/// of the remaining bins.
pub fn build_planted_sparse_instance(rng: &mut Rng, id: usize) -> MipProblem {
    let capacity = 20.0;
    let num_planted = 6 + rng.next_range(5);
    let total_bins = num_planted + 4;
    let mut weights = Vec::new();
    let mut eligible = Vec::new();

    for b in 0..num_planted {
        let mut rem = 20usize;
        while rem >= 5 {
            let max_w = rem.min(11);
            let w = 4 + rng.next_range(max_w - 3);
            if w > rem {
                break;
            }
            rem -= w;
            let mut bins = vec![b];
            for other in 0..total_bins {
                if other != b && rng.next_range(2) == 0 {
                    bins.push(other);
                }
            }
            bins.sort_unstable();
            weights.push(w as f64);
            eligible.push(bins);
        }
    }

    // Ensure every bin has at least one incident edge so it is a valid capacity row.
    for b in 0..total_bins {
        let has_edge = eligible.iter().any(|bins| bins.contains(&b));
        if !has_edge {
            let item = b % eligible.len();
            eligible[item].push(b);
            eligible[item].sort_unstable();
        }
    }

    build_packing_problem(
        &format!("sparse_{id}"),
        capacity,
        &weights,
        total_bins,
        &eligible,
        id % 2 == 1,
    )
}

//! Shared generators, brute-force oracle, and permutation/anonymization helpers for `target_reform` tests.

use edt_solver_core::index::ColIdx;
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn gen_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

pub type CrossBoundSpec = (Vec<(usize, usize)>, Option<i64>, Option<i64>);
pub type PairMeetSpec = (usize, usize, Vec<(usize, usize)>);

/// Specification for a small structured common-target MIP solvable by brute force.
#[derive(Debug, Clone)]
pub struct SmallSpec {
    pub num_blocks: usize,
    pub block_sizes: Vec<usize>,
    pub obj_sense: ObjSense,
    pub target_obj: f64,
    pub obj_offset: f64,
    pub target_lb: f64,
    pub target_ub: f64,
    pub local_windows: Vec<Vec<(Vec<usize>, i64)>>,
    pub fixed_ones: Vec<(usize, usize)>,
    pub fixed_zeros: Vec<(usize, usize)>,
    pub cross_bounds: Vec<CrossBoundSpec>,
    pub pair_meets: Vec<PairMeetSpec>,
    pub min_target_mode: bool,
}

fn append_small_pair_aux(
    vars: &mut Vec<Variable>,
    rows: &mut Vec<ConstraintRow>,
    block_cols: &[Vec<usize>],
    pair_meets: &[PairMeetSpec],
) {
    let mut parent_ys: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (pi, (u, v, pairs)) in pair_meets.iter().enumerate() {
        let z_col = vars.len();
        vars.push(Variable {
            name: format!("z_{pi}"),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj: 0.0,
        });
        rows.push(ConstraintRow {
            name: format!("z_force_{pi}"),
            sense: RowSense::Ge,
            lhs: 1.0,
            rhs: f64::INFINITY,
            cols: vec![ColIdx(z_col as u32)],
            vals: vec![1.0],
        });
        let mut s_cols = vec![ColIdx(z_col as u32)];
        let mut s_vals = vec![1.0];
        for &(lu, lv) in pairs {
            let y_col = vars.len();
            vars.push(Variable {
                name: format!("y_{pi}_{lu}_{lv}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            });
            s_cols.push(ColIdx(y_col as u32));
            s_vals.push(-1.0);
            parent_ys.entry((*u, lu)).or_default().push(y_col);
            parent_ys.entry((*v, lv)).or_default().push(y_col);
        }
        rows.push(ConstraintRow {
            name: format!("z_sum_{pi}"),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 0.0,
            cols: s_cols,
            vals: s_vals,
        });
    }
    for ((b, l), ys) in parent_ys {
        for (yi, y_col) in ys.into_iter().enumerate() {
            rows.push(ConstraintRow {
                name: format!("par_{b}_{l}_{yi}"),
                sense: RowSense::Ge,
                lhs: 0.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(block_cols[b][l] as u32), ColIdx(y_col as u32)],
                vals: vec![1.0, -1.0],
            });
        }
    }
}

fn append_small_cross_rows(
    rows: &mut Vec<ConstraintRow>,
    block_cols: &[Vec<usize>],
    cross_bounds: &[CrossBoundSpec],
) {
    for (ci, (terms, lhs, rhs)) in cross_bounds.iter().enumerate() {
        let cols: Vec<ColIdx> = terms
            .iter()
            .map(|&(b, l)| ColIdx(block_cols[b][l] as u32))
            .collect();
        let vals = vec![1.0; cols.len()];
        if let Some(ub) = rhs {
            rows.push(ConstraintRow {
                name: format!("cross_le_{ci}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: *ub as f64,
                cols: cols.clone(),
                vals: vals.clone(),
            });
        }
        if let Some(lb) = lhs {
            rows.push(ConstraintRow {
                name: format!("cross_ge_{ci}"),
                sense: RowSense::Ge,
                lhs: *lb as f64,
                rhs: f64::INFINITY,
                cols,
                vals,
            });
        }
    }
}

/// Builds a `MipProblem` from [`SmallSpec`] with optional auxiliary variables for `pair_meets`.
#[must_use]
pub fn build_small_common_target_mip(name: &str, spec: &SmallSpec) -> MipProblem {
    let mut vars = Vec::new();
    let mut rows = Vec::new();

    let t_col = 0usize;
    vars.push(Variable {
        name: "t_var".to_string(),
        var_type: VarType::Integer,
        lb: spec.target_lb,
        ub: spec.target_ub,
        obj: spec.target_obj,
    });

    let mut block_cols: Vec<Vec<usize>> = Vec::with_capacity(spec.num_blocks);
    for (b, &bsz) in spec.block_sizes.iter().enumerate().take(spec.num_blocks) {
        let mut cols = Vec::with_capacity(bsz);
        for j in 0..bsz {
            let idx = vars.len();
            vars.push(Variable {
                name: format!("x_{b}_{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            });
            cols.push(idx);
        }
        let mut r_cols = vec![ColIdx(t_col as u32)];
        let mut r_vals = vec![1.0];
        for &c in &cols {
            r_cols.push(ColIdx(c as u32));
            r_vals.push(-1.0);
        }
        rows.push(ConstraintRow {
            name: format!("target_{b}"),
            sense: RowSense::Eq,
            lhs: 0.0,
            rhs: 0.0,
            cols: r_cols,
            vals: r_vals,
        });
        block_cols.push(cols);
    }

    for (b, windows) in spec.local_windows.iter().enumerate() {
        for (wi, (locs, rhs)) in windows.iter().enumerate() {
            let cols: Vec<ColIdx> = locs
                .iter()
                .map(|&l| ColIdx(block_cols[b][l] as u32))
                .collect();
            let vals = vec![1.0; cols.len()];
            let (sense, lhs, rhs_f) = if spec.min_target_mode {
                (RowSense::Ge, *rhs as f64, f64::INFINITY)
            } else {
                (RowSense::Le, f64::NEG_INFINITY, *rhs as f64)
            };
            rows.push(ConstraintRow {
                name: format!("loc_{b}_{wi}"),
                sense,
                lhs,
                rhs: rhs_f,
                cols,
                vals,
            });
        }
    }

    for (fi, &(b, l)) in spec.fixed_ones.iter().enumerate() {
        rows.push(ConstraintRow {
            name: format!("fix1_{fi}"),
            sense: RowSense::Eq,
            lhs: 1.0,
            rhs: 1.0,
            cols: vec![ColIdx(block_cols[b][l] as u32)],
            vals: vec![1.0],
        });
    }
    for &(b, l) in &spec.fixed_zeros {
        vars[block_cols[b][l]].ub = 0.0;
    }

    append_small_cross_rows(&mut rows, &block_cols, &spec.cross_bounds);
    append_small_pair_aux(&mut vars, &mut rows, &block_cols, &spec.pair_meets);

    MipProblem::new(
        name.to_string(),
        "obj".to_string(),
        spec.obj_sense,
        spec.obj_offset,
        vars,
        rows,
    )
}

/// Brute-force exact oracle for [`SmallSpec`] returning optimal canonical objective (`None` if infeasible).
#[must_use]
pub fn brute_force_optimal_obj(spec: &SmallSpec) -> Option<f64> {
    let min_t = spec.target_lb.ceil() as i64;
    let max_t = spec.target_ub.floor() as i64;
    let max_block = *spec.block_sizes.iter().max()?;
    let lo_t = min_t.max(0);
    let hi_t = max_t.min(i64::try_from(max_block).unwrap_or(i64::MAX));

    let mut best_min: Option<f64> = None;
    for t in lo_t..=hi_t {
        // Valid masks per block at cardinality `t`.
        let mut block_masks: Vec<Vec<u32>> = Vec::with_capacity(spec.num_blocks);
        for b in 0..spec.num_blocks {
            let n = spec.block_sizes[b];
            let mut masks = Vec::new();
            for m in 0_u32..(1_u32 << n) {
                if i64::from(m.count_ones()) != t {
                    continue;
                }
                let f1_ok = spec
                    .fixed_ones
                    .iter()
                    .filter(|&&(fb, _)| fb == b)
                    .all(|&(_, fl)| ((m >> fl) & 1) == 1);
                let f0_ok = spec
                    .fixed_zeros
                    .iter()
                    .filter(|&&(fb, _)| fb == b)
                    .all(|&(_, fl)| ((m >> fl) & 1) == 0);
                if !f1_ok || !f0_ok {
                    continue;
                }
                let loc_ok = spec.local_windows[b].iter().all(|(locs, rhs)| {
                    let s: i64 = locs.iter().map(|&l| i64::from((m >> l) & 1)).sum();
                    if spec.min_target_mode {
                        s >= *rhs
                    } else {
                        s <= *rhs
                    }
                });
                if loc_ok {
                    masks.push(m);
                }
            }
            block_masks.push(masks);
        }
        if block_masks.iter().any(Vec::is_empty) {
            continue;
        }
        let mut chosen = vec![0_u32; spec.num_blocks];
        if brute_dfs(0, &block_masks, spec, &mut chosen) {
            let raw_obj = spec.target_obj * (t as f64) + spec.obj_offset;
            let min_val = match spec.obj_sense {
                ObjSense::Minimize => raw_obj,
                ObjSense::Maximize => -raw_obj,
            };
            best_min = Some(best_min.map_or(min_val, |prev| prev.min(min_val)));
        }
    }
    best_min.map(|mv| match spec.obj_sense {
        ObjSense::Minimize => mv,
        ObjSense::Maximize => -mv,
    })
}

fn brute_dfs(b: usize, block_masks: &[Vec<u32>], spec: &SmallSpec, chosen: &mut [u32]) -> bool {
    if b == spec.num_blocks {
        let cross_ok = spec.cross_bounds.iter().all(|(terms, lhs, rhs)| {
            let s: i64 = terms
                .iter()
                .map(|&(bb, ll)| i64::from((chosen[bb] >> ll) & 1))
                .sum();
            lhs.is_none_or(|lb| s >= lb) && rhs.is_none_or(|ub| s <= ub)
        });
        if !cross_ok {
            return false;
        }
        return spec.pair_meets.iter().all(|(u, v, pairs)| {
            pairs
                .iter()
                .any(|&(lu, lv)| ((chosen[*u] >> lu) & 1) == 1 && ((chosen[*v] >> lv) & 1) == 1)
        });
    }
    for &m in &block_masks[b] {
        chosen[b] = m;
        if brute_dfs(b + 1, block_masks, spec, chosen) {
            return true;
        }
    }
    false
}

/// Randomly permutes all columns and rows and replaces every name with anonymous `v_i` / `r_j`.
#[must_use]
pub fn permute_and_anonymize_mip(prob: &MipProblem, seed: u64) -> MipProblem {
    let mut rng = Rng::new(seed);
    let n = prob.num_vars();
    let m = prob.num_rows();
    let mut col_perm: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut col_perm);
    let mut old_to_new_col = vec![0usize; n];
    for (new_idx, &old_idx) in col_perm.iter().enumerate() {
        old_to_new_col[old_idx] = new_idx;
    }

    let mut row_perm: Vec<usize> = (0..m).collect();
    rng.shuffle(&mut row_perm);

    let vars: Vec<Variable> = col_perm
        .iter()
        .enumerate()
        .map(|(new_i, &old_i)| {
            let mut v = prob.vars[old_i].clone();
            v.name = format!("anon_v{new_i}");
            v
        })
        .collect();

    let rows: Vec<ConstraintRow> = row_perm
        .iter()
        .enumerate()
        .map(|(new_r, &old_r)| {
            let orig = &prob.rows[old_r];
            let mut pairs: Vec<(ColIdx, f64)> = orig
                .cols
                .iter()
                .zip(orig.vals.iter())
                .map(|(&c, &val)| (ColIdx(old_to_new_col[c.as_usize()] as u32), val))
                .collect();
            rng.shuffle(&mut pairs);
            let (cols, vals): (Vec<ColIdx>, Vec<f64>) = pairs.into_iter().unzip();
            ConstraintRow {
                name: format!("anon_r{new_r}"),
                sense: orig.sense,
                lhs: orig.lhs,
                rhs: orig.rhs,
                cols,
                vals,
            }
        })
        .collect();

    MipProblem::new(
        "anon_mip".to_string(),
        "anon_obj".to_string(),
        prob.obj_sense,
        prob.obj_offset,
        vars,
        rows,
    )
}

fn append_cyclic_pair_aux(
    vars: &mut Vec<Variable>,
    rows: &mut Vec<ConstraintRow>,
    x: &[Vec<usize>],
    d: usize,
) {
    let w = x.len();
    for u in 0..w {
        for v in (u + 1)..w {
            let z_col = vars.len();
            vars.push(Variable {
                name: format!("z_{u}_{v}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            });
            rows.push(ConstraintRow {
                name: format!("zf_{u}_{v}"),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(z_col as u32)],
                vals: vec![1.0],
            });
            let mut s_cols = vec![ColIdx(z_col as u32)];
            let mut s_vals = vec![1.0];
            for di in 0..d {
                let y_col = vars.len();
                vars.push(Variable {
                    name: format!("y_{u}_{v}_{di}"),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 0.0,
                });
                rows.push(ConstraintRow {
                    name: format!("pu_{u}_{v}_{di}"),
                    sense: RowSense::Ge,
                    lhs: 0.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(x[u][di] as u32), ColIdx(y_col as u32)],
                    vals: vec![1.0, -1.0],
                });
                rows.push(ConstraintRow {
                    name: format!("pv_{u}_{v}_{di}"),
                    sense: RowSense::Ge,
                    lhs: 0.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(x[v][di] as u32), ColIdx(y_col as u32)],
                    vals: vec![1.0, -1.0],
                });
                s_cols.push(ColIdx(y_col as u32));
                s_vals.push(-1.0);
            }
            rows.push(ConstraintRow {
                name: format!("zs_{u}_{v}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 0.0,
                cols: s_cols,
                vals: s_vals,
            });
        }
    }
}

/// Builds a synthetic full-scale `wachplan`-isomorphic cyclic 8x28 instance (optimal `-8`).
#[must_use]
pub fn build_cyclic_8x28_wachplan_like() -> MipProblem {
    let w = 8usize;
    let d = 28usize;
    let mut vars = Vec::new();
    let mut rows = Vec::new();

    let k_col = 0usize;
    vars.push(Variable {
        name: "k".to_string(),
        var_type: VarType::Integer,
        lb: 0.0,
        ub: f64::INFINITY,
        obj: -1.0,
    });

    let mut x = vec![vec![0usize; d]; w];
    for (wi, x_row) in x.iter_mut().enumerate() {
        for (di, slot) in x_row.iter_mut().enumerate() {
            *slot = vars.len();
            vars.push(Variable {
                name: format!("x_{wi}_{di}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            });
        }
        let mut cols = vec![ColIdx(k_col as u32)];
        let mut vals = vec![1.0];
        for &c in x_row.iter() {
            cols.push(ColIdx(c as u32));
            vals.push(-1.0);
        }
        rows.push(ConstraintRow {
            name: format!("defk_{wi}"),
            sense: RowSense::Eq,
            lhs: 0.0,
            rhs: 0.0,
            cols,
            vals,
        });
    }

    for (wi, x_row) in x.iter().enumerate() {
        for di in 0..d {
            rows.push(ConstraintRow {
                name: format!("c2_{wi}_{di}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: vec![ColIdx(x_row[di] as u32), ColIdx(x_row[(di + 1) % d] as u32)],
                vals: vec![1.0, 1.0],
            });
            let cols: Vec<ColIdx> = (0..6).map(|k| ColIdx(x_row[(di + k) % d] as u32)).collect();
            rows.push(ConstraintRow {
                name: format!("c6_{wi}_{di}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols,
                vals: vec![1.0; 6],
            });
        }
    }

    for (wi, day) in [(0, 1), (1, 1), (2, 1), (3, 2), (4, 2)] {
        rows.push(ConstraintRow {
            name: format!("start_{wi}"),
            sense: RowSense::Eq,
            lhs: 1.0,
            rhs: 1.0,
            cols: vec![ColIdx(x[wi][day] as u32)],
            vals: vec![1.0],
        });
    }

    for di in 0..d {
        let cols: Vec<ColIdx> = x.iter().map(|x_row| ColIdx(x_row[di] as u32)).collect();
        let vals = vec![1.0; w];
        rows.push(ConstraintRow {
            name: format!("cov_le_{di}"),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 3.0,
            cols: cols.clone(),
            vals: vals.clone(),
        });
        rows.push(ConstraintRow {
            name: format!("cov_ge_{di}"),
            sense: RowSense::Ge,
            lhs: 2.0,
            rhs: f64::INFINITY,
            cols,
            vals,
        });
    }

    append_cyclic_pair_aux(&mut vars, &mut rows, &x, d);

    MipProblem::new(
        "wachplan_like_8x28".to_string(),
        "obj".to_string(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
}

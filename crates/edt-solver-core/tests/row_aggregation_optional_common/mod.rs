//! Shared deterministic builders and helpers for `tests/row_aggregation_optional.rs`.

use edt_solver_core::index::ColIdx;
use edt_solver_core::presolve::{
    LinearSub, PostsolveOp, PresolveMap, RowAggKind, RowAggregationOp,
};
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::search::heuristics::verify_original_solution;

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

    pub fn gen_range(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

pub fn bin_var(name: &str, obj: f64) -> Variable {
    Variable {
        name: name.to_string(),
        var_type: VarType::Binary,
        lb: 0.0,
        ub: 1.0,
        obj,
    }
}

pub fn eq_one_row(name: &str, cols: &[usize]) -> ConstraintRow {
    ConstraintRow {
        name: name.to_string(),
        sense: RowSense::Eq,
        lhs: 1.0,
        rhs: 1.0,
        cols: cols.iter().map(|&c| ColIdx(c as u32)).collect(),
        vals: vec![1.0; cols.len()],
    }
}

pub fn le_one_row(name: &str, cols: &[usize]) -> ConstraintRow {
    ConstraintRow {
        name: name.to_string(),
        sense: RowSense::Le,
        lhs: f64::NEG_INFINITY,
        rhs: 1.0,
        cols: cols.iter().map(|&c| ColIdx(c as u32)).collect(),
        vals: vec![1.0; cols.len()],
    }
}

pub fn base_optional_2x2() -> MipProblem {
    let vars = vec![
        bin_var("x00", -2.0),
        bin_var("x01", -5.0),
        bin_var("x10", -2.0),
        bin_var("x11", -5.0),
    ];
    let rows = vec![
        le_one_row("r0", &[0, 1]),
        le_one_row("r1", &[2, 3]),
        ConstraintRow {
            name: "ext".to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 3.0,
            cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
            vals: vec![1.0, 2.0, 1.0, 2.0],
        },
    ];
    MipProblem::new(
        "opt_base_2x2".to_string(),
        "obj".to_string(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
}

pub fn build_mixed_problem(n_eq: usize, n_le: usize) -> MipProblem {
    let tot = n_eq + n_le;
    let mut vars = Vec::with_capacity(tot * 2);
    let mut rows = Vec::with_capacity(tot + 1);
    let mut ext_cols = Vec::new();
    let mut ext_vals = Vec::new();
    for r in 0..tot {
        vars.push(bin_var(&format!("x_{r}_0"), 2.0));
        vars.push(bin_var(&format!("x_{r}_1"), 5.0));
        let (c0, c1) = (2 * r, 2 * r + 1);
        if r < n_eq {
            rows.push(eq_one_row(&format!("eq_{r}"), &[c0, c1]));
        } else {
            rows.push(le_one_row(&format!("le_{r}"), &[c0, c1]));
        }
        ext_cols.extend([ColIdx(c0 as u32), ColIdx(c1 as u32)]);
        ext_vals.extend([1.0, 2.0]);
    }
    rows.push(ConstraintRow {
        name: "ext".to_string(),
        sense: RowSense::Le,
        lhs: f64::NEG_INFINITY,
        rhs: (tot as f64) * 1.5,
        cols: ext_cols,
        vals: ext_vals,
    });
    MipProblem::new(
        format!("mixed_{n_eq}_{n_le}"),
        "obj".to_string(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
}

pub fn build_forced_collision_mixed_problem() -> MipProblem {
    let vars = vec![
        bin_var("eq0_0", 1.0),
        bin_var("eq0_1", 2.0),
        bin_var("eq1_0", 1.0),
        bin_var("eq1_1", 2.0),
        bin_var("le0_0", 1.0),
        bin_var("le0_1", 2.0),
        bin_var("le1_0", 1.0),
        bin_var("le1_1", 2.0),
        bin_var("ulp0", 1.0),
        bin_var("ulp1", 2.0_f64.next_up()),
        bin_var("dup0", 3.0),
        bin_var("dup1", 3.0),
    ];
    let rows = vec![
        eq_one_row("eq0", &[0, 1]),
        eq_one_row("eq1", &[2, 3]),
        le_one_row("le0", &[4, 5]),
        le_one_row("le1", &[6, 7]),
        le_one_row("le_ulp", &[8, 9]),
        le_one_row("le_dup", &[10, 11]),
        ConstraintRow {
            name: "ext".to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 10.0,
            cols: (0..12).map(ColIdx).collect(),
            vals: vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 1.0],
        },
    ];
    MipProblem::new(
        "forced_coll_mixed".to_string(),
        "obj".to_string(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
}

pub fn build_two_layer_opt_eq_grid() -> MipProblem {
    let costs = [[1.0, 4.0], [7.0, 2.0]];
    let mut vars = Vec::new();
    for i in 0..4 {
        for j in 0..4 {
            vars.push(bin_var(
                &format!("x_{i}_{j}"),
                costs[usize::from(i >= 2)][usize::from(j >= 2)],
            ));
        }
    }
    let mut rows = Vec::new();
    for i in 0..4 {
        rows.push(le_one_row(
            &format!("sup_{i}"),
            &[4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3],
        ));
    }
    for j in 0..4 {
        rows.push(eq_one_row(&format!("dem_{j}"), &[j, 4 + j, 8 + j, 12 + j]));
    }
    MipProblem::new(
        "two_layer_opt_eq".to_string(),
        "obj".to_string(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
}

pub fn build_composed_all_ops_map() -> PresolveMap {
    let outer = PresolveMap {
        orig_num_vars: 11,
        reduced_to_orig: vec![0, 1, 2, 3, 4, 5, 6, 7, 8],
        fixed_values: vec![None; 11],
        postsolve_ops: vec![
            PostsolveOp::Linear(LinearSub {
                elim_orig: 10,
                offset: 1.0,
                terms: vec![(8, -1.0)],
            }),
            PostsolveOp::ParallelColSplit {
                keep_orig: 8,
                drop_orig: 9,
                scale: 1.0,
                keep_lb: 0.0,
                keep_ub: 1.0,
                drop_lb: 0.0,
                drop_ub: 1.0,
                is_int: true,
            },
        ],
    };
    let inner = PresolveMap {
        orig_num_vars: 9,
        reduced_to_orig: vec![0, 1, 4, 5, 8],
        fixed_values: vec![None; 9],
        postsolve_ops: vec![
            PostsolveOp::RowAggregation(RowAggregationOp {
                kind: RowAggKind::ExactlyOne,
                num_rows: 2,
                num_options: 2,
                row_option_cols: vec![0, 1, 2, 3],
            }),
            PostsolveOp::RowAggregation(RowAggregationOp {
                kind: RowAggKind::AtMostOne,
                num_rows: 2,
                num_options: 2,
                row_option_cols: vec![4, 5, 6, 7],
            }),
        ],
    };
    outer.compose(&inner)
}

pub fn build_two_triangles_and_quotient() -> (MipProblem, MipProblem) {
    let orig_vars: Vec<Variable> = (0..6).map(|j| bin_var(&format!("x{j}"), 1.0)).collect();
    let orig_rows = vec![
        le_one_row("t0_01", &[0, 1]),
        le_one_row("t0_12", &[1, 2]),
        le_one_row("t0_02", &[0, 2]),
        le_one_row("t1_01", &[3, 4]),
        le_one_row("t1_12", &[4, 5]),
        le_one_row("t1_02", &[3, 5]),
    ];
    let orig = MipProblem::new(
        "two_triangles".to_string(),
        "obj".to_string(),
        ObjSense::Maximize,
        0.0,
        orig_vars,
        orig_rows,
    );
    let q_vars: Vec<Variable> = (0..3)
        .map(|j| Variable {
            name: format!("y{j}"),
            var_type: VarType::Integer,
            lb: 0.0,
            ub: 2.0,
            obj: 1.0,
        })
        .collect();
    let q_row = |name: &str, a: u32, b: u32| ConstraintRow {
        name: name.to_string(),
        sense: RowSense::Le,
        lhs: f64::NEG_INFINITY,
        rhs: 2.0,
        cols: vec![ColIdx(a), ColIdx(b)],
        vals: vec![1.0, 1.0],
    };
    let quotient = MipProblem::new(
        "naive_quotient_triangles".to_string(),
        "obj".to_string(),
        ObjSense::Maximize,
        0.0,
        q_vars,
        vec![
            q_row("q_01", 0, 1),
            q_row("q_12", 1, 2),
            q_row("q_02", 0, 2),
        ],
    );
    (orig, quotient)
}

pub fn check_lp_feasible(prob: &MipProblem, x: &[f64]) {
    assert_eq!(x.len(), prob.num_vars());
    for (j, (v, &val)) in prob.vars.iter().zip(x.iter()).enumerate() {
        assert!(val.is_finite(), "var {j} non-finite");
        if v.lb.is_finite() {
            assert!(val >= v.lb - 1e-6, "var {j} below lb: {val} < {}", v.lb);
        }
        if v.ub.is_finite() {
            assert!(val <= v.ub + 1e-6, "var {j} above ub: {val} > {}", v.ub);
        }
    }
    for (r, row) in prob.rows.iter().enumerate() {
        if row.sense == RowSense::Free {
            continue;
        }
        let act: f64 = row
            .cols
            .iter()
            .zip(row.vals.iter())
            .map(|(&c, &a)| a * x[c.as_usize()])
            .sum();
        if row.lhs.is_finite() {
            assert!(
                act >= row.lhs - 1e-6 * (1.0 + row.lhs.abs()),
                "row {r} violated LHS: {act} < {}",
                row.lhs
            );
        }
        if row.rhs.is_finite() {
            assert!(
                act <= row.rhs + 1e-6 * (1.0 + row.rhs.abs()),
                "row {r} violated RHS: {act} > {}",
                row.rhs
            );
        }
    }
}

pub fn enumerate_integer_box(prob: &MipProblem, mut on_feasible: impl FnMut(&[i64], f64)) {
    let lbs: Vec<i64> = prob.vars.iter().map(|v| v.lb.round() as i64).collect();
    let ubs: Vec<i64> = prob.vars.iter().map(|v| v.ub.round() as i64).collect();
    let mut cur = lbs.clone();
    let mut cur_f = vec![0.0_f64; prob.num_vars()];
    loop {
        for (dst, &v) in cur_f.iter_mut().zip(cur.iter()) {
            *dst = v as f64;
        }
        if let Some(obj) = verify_original_solution(prob, &cur_f) {
            on_feasible(&cur, obj);
        }
        let mut idx = 0usize;
        while idx < cur.len() {
            if cur[idx] < ubs[idx] {
                cur[idx] += 1;
                break;
            }
            cur[idx] = lbs[idx];
            idx += 1;
        }
        if idx == cur.len() {
            break;
        }
    }
}

pub fn gen_random_optional_mip(rng: &mut Rng, id: usize) -> MipProblem {
    let m = 2 + rng.gen_range(2);
    let q = 2 + rng.gen_range(2);
    let extra = rng.gen_range(2);
    let sense = if rng.gen_range(2) == 0 {
        ObjSense::Minimize
    } else {
        ObjSense::Maximize
    };
    let obj_offset = (rng.gen_range(7) as f64 - 3.0) * 0.5;
    let opt_objs: Vec<f64> = (0..q)
        .map(|opt| (rng.gen_range(9) as f64 - 4.0) + 0.25 * (opt as f64))
        .collect();

    let mut vars = Vec::with_capacity(m * q + extra);
    for r in 0..m {
        for (opt, &obj) in opt_objs.iter().enumerate() {
            vars.push(bin_var(&format!("x_{r}_{opt}"), obj));
        }
    }
    for e in 0..extra {
        vars.push(bin_var(&format!("z_{e}"), rng.gen_range(7) as f64 - 3.0));
    }

    let mut rows = Vec::new();
    for r in 0..m {
        let mut cols: Vec<usize> = (0..q).map(|opt| r * q + opt).collect();
        rng.shuffle(&mut cols);
        rows.push(le_one_row(&format!("opt_{r}"), &cols));
    }

    let num_ext = 1 + rng.gen_range(3);
    for k in 0..num_ext {
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for opt in 0..q {
            let a = rng.gen_range(5) as f64 - 1.0;
            if a != 0.0 {
                for r in 0..m {
                    cols.push(ColIdx((r * q + opt) as u32));
                    vals.push(a);
                }
            }
        }
        for e in 0..extra {
            let a = rng.gen_range(4) as f64 - 1.0;
            if a != 0.0 {
                cols.push(ColIdx((m * q + e) as u32));
                vals.push(a);
            }
        }
        if cols.is_empty() {
            continue;
        }
        let bound = rng.gen_range(m * 3 + 2) as f64 - 1.0;
        let (sense_r, lhs, rhs) = match rng.gen_range(3) {
            0 => (RowSense::Le, f64::NEG_INFINITY, bound),
            1 => (RowSense::Ge, bound, f64::INFINITY),
            _ => (RowSense::Eq, bound, bound),
        };
        rows.push(ConstraintRow {
            name: format!("ext_{k}"),
            sense: sense_r,
            lhs,
            rhs,
            cols,
            vals,
        });
    }

    MipProblem::new(
        format!("rand_opt_{id}"),
        "obj".to_string(),
        sense,
        obj_offset,
        vars,
        rows,
    )
}

fn build_e2e_coupling_rows(
    m_opt: usize,
    q_opt: usize,
    eq_base: usize,
    z_idx: usize,
    zero_occupied: bool,
) -> Vec<ConstraintRow> {
    let (mut cap_cols, mut cap_vals) = (Vec::new(), Vec::new());
    for r in 0..m_opt {
        if zero_occupied {
            cap_cols.extend([ColIdx((r * q_opt) as u32), ColIdx((r * q_opt + 1) as u32)]);
            cap_vals.extend([2.0, 1.0]);
        } else {
            cap_cols.extend([
                ColIdx((r * q_opt) as u32),
                ColIdx((r * q_opt + 1) as u32),
                ColIdx((r * q_opt + 2) as u32),
            ]);
            cap_vals.extend([4.0, 2.0, 1.0]);
        }
    }
    cap_cols.extend([ColIdx(eq_base as u32), ColIdx((eq_base + 2) as u32)]);
    cap_vals.extend([1.0, 1.0]);
    if zero_occupied {
        cap_cols.push(ColIdx(z_idx as u32));
        cap_vals.push(3.0);
    }
    let cap_row = ConstraintRow {
        name: "shared_cap".to_string(),
        sense: RowSense::Le,
        lhs: f64::NEG_INFINITY,
        rhs: if zero_occupied { 5.0 } else { 8.0 },
        cols: cap_cols,
        vals: cap_vals,
    };

    let (mut wt_cols, mut wt_vals) = (Vec::new(), Vec::new());
    for r in 0..m_opt {
        wt_cols.extend([
            ColIdx((r * q_opt) as u32),
            ColIdx((r * q_opt + 1) as u32),
            ColIdx((r * q_opt + 2) as u32),
        ]);
        wt_vals.extend(if zero_occupied {
            [1.0, 2.0, 3.0]
        } else {
            [3.0, 3.0, 4.0]
        });
    }
    let wt_row = if zero_occupied {
        wt_cols.push(ColIdx(z_idx as u32));
        wt_vals.push(4.0);
        ConstraintRow {
            name: "cov_ge".to_string(),
            sense: RowSense::Ge,
            lhs: 4.0,
            rhs: f64::INFINITY,
            cols: wt_cols,
            vals: wt_vals,
        }
    } else {
        ConstraintRow {
            name: "wt_cap".to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 8.0,
            cols: wt_cols,
            vals: wt_vals,
        }
    };
    vec![cap_row, wt_row]
}

pub fn build_e2e_optional_problem(sense: ObjSense, zero_occupied: bool) -> (MipProblem, Vec<f64>) {
    let sign = match sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    };
    let (m_opt, q_opt) = (3usize, 3usize);
    let opt_costs = if zero_occupied {
        [sign * 2.0, sign * 4.0, sign * 7.0]
    } else {
        [sign * -5.0, sign * -3.0, -sign]
    };
    let mut vars = Vec::new();
    for r in 0..m_opt {
        for (opt, &c) in opt_costs.iter().enumerate() {
            vars.push(bin_var(&format!("o_{r}_{opt}"), c));
        }
    }
    let eq_base = vars.len();
    for r in 0..2 {
        vars.push(bin_var(&format!("e_{r}_0"), sign));
        vars.push(bin_var(&format!("e_{r}_1"), sign * 4.0));
    }
    let z_idx = vars.len();
    vars.push(bin_var("z_alt", sign));

    let mut rows = Vec::new();
    for r in 0..m_opt {
        rows.push(le_one_row(
            &format!("opt_{r}"),
            &[r * q_opt, r * q_opt + 1, r * q_opt + 2],
        ));
    }
    for r in 0..2 {
        rows.push(eq_one_row(
            &format!("mand_{r}"),
            &[eq_base + 2 * r, eq_base + 2 * r + 1],
        ));
    }
    rows.extend(build_e2e_coupling_rows(
        m_opt,
        q_opt,
        eq_base,
        z_idx,
        zero_occupied,
    ));

    let prob = MipProblem::new(
        format!("e2e_opt_{sense:?}_{zero_occupied}"),
        "obj".to_string(),
        sense,
        2.5,
        vars,
        rows,
    );
    let mut witness = vec![0.0; prob.num_vars()];
    if zero_occupied {
        witness[z_idx] = 1.0;
    } else {
        witness[0] = 1.0;
        witness[q_opt + 1] = 1.0;
    }
    witness[eq_base] = 1.0;
    witness[eq_base + 2] = 1.0;
    assert!(verify_original_solution(&prob, &witness).is_some());
    (prob, witness)
}

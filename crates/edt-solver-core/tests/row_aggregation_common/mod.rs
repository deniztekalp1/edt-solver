//! Shared deterministic generators and fixture builders for `tests/row_aggregation.rs`.

use edt_solver_core::index::ColIdx;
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

pub fn base_two_by_two_problem() -> MipProblem {
    let vars = vec![
        bin_var("x00", 2.0),
        bin_var("x01", 5.0),
        bin_var("x10", 2.0),
        bin_var("x11", 5.0),
    ];
    let rows = vec![
        eq_one_row("r0", &[0, 1]),
        eq_one_row("r1", &[2, 3]),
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
        "base_2x2".to_string(),
        "obj".to_string(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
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

pub fn gen_random_group_mip(rng: &mut Rng, id: usize) -> MipProblem {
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
        rows.push(eq_one_row(&format!("one_{r}"), &cols));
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
        format!("rand_{id}"),
        "obj".to_string(),
        sense,
        obj_offset,
        vars,
        rows,
    )
}

pub fn build_two_layer_transport_grid(m0: usize, m1: usize, n0: usize, n1: usize) -> MipProblem {
    let m_tot = m0 + m1;
    let n_tot = n0 + n1;
    let costs = [[1.0, 4.0], [7.0, 2.0]];
    let mut vars = Vec::with_capacity(m_tot * n_tot);
    for i in 0..m_tot {
        let g = usize::from(i >= m0);
        for j in 0..n_tot {
            let h = usize::from(j >= n0);
            vars.push(bin_var(&format!("x_{i}_{j}"), costs[g][h]));
        }
    }
    let mut rows = Vec::with_capacity(m_tot + n_tot);
    for i in 0..m_tot {
        let cols: Vec<usize> = (0..n_tot).map(|j| i * n_tot + j).collect();
        rows.push(eq_one_row(&format!("sup_{i}"), &cols));
    }
    for j in 0..n_tot {
        let cols: Vec<usize> = (0..m_tot).map(|i| i * n_tot + j).collect();
        rows.push(eq_one_row(&format!("dem_{j}"), &cols));
    }
    MipProblem::new(
        format!("grid_{m0}_{m1}x{n0}_{n1}"),
        "obj".to_string(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
}

pub fn build_composed_end_to_end_problem(sense: ObjSense) -> (MipProblem, Vec<f64>) {
    let sign = match sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    };
    let mut prob = build_two_layer_transport_grid(2, 2, 2, 2);
    prob.name = format!("composed_{sense:?}");
    prob.obj_sense = sense;
    prob.obj_offset = 3.5;
    for v in &mut prob.vars {
        v.obj *= sign;
    }
    let base_n = prob.num_vars();
    prob.vars.push(bin_var("p0", sign * 2.0));
    prob.vars.push(bin_var("p1", sign * 2.0));
    prob.vars.push(bin_var("t0", sign * 5.0));
    prob.vars.push(bin_var("t1", sign * 1.0));
    let (p0, p1, t0, t1) = (base_n, base_n + 1, base_n + 2, base_n + 3);
    prob.rows.push(ConstraintRow {
        name: "two_var".to_string(),
        sense: RowSense::Eq,
        lhs: 1.0,
        rhs: 1.0,
        cols: vec![ColIdx(t0 as u32), ColIdx(t1 as u32)],
        vals: vec![1.0, 1.0],
    });
    prob.rows.push(ConstraintRow {
        name: "link_par".to_string(),
        sense: RowSense::Ge,
        lhs: 2.0,
        rhs: f64::INFINITY,
        cols: vec![
            ColIdx(0),
            ColIdx(1),
            ColIdx(4),
            ColIdx(5),
            ColIdx(p0 as u32),
            ColIdx(p1 as u32),
            ColIdx(t1 as u32),
        ],
        vals: vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    });
    let prob = MipProblem::new(
        prob.name,
        prob.obj_name,
        prob.obj_sense,
        prob.obj_offset,
        prob.vars,
        prob.rows,
    );
    let mut witness = vec![0.0; prob.num_vars()];
    witness[0] = 1.0;
    witness[5] = 1.0;
    witness[10] = 1.0;
    witness[15] = 1.0;
    witness[t1] = 1.0;
    assert!(verify_original_solution(&prob, &witness).is_some());
    (prob, witness)
}

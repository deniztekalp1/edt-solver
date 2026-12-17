use edt_solver_core::index::ColIdx;
use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::SolveStatus;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn i64(&mut self, lo: i64, hi: i64) -> i64 {
        let span = u64::from_ne_bytes((hi - lo + 1).to_ne_bytes());
        lo + i64::from_ne_bytes((self.next_u64() % span).to_ne_bytes())
    }

    fn f64(&mut self, lo: i64, hi: i64) -> f64 {
        self.i64(lo, hi) as f64
    }

    fn usize(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() % ((hi - lo + 1) as u64)) as usize
    }

    fn bit(&mut self) -> bool {
        self.next_u64() & 1 == 0
    }
}

struct Builder {
    name: String,
    sense: ObjSense,
    offset: f64,
    vars: Vec<Variable>,
    rows: Vec<ConstraintRow>,
}

impl Builder {
    fn alt(name: String, idx: usize, offset: f64) -> (Self, f64) {
        let min = idx.is_multiple_of(2);
        let sense = if min {
            ObjSense::Minimize
        } else {
            ObjSense::Maximize
        };
        let (vars, rows) = (vec![], vec![]);
        (
            Self {
                name,
                sense,
                offset,
                vars,
                rows,
            },
            if min { 1.0 } else { -1.0 },
        )
    }

    fn var(&mut self, name: &str, vt: VarType, lb: f64, ub: f64, obj: f64) -> usize {
        self.vars.push(Variable {
            name: name.into(),
            var_type: vt,
            lb,
            ub,
            obj,
        });
        self.vars.len() - 1
    }

    fn bin(&mut self, name: &str, obj: f64) -> usize {
        self.var(name, VarType::Binary, 0.0, 1.0, obj)
    }

    fn cont(&mut self, name: &str, lb: f64, ub: f64, obj: f64) -> usize {
        self.var(name, VarType::Continuous, lb, ub, obj)
    }

    fn row(&mut self, name: &str, sense: RowSense, bnd: f64, terms: &[(usize, f64)]) {
        let (lhs, rhs) = match sense {
            RowSense::Le => (f64::NEG_INFINITY, bnd),
            RowSense::Ge => (bnd, f64::INFINITY),
            RowSense::Eq => (bnd, bnd),
            RowSense::Free => (f64::NEG_INFINITY, f64::INFINITY),
        };
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for &(c, v) in terms {
            if v != 0.0 {
                cols.push(ColIdx(c as u32));
                vals.push(v);
            }
        }
        let name = name.into();
        self.rows.push(ConstraintRow {
            name,
            sense,
            lhs,
            rhs,
            cols,
            vals,
        });
    }

    fn build(self) -> MipProblem {
        let (n, s, o) = (self.name, self.sense, self.offset);
        MipProblem::new(n, "obj".into(), s, o, self.vars, self.rows)
    }
}

struct RowSplit {
    int_terms: Vec<(usize, f64)>,
    cont: Option<(usize, f64)>,
    lhs: f64,
    rhs: f64,
}

fn split_problem_rows(prob: &MipProblem) -> (Vec<usize>, Vec<usize>, Vec<RowSplit>) {
    let (mut int_cols, mut cont_cols) = (Vec::new(), Vec::new());
    let mut cont_of = vec![None; prob.num_vars()];
    for (j, v) in prob.vars.iter().enumerate() {
        if v.var_type == VarType::Continuous {
            cont_of[j] = Some(cont_cols.len());
            cont_cols.push(j);
        } else {
            int_cols.push(j);
        }
    }
    let rows = prob.rows.iter().map(|row| {
        let (mut int_terms, mut cont) = (Vec::new(), None);
        for (&c, &a) in row.cols.iter().zip(&row.vals) {
            if a == 0.0 {
                continue;
            }
            let j = c.as_usize();
            if let Some(ci) = cont_of[j] {
                assert!(cont.is_none(), "{}: >1 cont var in {}", prob.name, row.name);
                cont = Some((ci, a));
            } else {
                int_terms.push((j, a));
            }
        }
        RowSplit {
            int_terms,
            cont,
            lhs: row.lhs,
            rhs: row.rhs,
        }
    });
    (int_cols, cont_cols, rows.collect())
}

fn eval_assignment(
    prob: &MipProblem,
    cont: &[usize],
    rows: &[RowSplit],
    x: &mut [f64],
) -> Option<f64> {
    let mut lo: Vec<f64> = cont.iter().map(|&j| prob.vars[j].lb).collect();
    let mut hi: Vec<f64> = cont.iter().map(|&j| prob.vars[j].ub).collect();
    for row in rows {
        let act: f64 = row.int_terms.iter().map(|&(j, a)| a * x[j]).sum();
        if let Some((ci, a)) = row.cont {
            let (l, u) = if a > 0.0 {
                (row.lhs, row.rhs)
            } else {
                (row.rhs, row.lhs)
            };
            lo[ci] = if l.is_finite() {
                lo[ci].max((l - act) / a)
            } else {
                lo[ci]
            };
            hi[ci] = if u.is_finite() {
                hi[ci].min((u - act) / a)
            } else {
                hi[ci]
            };
        } else {
            let ok_l = !row.lhs.is_finite() || act + 1e-9 * 1.0_f64.max(row.lhs.abs()) >= row.lhs;
            let ok_r = !row.rhs.is_finite() || act - 1e-9 * 1.0_f64.max(row.rhs.abs()) <= row.rhs;
            if !ok_l || !ok_r {
                return None;
            }
        }
    }
    let sign = if prob.obj_sense == ObjSense::Minimize {
        1.0
    } else {
        -1.0
    };
    for (ci, &j) in cont.iter().enumerate() {
        let sc = 1.0_f64.max(lo[ci].abs().max(hi[ci].abs()));
        if lo[ci] > hi[ci] + 1e-9 * sc {
            return None;
        }
        let (l, u) = (lo[ci].min(hi[ci]), hi[ci].max(lo[ci]));
        let c = sign * prob.vars[j].obj;
        x[j] = if c > 0.0 {
            l
        } else if c < 0.0 {
            u
        } else {
            0.0_f64.clamp(l, u)
        };
        assert!(x[j].is_finite(), "{}: unbounded col {j}", prob.name);
    }
    Some(prob.eval_obj(x))
}

fn exact_solve_separable_milp(prob: &MipProblem) -> Option<(f64, Vec<f64>)> {
    let (int_cols, cont_cols, rows) = split_problem_rows(prob);
    let (mut lbs, mut ubs, mut total) = (Vec::new(), Vec::new(), 1usize);
    for &j in &int_cols {
        let v = &prob.vars[j];
        let (l, u) = (v.lb.round() as i64, v.ub.round() as i64);
        total = total.saturating_mul((u - l + 1) as usize);
        lbs.push(l);
        ubs.push(u);
    }
    assert!(total <= 512, "{}: core states {total} > 512", prob.name);

    let (mut cur, mut x) = (lbs.clone(), vec![0.0; prob.num_vars()]);
    let mut best: Option<(f64, Vec<f64>)> = None;
    for _ in 0..total {
        for (i, &j) in int_cols.iter().enumerate() {
            x[j] = cur[i] as f64;
        }
        if let Some(obj) = eval_assignment(prob, &cont_cols, &rows, &mut x) {
            let better = best.as_ref().is_none_or(|(bo, bx)| {
                let tol = 1e-10 * (1.0 + obj.abs().max(bo.abs()));
                let tie = (obj - *bo).abs() <= tol && x > *bx;
                let imp = if prob.obj_sense == ObjSense::Minimize {
                    obj + tol < *bo
                } else {
                    obj > *bo + tol
                };
                imp || tie
            });
            if better {
                best = Some((obj, x.clone()));
            }
        }
        for i in (0..cur.len()).rev() {
            if cur[i] < ubs[i] {
                cur[i] += 1;
                cur[(i + 1)..].copy_from_slice(&lbs[(i + 1)..]);
                break;
            }
        }
    }
    best
}

fn verify_solution_feasible(prob: &MipProblem, vals: &[f64]) {
    let n = &prob.name;
    assert_eq!(vals.len(), prob.num_vars(), "{n}: sol len");
    for (j, (v, &x)) in prob.vars.iter().zip(vals).enumerate() {
        let bsc = 1.0_f64.max(v.lb.abs().min(1e9)).max(v.ub.abs().min(1e9));
        let ok_b = x.is_finite()
            && (!v.lb.is_finite() || x + 1e-5 * bsc >= v.lb)
            && (!v.ub.is_finite() || x - 1e-5 * bsc <= v.ub);
        assert!(ok_b, "{n}: var {j} bound ({x} not in [{}, {}])", v.lb, v.ub);
        if matches!(v.var_type, VarType::Binary | VarType::Integer) {
            assert!((x - x.round()).abs() <= 1e-5, "{n}: var {j} frac {x}");
        }
    }
    for r in &prob.rows {
        let act: f64 = r
            .cols
            .iter()
            .zip(&r.vals)
            .map(|(&c, &a)| a * vals[c.as_usize()])
            .sum();
        let ok_l = !r.lhs.is_finite() || act + 1e-5 * (1.0 + r.lhs.abs()) >= r.lhs;
        let ok_r = !r.rhs.is_finite() || act - 1e-5 * (1.0 + r.rhs.abs()) <= r.rhs;
        assert!(
            ok_l && ok_r,
            "{n}: row {} act={act} not in [{}, {}]",
            r.name,
            r.lhs,
            r.rhs
        );
    }
}

fn check_instance(prob: &MipProblem, seed: u64, also_no_debug: bool) -> bool {
    let exact = exact_solve_separable_milp(prob);
    let runs: &[(bool, Option<Vec<f64>>)] = match &exact {
        Some((_, x)) if also_no_debug => &[(true, Some(x.clone())), (false, None)],
        Some((_, x)) => &[(true, Some(x.clone()))],
        None => &[(false, None)],
    };
    let n = &prob.name;
    for (dbg, witness) in runs {
        let cfg = SolveConfig {
            time_limit_s: 15.0,
            seed,
            debug_solution: witness.clone().map(|w| DebugSolution::new(w, 1e-6)),
            ..SolveConfig::default()
        };
        let out = solve_mip(prob, &cfg);
        if let Some((obj, _)) = &exact {
            assert_eq!(out.stats.status, SolveStatus::Optimal, "{n}: dbg={dbg}");
            let tol = 1e-5 * (1.0 + obj.abs());
            assert!(out.stats.primal_bound.is_some() && out.stats.dual_bound.is_some());
            if let (Some(pb), Some(db)) = (out.stats.primal_bound, out.stats.dual_bound) {
                assert!(
                    (pb - obj).abs() <= tol && (db - obj).abs() <= tol,
                    "{n}: {pb}/{db}!={obj}"
                );
            }
            assert!(out.solution.is_some(), "{n}: missing sol");
            if let Some(sol) = &out.solution {
                verify_solution_feasible(prob, &sol.values);
                let eval = prob.eval_obj(&sol.values);
                assert!((eval - obj).abs() <= tol && (sol.obj_value - obj).abs() <= tol);
            }
        } else {
            assert_eq!(out.stats.status, SolveStatus::Infeasible, "{n}: status");
            assert!(out.solution.is_none(), "{n}: inf sol");
        }
    }
    exact.is_some()
}

fn gen_set_part_probe_lift(rng: &mut SplitMix64, idx: usize) -> MipProblem {
    let n_bin = rng.usize(7, 8);
    let anchor: Vec<i64> = (0..n_bin).map(|_| rng.i64(0, 1)).collect();
    let (mut b, sign) = Builder::alt(format!("planted_setpart_{idx}"), idx, rng.f64(-50, 50));
    for j in 0..n_bin {
        b.bin(&format!("x{j}"), rng.f64(-20, 20));
    }
    let slack = idx
        .is_multiple_of(2)
        .then(|| b.cont("s0", 0.0, 20.0, sign * rng.f64(3, 15)));
    let part_k = rng.usize(3, 4);
    let part_terms: Vec<(usize, f64)> = (0..part_k).map(|j| (j, 1.0)).collect();
    let part_rhs = anchor.iter().take(part_k).sum::<i64>() as f64;
    b.row("part_eq", RowSense::Eq, part_rhs, &part_terms);
    if idx.is_multiple_of(3) {
        let s = if rng.bit() { 1.0 } else { -1.0 };
        let rhs = anchor[1] as f64 + s * anchor[n_bin - 1] as f64;
        b.row("agg_eq", RowSense::Eq, rhs, &[(1, 1.0), (n_bin - 1, s)]);
    }
    for r in 0..3 {
        let (mut terms, mut act) = (Vec::new(), 0i64);
        for (j, &av) in anchor.iter().enumerate() {
            if rng.bit() {
                let w = if r == 0 { 1 } else { rng.i64(1, 6) };
                terms.push((j, w as f64));
                act += w * av;
            }
        }
        if terms.len() >= 2 {
            b.row(
                &format!("pack_{r}"),
                RowSense::Le,
                (act + rng.i64(0, 2)) as f64,
                &terms,
            );
        }
    }
    let (mut cov, mut cov_act) = (Vec::new(), 0i64);
    for (j, &av) in anchor.iter().enumerate() {
        if rng.next_u64() % 5 < 3 {
            cov.push((j, 1.0));
            cov_act += av;
        }
    }
    if let Some(s_col) = slack {
        cov.push((s_col, 1.0));
    }
    if !cov.is_empty() {
        b.row("cover_ge", RowSense::Ge, cov_act.max(1) as f64, &cov);
    }
    b.build()
}

fn gen_int_cont_dual_reductions(rng: &mut SplitMix64, idx: usize) -> MipProblem {
    let (mut b, sign) = Builder::alt(format!("planted_dual_{idx}"), idx, rng.f64(-100, 100));
    let mut anchor = Vec::with_capacity(4);
    for j in 0..4 {
        let (lb, ub) = (if j == 3 { -1 } else { 0 }, if j < 2 { 2 } else { 1 });
        anchor.push(rng.i64(lb, ub));
        let obj = rng.f64(-15, 15);
        b.var(
            &format!("x{j}"),
            VarType::Integer,
            lb as f64,
            ub as f64,
            obj,
        );
    }
    let y0 = b.cont("y_zero", 0.0, 8.0, 0.0);
    let y1 = b.cont("y_dfix", -2.0, 6.0, sign * rng.f64(2, 9));
    let (y2_lb, y2_ub) = if sign > 0.0 {
        (f64::NEG_INFINITY, f64::INFINITY)
    } else {
        (0.0, 12.0)
    };
    let y2 = b.cont("y_dbl", y2_lb, y2_ub, sign * rng.f64(1, 6));
    let k_par = rng.f64(1, 2);
    for r in 0..3 {
        let a0 = rng.f64(-3, 5);
        let coeffs = [a0, k_par * a0, a0 + rng.f64(0, 3), rng.f64(-4, 4)];
        let mut terms: Vec<(usize, f64)> = coeffs.iter().copied().enumerate().collect();
        let mut act: f64 = coeffs
            .iter()
            .zip(&anchor)
            .map(|(&a, &v)| a * v as f64)
            .sum();
        if r == 0 {
            terms.push((y0, 2.0));
        } else if r == 1 {
            terms.push((y1, 1.5));
            act -= 3.0;
        }
        let rhs = act + rng.f64(1, 5);
        b.row(&format!("par_le_{r}"), RowSense::Le, rhs, &terms);
    }
    b.row("singleton_le", RowSense::Le, 7.5, &[(y0, 2.5)]);
    b.row(
        "dbl_lo",
        RowSense::Ge,
        -3.0,
        &[(3, -rng.f64(1, 4)), (y2, 1.0)],
    );
    b.row("dbl_hi", RowSense::Le, 10.0, &[(0, 1.0), (y2, 1.0)]);
    b.build()
}

fn gen_extreme_scaled_lattice(rng: &mut SplitMix64, idx: usize) -> MipProblem {
    let step = [50.0, 200.0, 1000.0, 5000.0][rng.usize(0, 3)];
    let mult = if idx.is_multiple_of(3) { 100.0 } else { 1.0 };
    let off = step * rng.f64(-15_000, 15_000);
    let (mut b, sign) = Builder::alt(format!("planted_scaled_{idx}"), idx, off);
    let mut anchor = Vec::with_capacity(6);
    for j in 0..6 {
        let (vt, ub) = if j >= 2 {
            (VarType::Binary, 1)
        } else {
            (VarType::Integer, 2)
        };
        anchor.push(rng.i64(0, ub));
        b.var(
            &format!("x{j}"),
            vt,
            0.0,
            ub as f64,
            step * mult * rng.f64(-25, 25),
        );
    }
    let slack = idx
        .is_multiple_of(2)
        .then(|| b.cont("s0", 0.0, 40.0, sign * step * rng.f64(1, 20)));
    for r in 0..4 {
        let sc = [1.0, 1e3, 1e5, 1e6, 1e7][rng.usize(0, 4)];
        let (mut terms, mut act) = (Vec::new(), 0.0);
        for (j, &av) in anchor.iter().enumerate() {
            let a = rng.f64(-5, 7);
            if a != 0.0 {
                terms.push((j, a * sc));
                act += a * av as f64;
            }
        }
        if r == 0
            && let Some(s_col) = slack
        {
            terms.push((s_col, -sc));
        }
        let m = rng.f64(0, 4);
        let (sense, rhs) = if r % 2 == 0 {
            (RowSense::Le, (act + m) * sc)
        } else {
            (RowSense::Ge, (act - m) * sc)
        };
        b.row(&format!("sc_{r}"), sense, rhs, &terms);
    }
    b.build()
}

fn gen_market_split_tight(rng: &mut SplitMix64, idx: usize) -> MipProblem {
    let n_bin = rng.usize(7, 8);
    let (mut b, _) = Builder::alt(format!("planted_msplit_{idx}"), idx, rng.f64(-20, 20));
    let anchor: Vec<i64> = (0..n_bin).map(|_| rng.i64(0, 1)).collect();
    for j in 0..n_bin {
        b.bin(&format!("x{j}"), rng.f64(-30, 30));
    }
    let planted_feas = idx.is_multiple_of(3);
    let parity_inf = !planted_feas && idx % 5 == 4;
    for r in 0..(if planted_feas { 2 } else { 3 }) {
        let (mut terms, mut sum_all, mut sum_anchor) = (Vec::with_capacity(n_bin), 0i64, 0i64);
        for (j, &av) in anchor.iter().enumerate() {
            let a = rng.i64(7, 45) * if parity_inf && r == 0 { 2 } else { 1 };
            terms.push((j, a as f64));
            sum_all += a;
            sum_anchor += a * av;
        }
        let rhs = if parity_inf && r == 0 {
            (sum_all / 2) | 1
        } else if planted_feas {
            sum_anchor
        } else {
            sum_all / 2
        };
        b.row(&format!("ms_eq_{r}"), RowSense::Eq, rhs as f64, &terms);
    }
    if planted_feas {
        let terms: Vec<(usize, f64)> = (0..n_bin).map(|j| (j, rng.f64(2, 9))).collect();
        let act: f64 = terms.iter().map(|&(j, w)| w * anchor[j] as f64).sum();
        b.row("ms_knap", RowSense::Le, act + 1.0, &terms);
    }
    b.build()
}

fn gen_symmetric_binary_core(rng: &mut SplitMix64, idx: usize) -> MipProblem {
    if idx.is_multiple_of(2) {
        let (mut b, sign) = Builder::alt(format!("planted_symgrp_{idx}"), idx, rng.f64(-40, 40));
        for g in 0..2 {
            let obj = rng.f64(-15, 15);
            for k in 0..4 {
                b.bin(&format!("g{g}_{k}"), obj);
            }
        }
        let s0 = b.cont("s0", 0.0, 10.0, sign * rng.f64(2, 12));
        for r in 0..3 {
            let (a0, a1) = (rng.f64(1, 6), rng.f64(1, 6));
            let mut terms: Vec<(usize, f64)> =
                (0..4).flat_map(|j| [(j, a0), (4 + j, a1)]).collect();
            if r == 0 {
                terms.push((s0, -1.0));
                let rhs = a0 * 2.0 + a1 * 2.0;
                b.row(&format!("sym_le_{r}"), RowSense::Le, rhs, &terms);
            } else {
                b.row(&format!("sym_ge_{r}"), RowSense::Ge, a0 + a1, &terms);
            }
        }
        return b.build();
    }
    let (mut b, _) = Builder::alt(format!("planted_orbitope_{idx}"), idx, rng.f64(-30, 30));
    for r in 0..3 {
        let c_r = rng.f64(-20, 20);
        for c in 0..3 {
            b.bin(&format!("m_{r}_{c}"), c_r);
        }
    }
    for r in 0..3 {
        let terms = [(r * 3, 1.0), (r * 3 + 1, 1.0), (r * 3 + 2, 1.0)];
        let sense = if r == 0 && rng.bit() {
            RowSense::Eq
        } else {
            RowSense::Le
        };
        b.row(&format!("orb_row_{r}"), sense, 1.0, &terms);
    }
    let w = [rng.f64(2, 5), rng.f64(2, 5), rng.f64(2, 5)];
    for c in 0..3 {
        let terms = [(c, w[0]), (3 + c, w[1]), (6 + c, w[2])];
        b.row(&format!("orb_col_{c}"), RowSense::Le, w[0] + w[1], &terms);
    }
    let all_terms: Vec<(usize, f64)> = (0..9).map(|j| (j, 1.0)).collect();
    b.row("orb_card", RowSense::Ge, 2.0, &all_terms);
    b.build()
}

type GenFn = fn(&mut SplitMix64, usize) -> MipProblem;

#[test]
fn planted_optimum_all_families_fuzz() {
    let fams: &[(u64, u64, usize, usize, GenFn)] = &[
        (0x5E70_1101, 100, 16, 0, gen_set_part_probe_lift),
        (0xD0A1_2202, 200, 16, 0, gen_int_cont_dual_reductions),
        (0x5CA1_3303, 300, 20, 0, gen_extreme_scaled_lattice),
        (0x4591_4404, 400, 7, 7, gen_market_split_tight),
        (0x57AA_5505, 500, 16, 0, gen_symmetric_binary_core),
    ];
    for &(seed, base, min_opt, min_inf, build_fn) in fams {
        let mut rng = SplitMix64(seed);
        let (mut opt, mut inf) = (0usize, 0usize);
        for idx in 0..20 {
            if check_instance(&build_fn(&mut rng, idx), base + idx as u64, idx % 3 == 0) {
                opt += 1;
            } else {
                inf += 1;
            }
        }
        assert!(
            opt >= min_opt && inf >= min_inf,
            "seed={seed:#x} opt={opt} inf={inf}"
        );
    }
}

use crate::budget::Budget;
use crate::lp::dual_simplex::has_infeasible_bounds_slices;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus, VarStatus};
use crate::problem::ObjSense;
use crate::stats::LpTelemetry;

pub const DUALIZE_MIN_ROWS: usize = 2_048;
pub const DUALIZE_MIN_ASPECT: usize = 4;
const FIXED_TOL: f64 = 1e-12;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DualizePolicy {
    #[default]
    Auto,
    Forced,
    Disabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrimalColKind {
    Fixed,
    Free(usize),
    LowerOnly(usize),
    UpperOnly(usize),
    Boxed(usize, usize, bool),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrimalRowKind {
    Free,
    Le(usize),
    Ge(usize),
    Eq(usize),
    Ranged(usize, usize),
}

pub(crate) struct DualizedLp {
    primal_num_cols: usize,
    primal_num_rows: usize,
    col_kinds: Vec<PrimalColKind>,
    row_kinds: Vec<PrimalRowKind>,
    pub(crate) dual_lp: LpProblem,
}

#[must_use]
pub fn should_dualize(lp: &LpProblem, config: &LpConfig) -> bool {
    if config.dual_obj_cutoff.is_some()
        || lp.trivially_infeasible
        || lp.num_cols < 1
        || lp.num_rows < 1
    {
        return false;
    }
    match config.dualize {
        DualizePolicy::Forced => true,
        DualizePolicy::Auto => {
            lp.num_rows >= DUALIZE_MIN_ROWS
                && lp.num_rows >= lp.num_cols.saturating_mul(DUALIZE_MIN_ASPECT)
        }
        DualizePolicy::Disabled => false,
    }
}

#[must_use]
pub(crate) fn solve_lp_entry(lp: &LpProblem, config: &LpConfig) -> LpSolution {
    if should_dualize(lp, config) {
        solve_lp_dualized(lp, config).1
    } else {
        crate::lp::dual_simplex::solve_dual_simplex(lp, None, config)
    }
}

#[must_use]
pub fn solve_lp_dualized(lp: &LpProblem, config: &LpConfig) -> (DualSimplexSolver, LpSolution) {
    let (solver, sol, _, _) = solve_lp_dualized_inner(lp, config);
    (solver, sol)
}

fn solve_lp_dualized_inner(
    lp: &LpProblem,
    config: &LpConfig,
) -> (DualSimplexSolver, LpSolution, bool, u64) {
    let budget = if config.time_limit_s.is_finite() {
        Budget::wall_clock(config.time_limit_s)
    } else {
        Budget::unbounded()
    };

    let Some(dualized) = build_dual_lp(lp) else {
        let mut solver = DualSimplexSolver::new(lp, config.use_scaling);
        let cfg = LpConfig {
            time_limit_s: budget.lp_time_limit_s(config.time_limit_s),
            dualize: DualizePolicy::Disabled,
            ..config.clone()
        };
        let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
        return (solver, sol, false, 0);
    };

    let (dual_sol, dual_tel) = run_dual_phase(&dualized.dual_lp, config, budget);
    if matches!(
        dual_sol.status,
        LpStatus::TimeLimit | LpStatus::IterationLimit
    ) {
        let (solver, sol) = finish_stopped(lp, config, dual_sol.status, dual_sol.iters, &dual_tel);
        return (solver, sol, false, 0);
    }

    let primal_basis = (dual_sol.status == LpStatus::Optimal)
        .then(|| dualized.map_dual_basis_to_primal(&dual_sol.basis))
        .flatten();
    let basis_mapped = primal_basis.is_some();
    drop(dualized);

    if budget.is_time_exceeded() || crate::work::stop_reached() || config.is_cancelled() {
        let (solver, sol) =
            finish_stopped(lp, config, LpStatus::TimeLimit, dual_sol.iters, &dual_tel);
        return (solver, sol, basis_mapped, 0);
    }

    let (solver, sol, cleanup_iters) = run_primal_cleanup(
        lp,
        config,
        budget,
        primal_basis.as_ref(),
        dual_sol.iters,
        &dual_tel,
    );
    (solver, sol, basis_mapped, cleanup_iters)
}

fn run_dual_phase(
    dual_lp: &LpProblem,
    config: &LpConfig,
    budget: Budget,
) -> (LpSolution, LpTelemetry) {
    let dual_cfg = LpConfig {
        time_limit_s: budget.lp_time_limit_s(config.time_limit_s),
        dual_obj_cutoff: None,
        safe_dual_mode: crate::lp::SafeDualPolicy::Skip,
        dualize: DualizePolicy::Disabled,
        ..config.clone()
    };
    let mut dual_solver = DualSimplexSolver::new(dual_lp, config.use_scaling);
    let dual_sol = dual_solver.solve_with_bounds(&dual_lp.col_lb, &dual_lp.col_ub, None, &dual_cfg);
    let dual_tel = dual_solver.take_telemetry();
    (dual_sol, dual_tel)
}

fn run_primal_cleanup(
    lp: &LpProblem,
    config: &LpConfig,
    budget: Budget,
    primal_basis: Option<&Basis>,
    dual_iters: u64,
    dual_tel: &LpTelemetry,
) -> (DualSimplexSolver, LpSolution, u64) {
    let rem_iters = config.max_iters.saturating_sub(dual_iters).max(1);
    let clean_cfg = LpConfig {
        max_iters: rem_iters,
        time_limit_s: budget.lp_time_limit_s(config.time_limit_s),
        dualize: DualizePolicy::Disabled,
        ..config.clone()
    };

    let mut primal_solver = DualSimplexSolver::new(lp, config.use_scaling);
    let mut primal_sol =
        primal_solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, primal_basis, &clean_cfg);
    let mut cleanup_iters = primal_sol.iters;

    if primal_sol.status == LpStatus::NumericalError
        && primal_basis.is_some()
        && !budget.is_time_exceeded()
        && !crate::work::stop_reached()
        && !config.is_cancelled()
    {
        let retry_iters = config
            .max_iters
            .saturating_sub(dual_iters.saturating_add(cleanup_iters));
        if retry_iters > 0 {
            let retry_cfg = LpConfig {
                max_iters: retry_iters,
                time_limit_s: budget.lp_time_limit_s(config.time_limit_s),
                ..clean_cfg
            };
            let retry_sol =
                primal_solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &retry_cfg);
            cleanup_iters += retry_sol.iters;
            primal_sol = retry_sol;
        }
    }

    primal_sol.iters = dual_iters.saturating_add(cleanup_iters);
    primal_sol.telemetry.merge(dual_tel);
    primal_solver.merge_accum_telemetry(dual_tel);
    (primal_solver, primal_sol, cleanup_iters)
}

fn finish_stopped(
    lp: &LpProblem,
    config: &LpConfig,
    status: LpStatus,
    iters: u64,
    telemetry: &LpTelemetry,
) -> (DualSimplexSolver, LpSolution) {
    let mut solver = DualSimplexSolver::new(lp, config.use_scaling);
    solver.merge_accum_telemetry(telemetry);
    let sol = LpSolution {
        status,
        obj_value: f64::NAN,
        safe_dual_bound: None,
        primal: vec![0.0; lp.num_cols],
        row_duals: vec![0.0; lp.num_rows],
        reduced_costs: vec![0.0; lp.num_cols],
        basis: Basis::all_logical(lp.num_cols, lp.num_rows, &lp.col_lb, &lp.col_ub, &lp.obj),
        farkas_ray: None,
        iters,
        telemetry: *telemetry,
    };
    (solver, sol)
}

fn classify_primal_cols(lp: &LpProblem) -> Option<(Vec<PrimalColKind>, Vec<f64>, usize, usize)> {
    let n = lp.num_cols;
    let mut col_kinds = Vec::with_capacity(n);
    let mut shifts = vec![0.0_f64; n];
    let mut dual_rows = 0usize;
    let mut boxed_cols = 0usize;

    for j in 0..n {
        let (l, u, c) = (lp.col_lb[j], lp.col_ub[j], lp.obj[j]);
        if l.is_nan() || u.is_nan() || !c.is_finite() {
            return None;
        }
        let (l_fin, u_fin) = (l.is_finite(), u.is_finite());
        if l_fin && u_fin && (u - l).abs() <= FIXED_TOL {
            col_kinds.push(PrimalColKind::Fixed);
            shifts[j] = l;
            continue;
        }
        let dual_row = dual_rows;
        dual_rows += 1;
        let kind = match (l_fin, u_fin) {
            (true, true) => {
                let upper_shifted = u.abs() < l.abs();
                boxed_cols += 1;
                shifts[j] = if upper_shifted { u } else { l };
                PrimalColKind::Boxed(dual_row, 0, upper_shifted)
            }
            (true, false) => {
                shifts[j] = l;
                PrimalColKind::LowerOnly(dual_row)
            }
            (false, true) => {
                shifts[j] = u;
                PrimalColKind::UpperOnly(dual_row)
            }
            (false, false) => PrimalColKind::Free(dual_row),
        };
        col_kinds.push(kind);
    }

    (dual_rows > 0).then_some((col_kinds, shifts, dual_rows, boxed_cols))
}

fn compute_shifts(lp: &LpProblem, shifts: &[f64]) -> Option<(Vec<f64>, f64)> {
    let mut row_shift = vec![0.0_f64; lp.num_rows];
    let mut offset = lp.min_obj_offset;
    for (j, &s) in shifts.iter().enumerate() {
        if s == 0.0 {
            continue;
        }
        offset += lp.obj[j] * s;
        for pos in lp.col_starts[j]..lp.col_starts[j + 1] {
            row_shift[lp.col_rows[pos]] += lp.col_vals[pos] * s;
        }
    }
    if !offset.is_finite() || row_shift.iter().any(|v| !v.is_finite()) {
        return None;
    }
    Some((row_shift, offset))
}

struct DualColMeta {
    row_kinds: Vec<PrimalRowKind>,
    obj: Vec<f64>,
    col_lb: Vec<f64>,
    col_ub: Vec<f64>,
}

impl DualColMeta {
    fn push(&mut self, cost: f64, lb: f64, ub: f64) -> usize {
        let idx = self.obj.len();
        self.obj.push(cost);
        self.col_lb.push(lb);
        self.col_ub.push(ub);
        idx
    }
}

fn build_dual_col_meta(
    lp: &LpProblem,
    row_shift: &[f64],
    col_kinds: &mut [PrimalColKind],
    boxed_cols: usize,
) -> Option<DualColMeta> {
    let m = lp.num_rows;
    let cap = m + boxed_cols;
    let mut meta = DualColMeta {
        row_kinds: Vec::with_capacity(m),
        obj: Vec::with_capacity(cap),
        col_lb: Vec::with_capacity(cap),
        col_ub: Vec::with_capacity(cap),
    };

    for i in 0..m {
        let (lhs, rhs, sh) = (lp.row_lhs[i], lp.row_rhs[i], row_shift[i]);
        if lhs.is_nan() || rhs.is_nan() {
            return None;
        }
        let kind = match (lhs.is_finite(), rhs.is_finite()) {
            (false, false) => PrimalRowKind::Free,
            (false, true) => PrimalRowKind::Le(meta.push(-(rhs - sh), f64::NEG_INFINITY, 0.0)),
            (true, false) => PrimalRowKind::Ge(meta.push(-(lhs - sh), 0.0, f64::INFINITY)),
            (true, true) if (rhs - lhs).abs() <= FIXED_TOL => {
                PrimalRowKind::Eq(meta.push(-(lhs - sh), f64::NEG_INFINITY, f64::INFINITY))
            }
            (true, true) => PrimalRowKind::Ranged(
                meta.push(-(lhs - sh), 0.0, f64::INFINITY),
                meta.push(-(rhs - sh), f64::NEG_INFINITY, 0.0),
            ),
        };
        meta.row_kinds.push(kind);
    }

    for (j, kind) in col_kinds.iter_mut().enumerate() {
        if let PrimalColKind::Boxed(_, bound_col, _) = kind {
            let delta = lp.col_ub[j] - lp.col_lb[j];
            if !delta.is_finite() || delta <= 0.0 {
                return None;
            }
            *bound_col = meta.push(delta, 0.0, f64::INFINITY);
        }
    }

    if meta.obj.is_empty() || meta.obj.iter().any(|v| !v.is_finite()) {
        return None;
    }
    Some(meta)
}

fn primal_col_dual_row(kind: PrimalColKind) -> Option<usize> {
    match kind {
        PrimalColKind::Fixed => None,
        PrimalColKind::Free(r)
        | PrimalColKind::LowerOnly(r)
        | PrimalColKind::UpperOnly(r)
        | PrimalColKind::Boxed(r, _, _) => Some(r),
    }
}

fn build_dual_csc(
    lp: &LpProblem,
    col_kinds: &[PrimalColKind],
    row_kinds: &[PrimalRowKind],
    dual_cols: usize,
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let est_nnz = lp.row_vals.len() + lp.num_cols;
    let mut col_starts = Vec::with_capacity(dual_cols + 1);
    let mut col_rows = Vec::with_capacity(est_nnz);
    let mut col_vals = Vec::with_capacity(est_nnz);
    col_starts.push(0);

    for (i, &rkind) in row_kinds.iter().enumerate() {
        let copies = match rkind {
            PrimalRowKind::Free => 0,
            PrimalRowKind::Le(_) | PrimalRowKind::Ge(_) | PrimalRowKind::Eq(_) => 1,
            PrimalRowKind::Ranged(_, _) => 2,
        };
        for _ in 0..copies {
            for pos in lp.row_starts[i]..lp.row_starts[i + 1] {
                if let Some(dr) = primal_col_dual_row(col_kinds[lp.row_cols[pos]]) {
                    col_rows.push(dr);
                    col_vals.push(lp.row_vals[pos]);
                }
            }
            col_starts.push(col_rows.len());
        }
    }

    for &ckind in col_kinds {
        if let PrimalColKind::Boxed(dual_row, _, upper_shifted) = ckind {
            col_rows.push(dual_row);
            col_vals.push(if upper_shifted { 1.0 } else { -1.0 });
            col_starts.push(col_rows.len());
        }
    }
    debug_assert_eq!(col_starts.len(), dual_cols + 1);
    (col_starts, col_rows, col_vals)
}

struct DualCsr {
    starts: Vec<usize>,
    cols: Vec<usize>,
    vals: Vec<f64>,
    lhs: Vec<f64>,
    rhs: Vec<f64>,
}

fn build_dual_csr(
    lp: &LpProblem,
    col_kinds: &[PrimalColKind],
    row_kinds: &[PrimalRowKind],
    dual_rows: usize,
    nnz: usize,
) -> DualCsr {
    let mut row_starts = Vec::with_capacity(dual_rows + 1);
    let mut row_cols = Vec::with_capacity(nnz);
    let mut row_vals = Vec::with_capacity(nnz);
    let mut row_lhs = Vec::with_capacity(dual_rows);
    let mut row_rhs = Vec::with_capacity(dual_rows);
    row_starts.push(0);

    for (j, &ckind) in col_kinds.iter().enumerate() {
        let (lhs, rhs) = match ckind {
            PrimalColKind::Fixed => continue,
            PrimalColKind::Free(_) => (lp.obj[j], lp.obj[j]),
            PrimalColKind::LowerOnly(_) | PrimalColKind::Boxed(_, _, false) => {
                (f64::NEG_INFINITY, lp.obj[j])
            }
            PrimalColKind::UpperOnly(_) | PrimalColKind::Boxed(_, _, true) => {
                (lp.obj[j], f64::INFINITY)
            }
        };
        row_lhs.push(lhs);
        row_rhs.push(rhs);

        for pos in lp.col_starts[j]..lp.col_starts[j + 1] {
            let v = lp.col_vals[pos];
            match row_kinds[lp.col_rows[pos]] {
                PrimalRowKind::Free => {}
                PrimalRowKind::Le(c) | PrimalRowKind::Ge(c) | PrimalRowKind::Eq(c) => {
                    row_cols.push(c);
                    row_vals.push(v);
                }
                PrimalRowKind::Ranged(p, q) => {
                    row_cols.push(p);
                    row_vals.push(v);
                    row_cols.push(q);
                    row_vals.push(v);
                }
            }
        }
        if let PrimalColKind::Boxed(_, bound_col, upper_shifted) = ckind {
            row_cols.push(bound_col);
            row_vals.push(if upper_shifted { 1.0 } else { -1.0 });
        }
        row_starts.push(row_cols.len());
    }
    debug_assert_eq!(row_starts.len(), dual_rows + 1);
    debug_assert_eq!(row_vals.len(), nnz);
    DualCsr {
        starts: row_starts,
        cols: row_cols,
        vals: row_vals,
        lhs: row_lhs,
        rhs: row_rhs,
    }
}

pub(crate) fn build_dual_lp(lp: &LpProblem) -> Option<DualizedLp> {
    if lp.trivially_infeasible
        || lp.num_cols == 0
        || lp.num_rows == 0
        || has_infeasible_bounds_slices(&lp.col_lb, &lp.col_ub, &lp.row_lhs, &lp.row_rhs)
    {
        return None;
    }

    let (mut col_kinds, shifts, dual_rows, boxed_cols) = classify_primal_cols(lp)?;
    let (row_shift, shifted_offset) = compute_shifts(lp, &shifts)?;
    let meta = build_dual_col_meta(lp, &row_shift, &mut col_kinds, boxed_cols)?;
    let dual_cols = meta.obj.len();
    let (col_starts, col_rows, col_vals) =
        build_dual_csc(lp, &col_kinds, &meta.row_kinds, dual_cols);
    let nnz = col_vals.len();
    let csr = build_dual_csr(lp, &col_kinds, &meta.row_kinds, dual_rows, nnz);

    crate::work::add((dual_rows + dual_cols + nnz).max(1) as u64);

    let dual_lp = LpProblem {
        orig_sense: ObjSense::Minimize,
        min_obj_offset: -shifted_offset,
        num_cols: dual_cols,
        num_rows: dual_rows,
        obj: meta.obj,
        col_lb: meta.col_lb,
        col_ub: meta.col_ub,
        row_lhs: csr.lhs,
        row_rhs: csr.rhs,
        orig_row_map: vec![None; dual_rows],
        col_starts,
        col_rows,
        col_vals,
        row_starts: csr.starts,
        row_cols: csr.cols,
        row_vals: csr.vals,
        trivially_infeasible: false,
    };

    Some(DualizedLp {
        primal_num_cols: lp.num_cols,
        primal_num_rows: lp.num_rows,
        col_kinds,
        row_kinds: meta.row_kinds,
        dual_lp,
    })
}

enum MappedStatus {
    Basic,
    NonBasic(VarStatus),
    Invalid,
}

fn map_primal_col_status(
    ckind: PrimalColKind,
    dual_status: &[VarStatus],
    dn: usize,
) -> MappedStatus {
    match ckind {
        PrimalColKind::Fixed => MappedStatus::NonBasic(VarStatus::FIXED),
        PrimalColKind::Free(r) if dual_status[dn + r].is_basic() => {
            MappedStatus::NonBasic(VarStatus::ZERO)
        }
        PrimalColKind::LowerOnly(r) if dual_status[dn + r].is_basic() => {
            MappedStatus::NonBasic(VarStatus::AT_LOWER)
        }
        PrimalColKind::UpperOnly(r) if dual_status[dn + r].is_basic() => {
            MappedStatus::NonBasic(VarStatus::AT_UPPER)
        }
        PrimalColKind::Free(_) | PrimalColKind::LowerOnly(_) | PrimalColKind::UpperOnly(_) => {
            MappedStatus::Basic
        }
        PrimalColKind::Boxed(dual_row, bound_col, upper_shifted) => {
            let (s_b, v_b) = (
                dual_status[dn + dual_row].is_basic(),
                dual_status[bound_col].is_basic(),
            );
            let (s_st, v_st) = if upper_shifted {
                (VarStatus::AT_UPPER, VarStatus::AT_LOWER)
            } else {
                (VarStatus::AT_LOWER, VarStatus::AT_UPPER)
            };
            match (s_b, v_b) {
                (true, true) => MappedStatus::Invalid,
                (true, false) => MappedStatus::NonBasic(s_st),
                (false, true) => MappedStatus::NonBasic(v_st),
                (false, false) => MappedStatus::Basic,
            }
        }
    }
}

fn map_primal_row_status(rkind: PrimalRowKind, dual_status: &[VarStatus]) -> MappedStatus {
    match rkind {
        PrimalRowKind::Le(c) if dual_status[c].is_basic() => {
            MappedStatus::NonBasic(VarStatus::AT_UPPER)
        }
        PrimalRowKind::Ge(c) if dual_status[c].is_basic() => {
            MappedStatus::NonBasic(VarStatus::AT_LOWER)
        }
        PrimalRowKind::Eq(c) if dual_status[c].is_basic() => {
            MappedStatus::NonBasic(VarStatus::FIXED)
        }
        PrimalRowKind::Free
        | PrimalRowKind::Le(_)
        | PrimalRowKind::Ge(_)
        | PrimalRowKind::Eq(_) => MappedStatus::Basic,
        PrimalRowKind::Ranged(p, q) => match (dual_status[p].is_basic(), dual_status[q].is_basic())
        {
            (true, true) => MappedStatus::Invalid,
            (true, false) => MappedStatus::NonBasic(VarStatus::AT_LOWER),
            (false, true) => MappedStatus::NonBasic(VarStatus::AT_UPPER),
            (false, false) => MappedStatus::Basic,
        },
    }
}

impl DualizedLp {
    pub(crate) fn map_dual_basis_to_primal(&self, dual_basis: &Basis) -> Option<Basis> {
        let (n, m) = (self.primal_num_cols, self.primal_num_rows);
        let (dn, dm) = (self.dual_lp.num_cols, self.dual_lp.num_rows);
        if dual_basis.basic_vars.len() != dm || dual_basis.var_status.len() != dn + dm {
            return None;
        }

        let mut primal_status = vec![VarStatus::ZERO; n + m];
        let mut basic_struct_cols = Vec::with_capacity(dm);
        for (j, &ckind) in self.col_kinds.iter().enumerate() {
            match map_primal_col_status(ckind, &dual_basis.var_status, dn) {
                MappedStatus::NonBasic(st) => primal_status[j] = st,
                MappedStatus::Basic => basic_struct_cols.push(j),
                MappedStatus::Invalid => return None,
            }
        }

        let mut basic_vars = vec![usize::MAX; m];
        let mut free_slots = Vec::with_capacity(basic_struct_cols.len());
        for (i, &rkind) in self.row_kinds.iter().enumerate() {
            let logical = n + i;
            match map_primal_row_status(rkind, &dual_basis.var_status) {
                MappedStatus::NonBasic(st) => {
                    primal_status[logical] = st;
                    free_slots.push(i);
                }
                MappedStatus::Basic => {
                    basic_vars[i] = logical;
                    primal_status[logical] = VarStatus::basic(i);
                }
                MappedStatus::Invalid => return None,
            }
        }

        if free_slots.len() != basic_struct_cols.len() {
            return None;
        }
        for (slot, j) in free_slots.into_iter().zip(basic_struct_cols) {
            basic_vars[slot] = j;
            primal_status[j] = VarStatus::basic(slot);
        }

        Some(Basis {
            basic_vars,
            var_status: primal_status,
            dse_weights: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::lp::dual_simplex::solve_dual_simplex;
    use crate::lp::solve_lp_with_basis;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    struct Lcg(u64);

    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0
        }

        fn next_usize(&mut self, bound: usize) -> usize {
            (self.next_u64() >> 17) as usize % bound
        }

        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    fn build_lp(
        name: &str,
        sense: ObjSense,
        offset: f64,
        vars: Vec<Variable>,
        rows: Vec<ConstraintRow>,
    ) -> LpProblem {
        let prob = MipProblem::new(
            name.to_string(),
            "obj".to_string(),
            sense,
            offset,
            vars,
            rows,
        );
        LpProblem::from_mip(&prob, None, None)
    }

    fn assert_dual_csc_matches_csr(dual_lp: &LpProblem) {
        let mut from_csc: Vec<(usize, usize, u64)> = Vec::new();
        for c in 0..dual_lp.num_cols {
            for pos in dual_lp.col_starts[c]..dual_lp.col_starts[c + 1] {
                from_csc.push((dual_lp.col_rows[pos], c, dual_lp.col_vals[pos].to_bits()));
            }
        }
        let mut from_csr: Vec<(usize, usize, u64)> = Vec::new();
        for r in 0..dual_lp.num_rows {
            for pos in dual_lp.row_starts[r]..dual_lp.row_starts[r + 1] {
                from_csr.push((r, dual_lp.row_cols[pos], dual_lp.row_vals[pos].to_bits()));
            }
        }
        from_csc.sort_unstable();
        from_csr.sort_unstable();
        assert_eq!(from_csc, from_csr);
    }

    fn assert_dualized_matches_direct(lp: &LpProblem) {
        if let Some(d) = build_dual_lp(lp) {
            assert_dual_csc_matches_csr(&d.dual_lp);
        }
        let cfg = LpConfig::default();
        let ref_cfg = LpConfig {
            dualize: DualizePolicy::Disabled,
            ..cfg.clone()
        };
        let ref_sol = solve_dual_simplex(lp, None, &ref_cfg);
        let (_solver, dual_sol, basis_mapped, cleanup_iters) = solve_lp_dualized_inner(lp, &cfg);

        assert_eq!(dual_sol.status, ref_sol.status);
        if ref_sol.status == LpStatus::Optimal {
            assert!(basis_mapped);
            assert!(
                cleanup_iters <= 4,
                "expected near-zero cleanup pivots, got {cleanup_iters}"
            );
            assert!(dual_sol.safe_dual_bound.is_some());
            let tol = 1e-7 * (1.0 + ref_sol.obj_value.abs());
            assert!(
                (dual_sol.obj_value - ref_sol.obj_value).abs() <= tol,
                "obj mismatch: dualized={} vs direct={}",
                dual_sol.obj_value,
                ref_sol.obj_value
            );
            if let Some(sd) = dual_sol.safe_dual_bound {
                match lp.orig_sense {
                    ObjSense::Minimize => assert!(sd.value() <= dual_sol.obj_value + tol),
                    ObjSense::Maximize => assert!(sd.value() >= dual_sol.obj_value - tol),
                }
            }
            for j in 0..lp.num_cols {
                let x = dual_sol.primal[j];
                assert!(x >= lp.col_lb[j] - 1e-6 && x <= lp.col_ub[j] + 1e-6);
            }
            for r in 0..lp.num_rows {
                let mut act = 0.0;
                for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
                    act += lp.row_vals[pos] * dual_sol.primal[lp.row_cols[pos]];
                }
                assert!(act >= lp.row_lhs[r] - 1e-6 && act <= lp.row_rhs[r] + 1e-6);
            }
            let warm_sol = solve_lp_with_basis(lp, &dual_sol.basis, &ref_cfg);
            assert_eq!(warm_sol.status, LpStatus::Optimal);
            assert_eq!(warm_sol.iters, 0);
            assert!((warm_sol.obj_value - ref_sol.obj_value).abs() <= tol);
        }
    }

    fn cont_var(name: &str, lb: f64, ub: f64, obj: f64) -> Variable {
        Variable {
            name: name.to_string(),
            var_type: VarType::Continuous,
            lb,
            ub,
            obj,
        }
    }

    fn row(name: &str, sense: RowSense, lhs: f64, rhs: f64, terms: &[(u32, f64)]) -> ConstraintRow {
        ConstraintRow {
            name: name.to_string(),
            sense,
            lhs,
            rhs,
            cols: terms.iter().map(|&(c, _)| ColIdx(c)).collect(),
            vals: terms.iter().map(|&(_, v)| v).collect(),
        }
    }

    #[test]
    fn dualize_matches_direct_across_all_row_and_col_bound_types() {
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            let vars = vec![
                cont_var("x0", 0.0, 5.0, -3.5),
                cont_var("x1", -8.0, 0.0, 2.0),
                cont_var("x2", -3.0, 4.0, -1.25),
                cont_var("x3", 2.0, f64::INFINITY, 1.5),
                cont_var("x4", f64::NEG_INFINITY, -1.0, -2.5),
                cont_var("x5", f64::NEG_INFINITY, f64::INFINITY, 0.75),
                cont_var("x6", 3.0, 3.0, 4.0),
                cont_var("x7_empty_boxed", -2.0, 5.0, -1.0),
                cont_var("x8_empty_lb", 1.0, f64::INFINITY, 2.0),
            ];
            let rows = vec![
                row(
                    "le",
                    RowSense::Le,
                    f64::NEG_INFINITY,
                    12.0,
                    &[(0, 2.0), (1, -1.0), (3, 1.0), (6, 1.0)],
                ),
                row(
                    "ge",
                    RowSense::Ge,
                    -4.0,
                    f64::INFINITY,
                    &[(1, 1.0), (2, 2.0), (4, -1.0), (5, 1.0)],
                ),
                row(
                    "eq",
                    RowSense::Eq,
                    5.0,
                    5.0,
                    &[(0, 1.0), (2, 1.0), (5, -2.0), (6, 1.0)],
                ),
                row(
                    "ranged1",
                    RowSense::Le,
                    1.0,
                    6.0,
                    &[(0, 1.0), (2, -1.0), (3, 1.0)],
                ),
                row(
                    "ranged2",
                    RowSense::Le,
                    -10.0,
                    2.0,
                    &[(1, 1.0), (4, 2.0), (5, 1.0)],
                ),
                row(
                    "redundant",
                    RowSense::Le,
                    f64::NEG_INFINITY,
                    100.0,
                    &[(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0)],
                ),
            ];
            let lp = build_lp("all_types", sense, 7.25, vars, rows);
            assert_dualized_matches_direct(&lp);
        }
    }

    #[test]
    fn dualize_handles_infeasible_and_unbounded_lps() {
        let infeas_vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 2.0,
                obj: 1.0,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 2.0,
                obj: 1.0,
            },
        ];
        let infeas_rows = vec![
            ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "r1".to_string(),
                sense: RowSense::Ge,
                lhs: 3.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
        ];
        let lp_inf = build_lp("infeas", ObjSense::Minimize, 0.0, infeas_vars, infeas_rows);
        assert_dualized_matches_direct(&lp_inf);

        let unb_vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: f64::INFINITY,
                obj: -1.0,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: f64::INFINITY,
                obj: -2.0,
            },
        ];
        let unb_rows = vec![ConstraintRow {
            name: "r0".to_string(),
            sense: RowSense::Ge,
            lhs: 1.0,
            rhs: f64::INFINITY,
            cols: vec![ColIdx(0), ColIdx(1)],
            vals: vec![1.0, 1.0],
        }];
        let lp_unb = build_lp("unb", ObjSense::Minimize, 0.0, unb_vars, unb_rows);
        assert_dualized_matches_direct(&lp_unb);
    }

    fn build_synthetic_row_heavy_lp(n: usize, m: usize, seed: u64) -> LpProblem {
        let mut rng = Lcg(seed);
        let vars: Vec<Variable> = (0..n)
            .map(|j| {
                let (lb, ub) = match j % 5 {
                    0 => (0.0, 1.0),
                    1 => (-2.0, 0.0),
                    2 => (0.0, f64::INFINITY),
                    3 => (1.0, 4.0),
                    _ => (0.0, 2.0),
                };
                cont_var(&format!("x{j}"), lb, ub, -5.0 + 10.0 * rng.next_f64())
            })
            .collect();
        let x_feas: Vec<f64> = vars
            .iter()
            .map(|v| match (v.lb.is_finite(), v.ub.is_finite()) {
                (true, true) => f64::midpoint(v.lb, v.ub),
                (true, false) => v.lb + 0.5,
                (false, true) => v.ub - 0.5,
                (false, false) => 0.0,
            })
            .collect();

        let mut rows = Vec::with_capacity(m);
        for r in 0..m {
            let k = 2 + rng.next_usize(4);
            let mut cols = Vec::with_capacity(k);
            while cols.len() < k {
                let c = rng.next_usize(n);
                if !cols.contains(&c) {
                    cols.push(c);
                }
            }
            cols.sort_unstable();
            let vals: Vec<f64> = (0..k).map(|_| 1.0 + (rng.next_usize(3) as f64)).collect();
            let act: f64 = cols
                .iter()
                .zip(vals.iter())
                .map(|(&c, &v)| v * x_feas[c])
                .sum();
            let (sense, lhs, rhs) = if r % 17 == 0 {
                (
                    RowSense::Le,
                    act - (1.0 + 3.0 * rng.next_f64()),
                    act + (1.0 + 3.0 * rng.next_f64()),
                )
            } else if r % 11 == 0 {
                (
                    RowSense::Ge,
                    act - (0.5 + 2.0 * rng.next_f64()),
                    f64::INFINITY,
                )
            } else {
                (
                    RowSense::Le,
                    f64::NEG_INFINITY,
                    act + (0.5 + 3.0 * rng.next_f64()),
                )
            };
            rows.push(ConstraintRow {
                name: format!("r{r}"),
                sense,
                lhs,
                rhs,
                cols: cols.into_iter().map(|c| ColIdx(c as u32)).collect(),
                vals,
            });
        }
        build_lp("row_heavy", ObjSense::Minimize, 1.5, vars, rows)
    }

    #[test]
    fn dualize_row_heavy_lp_hits_sifting_matches_direct_and_is_bit_deterministic() {
        let lp = build_synthetic_row_heavy_lp(48, 2_400, 777);
        let cfg = LpConfig::default();
        assert!(should_dualize(&lp, &cfg));
        assert!(!should_dualize(
            &lp,
            &LpConfig {
                dualize: DualizePolicy::Disabled,
                ..cfg.clone()
            }
        ));
        assert!(!should_dualize(
            &lp,
            &LpConfig {
                dual_obj_cutoff: Some(0.0),
                ..cfg.clone()
            }
        ));
        assert_dualized_matches_direct(&lp);

        let sol_a = solve_lp_dualized(&lp, &cfg).1;
        let sol_b = solve_lp_dualized(&lp, &cfg).1;
        assert_eq!(sol_a.status, LpStatus::Optimal);
        assert_eq!(sol_a.obj_value.to_bits(), sol_b.obj_value.to_bits());
        assert_eq!(
            sol_a.safe_dual_bound.map(|d| d.0.to_bits()),
            sol_b.safe_dual_bound.map(|d| d.0.to_bits())
        );
        assert_eq!(sol_a.iters, sol_b.iters);
        for (&a, &b) in sol_a.primal.iter().zip(sol_b.primal.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn dualize_policy_forced_triggers_on_small_lp_and_matches_disabled() {
        let lp = build_lp(
            "small_forced",
            ObjSense::Minimize,
            3.0,
            vec![
                cont_var("x0", 0.0, 5.0, -4.0),
                cont_var("x1", 0.0, 4.0, -3.0),
            ],
            vec![
                row(
                    "r0",
                    RowSense::Le,
                    f64::NEG_INFINITY,
                    8.0,
                    &[(0, 2.0), (1, 1.0)],
                ),
                row(
                    "r1",
                    RowSense::Le,
                    f64::NEG_INFINITY,
                    7.0,
                    &[(0, 1.0), (1, 2.0)],
                ),
            ],
        );
        assert!(!should_dualize(&lp, &LpConfig::default()));
        let forced_cfg = LpConfig {
            dualize: DualizePolicy::Forced,
            ..LpConfig::default()
        };
        assert!(should_dualize(&lp, &forced_cfg));
        assert!(!should_dualize(
            &lp,
            &LpConfig {
                dual_obj_cutoff: Some(0.0),
                ..forced_cfg.clone()
            }
        ));
        let disabled_cfg = LpConfig {
            dualize: DualizePolicy::Disabled,
            ..LpConfig::default()
        };
        let sol_forced = solve_lp_entry(&lp, &forced_cfg);
        let sol_disabled = solve_lp_entry(&lp, &disabled_cfg);
        assert_eq!(sol_forced.status, LpStatus::Optimal);
        assert_eq!(sol_disabled.status, LpStatus::Optimal);
        assert!((sol_forced.obj_value - sol_disabled.obj_value).abs() < 1e-8);
    }
}

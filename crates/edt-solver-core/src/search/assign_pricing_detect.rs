//! Structural detection and fast O(m) rejection screen for assignment-with-resources MIPs.

#[path = "assign_pricing_parse.rs"]
mod parse;

use crate::problem::{ConstraintRow, MipProblem, RowSense};
use crate::reformulate::Rat128;
use parse::{
    ParsedResourceRow, TOL, collect_fixed_and_degrees, is_all_fixed_row_satisfied, is_bin01_var,
    is_fixed_var, is_overflow_slack_candidate, obj_min_sign, scale_resource, try_parse_job_row,
    try_parse_machine_card_row, try_parse_resource_row,
};
use std::collections::BTreeMap;

const MAX_MACHINES: usize = 4_096;
const MAX_JOBS: usize = 4_096;
const MAX_RESOURCES_PER_MACHINE: usize = 16;

/// Whether the detected assignment model accounts for every variable and constraint of the MIP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelCoverage {
    /// Every variable and every non-Free row is exactly represented; global bounds are certifiable.
    Complete,
    /// Unaccounted rows or variables exist; only verified primal incumbents may be extracted.
    Partial,
}

/// Assignment row sense for a job (`sum_m x_{j,m} == 1` or `>= 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum JobSense {
    Eq,
    Ge,
}

/// Resource capacity type on a machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ResourceKind {
    Overflow,
    Hard,
}

/// A single job row in the detected assignment model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssignmentJob {
    pub job_idx: usize,
    pub row_idx: usize,
    pub sense: JobSense,
}

/// An allowed job on a machine type with its canonical minimization direct cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct AllowedJob {
    pub job_idx: usize,
    pub direct_cost: Rat128,
}

/// Integer-scaled resource specification on a [`MachineType`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ScaledResource {
    pub kind: ResourceKind,
    pub cap: u64,
    pub scaled_penalty: Rat128,
    pub weights: Vec<u64>,
}

/// Physical resource metadata retained for exact solution reconstruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalResource {
    pub row_idx: usize,
    pub kind: ResourceKind,
    pub slack_col: Option<usize>,
    pub alpha: Rat128,
    pub orig_cap: Rat128,
    pub orig_weights: Vec<Rat128>,
}

/// One physical machine belonging to a [`MachineType`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalMachine {
    pub machine_idx: usize,
    pub job_cols: Vec<Option<usize>>,
    pub resources: Vec<PhysicalResource>,
}

/// Group of identical physical machines sharing the same pricing subproblem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineType {
    pub type_id: usize,
    pub multiplicity: usize,
    pub min_card: usize,
    pub max_card: usize,
    pub allowed_jobs: Vec<AllowedJob>,
    pub resources: Vec<ScaledResource>,
    pub physical_machines: Vec<PhysicalMachine>,
}

/// Complete or partial assignment-with-resources structure extracted from a `MipProblem`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssignmentModel {
    pub coverage: ModelCoverage,
    pub num_vars: usize,
    pub num_rows: usize,
    pub base_min_offset: Rat128,
    pub fixed_vars: Vec<(usize, Rat128)>,
    pub jobs: Vec<AssignmentJob>,
    pub machine_types: Vec<MachineType>,
    pub num_physical_machines: usize,
}

fn cheap_is_assign_row(prob: &MipProblem, row: &ConstraintRow, work: &mut u64) -> bool {
    let sign = match row.sense {
        RowSense::Eq if (row.lhs - 1.0).abs() <= TOL && (row.rhs - 1.0).abs() <= TOL => 1.0,
        RowSense::Eq if (row.lhs + 1.0).abs() <= TOL && (row.rhs + 1.0).abs() <= TOL => -1.0,
        RowSense::Ge if (row.lhs - 1.0).abs() <= TOL && !row.rhs.is_finite() => 1.0,
        RowSense::Le if !row.lhs.is_finite() && (row.rhs + 1.0).abs() <= TOL => -1.0,
        _ => return false,
    };
    if row.cols.len() < 2 {
        return false;
    }
    let mut bin_cnt = 0usize;
    for (&c, &v) in row.cols.iter().zip(row.vals.iter()) {
        *work += 1;
        if v == 0.0 {
            continue;
        }
        let var = &prob.vars[c.as_usize()];
        if is_fixed_var(var) {
            if var.lb.abs() > TOL {
                return false;
            }
            continue;
        }
        if (v * sign - 1.0).abs() > TOL || !is_bin01_var(var) {
            return false;
        }
        bin_cnt += 1;
    }
    bin_cnt >= 2
}

fn cheap_is_overflow_row(
    prob: &MipProblem,
    row: &ConstraintRow,
    min_sign: f64,
    work: &mut u64,
) -> bool {
    let flip = match row.sense {
        RowSense::Le if !row.lhs.is_finite() && row.rhs.is_finite() => 1.0,
        RowSense::Ge if row.lhs.is_finite() && !row.rhs.is_finite() => -1.0,
        _ => return false,
    };
    if row.cols.len() < 2 {
        return false;
    }
    let (mut slacks, mut bins) = (0usize, 0usize);
    for (&c, &v) in row.cols.iter().zip(row.vals.iter()) {
        *work += 1;
        if v == 0.0 {
            continue;
        }
        let var = &prob.vars[c.as_usize()];
        if is_fixed_var(var) {
            continue;
        }
        let a = v * flip;
        if a < -TOL {
            if slacks > 0 || !is_overflow_slack_candidate(var, min_sign) {
                return false;
            }
            slacks += 1;
        } else if a > TOL {
            if !is_bin01_var(var) {
                return false;
            }
            bins += 1;
        }
    }
    slacks == 1 && bins >= 1
}

/// Fast zero-allocation O(m) screen rejecting models without assignment and overflow rows.
#[must_use]
pub fn passes_cheap_screen(prob: &MipProblem) -> bool {
    if prob.num_vars() < 4 || prob.num_rows() < 3 {
        crate::work::add(1);
        return false;
    }
    let min_sign = obj_min_sign(prob.obj_sense);
    let (mut work, mut assign_rows, mut overflow_rows) = (0u64, 0usize, 0usize);
    for row in &prob.rows {
        work += 1;
        if row.sense == RowSense::Free {
            continue;
        }
        if assign_rows < 2 && cheap_is_assign_row(prob, row, &mut work) {
            assign_rows += 1;
        } else if overflow_rows < 1 && cheap_is_overflow_row(prob, row, min_sign, &mut work) {
            overflow_rows += 1;
        }
        if assign_rows >= 2 && overflow_rows >= 1 {
            crate::work::add(work.max(1));
            return true;
        }
    }
    crate::work::add(work.max(1));
    false
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

struct MachineDraft {
    min_card: usize,
    max_card: usize,
    job_to_col: BTreeMap<usize, usize>,
    resources: Vec<(ScaledResource, PhysicalResource)>,
}

type MachineTypeKey = (usize, usize, Vec<AllowedJob>, Vec<ScaledResource>);

fn build_machine_types(
    drafts: Vec<MachineDraft>,
    n_jobs: usize,
    prob: &MipProblem,
    min_sign: f64,
) -> Option<Vec<MachineType>> {
    let mut grouped: BTreeMap<MachineTypeKey, Vec<PhysicalMachine>> = BTreeMap::new();
    for (m_idx, mut draft) in drafts.into_iter().enumerate() {
        let n_allowed = draft.job_to_col.len();
        if n_allowed == 0
            || draft.min_card > draft.max_card
            || draft.min_card > n_allowed
            || draft.resources.is_empty()
            || draft.resources.len() > MAX_RESOURCES_PER_MACHINE
        {
            return None;
        }
        let max_card = draft.max_card.min(n_allowed);
        let mut allowed_jobs = Vec::with_capacity(n_allowed);
        let mut job_cols = vec![None; n_jobs];
        for (&j, &col) in &draft.job_to_col {
            allowed_jobs.push(AllowedJob {
                job_idx: j,
                direct_cost: Rat128::from_f64_exact(min_sign * prob.vars[col].obj)?,
            });
            job_cols[j] = Some(col);
        }
        draft.resources.sort_by(|a, b| a.0.cmp(&b.0));
        let (scaled, phys): (Vec<_>, Vec<_>) = draft.resources.into_iter().unzip();
        grouped
            .entry((draft.min_card, max_card, allowed_jobs, scaled))
            .or_default()
            .push(PhysicalMachine {
                machine_idx: m_idx,
                job_cols,
                resources: phys,
            });
    }
    Some(
        grouped
            .into_iter()
            .enumerate()
            .map(
                |(type_id, ((min_card, max_card, allowed_jobs, resources), physical_machines))| {
                    MachineType {
                        type_id,
                        multiplicity: physical_machines.len(),
                        min_card,
                        max_card,
                        allowed_jobs,
                        resources,
                        physical_machines,
                    }
                },
            )
            .collect(),
    )
}

fn collect_machine_components(
    n_vars: usize,
    overflows: &[ParsedResourceRow],
) -> Option<(usize, Vec<Option<usize>>, Vec<usize>)> {
    let mut parent: Vec<usize> = (0..overflows.len()).collect();
    let mut first_ov: Vec<Option<usize>> = vec![None; n_vars];
    for (idx, ov) in overflows.iter().enumerate() {
        for &(col, _) in &ov.terms {
            if let Some(prev) = first_ov[col] {
                let (ra, rb) = (uf_find(&mut parent, prev), uf_find(&mut parent, idx));
                if ra != rb {
                    parent[ra.max(rb)] = ra.min(rb);
                }
            } else {
                first_ov[col] = Some(idx);
            }
        }
    }
    let mut root_map: BTreeMap<usize, usize> = BTreeMap::new();
    let mut ov_machine = vec![0usize; overflows.len()];
    for (idx, slot) in ov_machine.iter_mut().enumerate() {
        let root = uf_find(&mut parent, idx);
        let next = root_map.len();
        *slot = *root_map.entry(root).or_insert(next);
    }
    let n_machines = root_map.len();
    if n_machines == 0 || n_machines > MAX_MACHINES {
        return None;
    }
    let mut col_machine = vec![None; n_vars];
    for (idx, ov) in overflows.iter().enumerate() {
        for &(col, _) in &ov.terms {
            col_machine[col] = Some(ov_machine[idx]);
        }
    }
    Some((n_machines, col_machine, ov_machine))
}

fn collect_job_rows(
    prob: &MipProblem,
    fixed_val: &[Option<Rat128>],
    row_used: &mut [bool],
    col_machine: &[Option<usize>],
    n_machines: usize,
) -> Option<(Vec<AssignmentJob>, Vec<Option<usize>>)> {
    let mut jobs = Vec::new();
    let mut col_job = vec![None; prob.num_vars()];
    let mut seen_m = vec![u32::MAX; n_machines];
    for (r_idx, used) in row_used.iter_mut().enumerate() {
        if *used || prob.rows[r_idx].sense == RowSense::Free {
            continue;
        }
        let Some((sense, cols)) = try_parse_job_row(prob, r_idx, fixed_val) else {
            continue;
        };
        let tag = r_idx as u32;
        let valid = cols.iter().all(|&col| {
            let Some(mid) = col_machine[col] else {
                return false;
            };
            if seen_m[mid] == tag || col_job[col].is_some() {
                return false;
            }
            seen_m[mid] = tag;
            true
        });
        if !valid {
            continue;
        }
        if jobs.len() >= MAX_JOBS {
            return None;
        }
        let job_idx = jobs.len();
        *used = true;
        for &col in &cols {
            col_job[col] = Some(job_idx);
        }
        jobs.push(AssignmentJob {
            job_idx,
            row_idx: r_idx,
            sense,
        });
    }
    (jobs.len() >= 2).then_some((jobs, col_job))
}

fn single_machine_owner(
    row: &ConstraintRow,
    fixed_val: &[Option<Rat128>],
    col_machine: &[Option<usize>],
    col_job: &[Option<usize>],
) -> Option<usize> {
    let mut owner = None;
    for (&c, &v) in row.cols.iter().zip(row.vals.iter()) {
        if v == 0.0 || fixed_val[c.as_usize()].is_some() {
            continue;
        }
        let col = c.as_usize();
        let mid = col_machine[col]?;
        col_job[col]?;
        if owner.is_some_and(|prev| prev != mid) {
            return None;
        }
        owner = Some(mid);
    }
    owner
}

fn push_parsed_resource(
    draft: &mut MachineDraft,
    col_job: &[Option<usize>],
    res: ParsedResourceRow,
) -> Option<()> {
    let allowed: Vec<usize> = draft.job_to_col.keys().copied().collect();
    let mut weights = vec![Rat128::ZERO; allowed.len()];
    for (col, w) in res.terms {
        let pos = allowed.binary_search(&col_job[col]?).ok()?;
        weights[pos] = weights[pos].checked_add(w)?;
    }
    let scaled = scale_resource(res.kind, res.cap, res.penalty, &weights)?;
    let phys = PhysicalResource {
        row_idx: res.row_idx,
        kind: res.kind,
        slack_col: res.slack_col,
        alpha: res.alpha,
        orig_cap: res.cap,
        orig_weights: weights,
    };
    draft.resources.push((scaled, phys));
    Some(())
}

struct DraftInputs<'a> {
    prob: &'a MipProblem,
    fixed_val: &'a [Option<Rat128>],
    col_machine: &'a [Option<usize>],
    col_job: &'a [Option<usize>],
    ov_machine: &'a [usize],
    n_machines: usize,
    min_sign: f64,
}

fn populate_machine_drafts(
    inp: &DraftInputs<'_>,
    overflows: Vec<ParsedResourceRow>,
    row_used: &mut [bool],
    var_used: &mut [bool],
) -> Option<Vec<MachineDraft>> {
    let mut drafts: Vec<MachineDraft> = (0..inp.n_machines)
        .map(|_| MachineDraft {
            min_card: 0,
            max_card: usize::MAX,
            job_to_col: BTreeMap::new(),
            resources: Vec::new(),
        })
        .collect();
    for (col, (&m_opt, &j_opt)) in inp.col_machine.iter().zip(inp.col_job.iter()).enumerate() {
        if let Some(mid) = m_opt {
            if drafts[mid].job_to_col.insert(j_opt?, col).is_some() {
                return None;
            }
            var_used[col] = true;
        }
    }
    for d in &mut drafts {
        d.max_card = d.job_to_col.len();
    }
    for (ov_idx, ov) in overflows.into_iter().enumerate() {
        push_parsed_resource(&mut drafts[inp.ov_machine[ov_idx]], inp.col_job, ov)?;
    }
    for (r_idx, used) in row_used.iter_mut().enumerate() {
        if *used || inp.prob.rows[r_idx].sense == RowSense::Free {
            continue;
        }
        let Some(mid) = single_machine_owner(
            &inp.prob.rows[r_idx],
            inp.fixed_val,
            inp.col_machine,
            inp.col_job,
        ) else {
            continue;
        };
        if let Some((mn, mx)) = try_parse_machine_card_row(
            &inp.prob.rows[r_idx],
            inp.fixed_val,
            drafts[mid].job_to_col.len(),
        ) {
            if let Some(v) = mn {
                drafts[mid].min_card = drafts[mid].min_card.max(v);
            }
            if let Some(v) = mx {
                drafts[mid].max_card = drafts[mid].max_card.min(v);
            }
            *used = true;
        } else if let Some(hard) =
            try_parse_resource_row(inp.prob, r_idx, None, inp.fixed_val, inp.min_sign, false)
        {
            push_parsed_resource(&mut drafts[mid], inp.col_job, hard)?;
            *used = true;
        }
    }
    Some(drafts)
}

/// Detects an assignment-with-resources structure on `prob`, returning `None` if absent.
#[must_use]
pub fn detect_assignment_structure(prob: &MipProblem) -> Option<AssignmentModel> {
    if !passes_cheap_screen(prob) {
        return None;
    }
    let min_sign = obj_min_sign(prob.obj_sense);
    let scan = collect_fixed_and_degrees(prob, min_sign)?;
    let (base_min_offset, fixed_val, fixed_vars, all_fixed_exact, col_deg) = (
        scan.base_offset,
        scan.fixed_val,
        scan.fixed_vars,
        scan.all_fixed_exact,
        scan.col_deg,
    );

    let (n_vars, n_rows) = (prob.num_vars(), prob.num_rows());
    let mut row_used = vec![false; n_rows];
    let mut var_used = vec![false; n_vars];
    for &(j, _) in &fixed_vars {
        var_used[j] = true;
    }

    let mut overflows = Vec::new();
    for (r_idx, used) in row_used.iter_mut().enumerate() {
        if prob.rows[r_idx].sense == RowSense::Free {
            continue;
        }
        if let Some(ov) =
            try_parse_resource_row(prob, r_idx, Some(&col_deg), &fixed_val, min_sign, true)
        {
            *used = true;
            if let Some(sc) = ov.slack_col {
                var_used[sc] = true;
            }
            overflows.push(ov);
        }
    }
    if overflows.is_empty() {
        return None;
    }

    let (n_machines, col_machine, ov_machine) = collect_machine_components(n_vars, &overflows)?;
    let (jobs, col_job) =
        collect_job_rows(prob, &fixed_val, &mut row_used, &col_machine, n_machines)?;
    let draft_inp = DraftInputs {
        prob,
        fixed_val: &fixed_val,
        col_machine: &col_machine,
        col_job: &col_job,
        ov_machine: &ov_machine,
        n_machines,
        min_sign,
    };
    let drafts = populate_machine_drafts(&draft_inp, overflows, &mut row_used, &mut var_used)?;

    let all_rows_covered = row_used.iter().enumerate().all(|(r_idx, &u)| {
        u || prob.rows[r_idx].sense == RowSense::Free
            || is_all_fixed_row_satisfied(&prob.rows[r_idx], &fixed_val)
    });
    let coverage = if all_fixed_exact && var_used.iter().all(|&u| u) && all_rows_covered {
        ModelCoverage::Complete
    } else {
        ModelCoverage::Partial
    };

    let machine_types = build_machine_types(drafts, jobs.len(), prob, min_sign)?;
    Some(AssignmentModel {
        coverage,
        num_vars: n_vars,
        num_rows: n_rows,
        base_min_offset,
        fixed_vars,
        jobs,
        machine_types,
        num_physical_machines: n_machines,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ObjSense, VarType, Variable};

    fn tiny_assignment_mip(sense: ObjSense, extra_side_row: bool) -> MipProblem {
        let sign = match sense {
            ObjSense::Minimize => 1.0,
            ObjSense::Maximize => -1.0,
        };
        let mut vars = Vec::new();
        for m in 0..2u32 {
            for j in 0..3u32 {
                vars.push(Variable {
                    name: format!("x_{m}_{j}"),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: sign * f64::from(j + 1) * 0.5,
                });
            }
        }
        for m in 0..2u32 {
            vars.push(Variable {
                name: format!("s_{m}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: f64::INFINITY,
                obj: sign * 2.0,
            });
        }
        let mut rows = Vec::new();
        for j in 0..3u32 {
            rows.push(ConstraintRow {
                name: format!("job_{j}"),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(j), ColIdx(3 + j)],
                vals: vec![1.0, 1.0],
            });
        }
        for m in 0..2u32 {
            rows.push(ConstraintRow {
                name: format!("ov_{m}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 4.5,
                cols: vec![
                    ColIdx(m * 3),
                    ColIdx(m * 3 + 1),
                    ColIdx(m * 3 + 2),
                    ColIdx(6 + m),
                ],
                vals: vec![2.5, 3.0, 1.5, -1.0],
            });
            rows.push(ConstraintRow {
                name: format!("card_{m}"),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(m * 3), ColIdx(m * 3 + 1), ColIdx(m * 3 + 2)],
                vals: vec![1.0, 1.0, 1.0],
            });
        }
        if extra_side_row {
            rows.push(ConstraintRow {
                name: "side".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(4)],
                vals: vec![1.0, 1.0],
            });
        }
        MipProblem::new("tiny_assign".into(), "obj".into(), sense, 1.25, vars, rows)
    }

    #[test]
    fn detects_complete_and_partial_models_across_senses() {
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            let complete = tiny_assignment_mip(sense, false);
            assert!(passes_cheap_screen(&complete));
            let model = detect_assignment_structure(&complete);
            assert!(model.is_some());
            if let Some(m) = model {
                assert_eq!(m.coverage, ModelCoverage::Complete);
                assert_eq!(m.jobs.len(), 3);
                assert_eq!(m.num_physical_machines, 2);
                assert_eq!(m.machine_types.len(), 1);
                assert_eq!(m.machine_types[0].multiplicity, 2);
                assert_eq!(m.machine_types[0].min_card, 1);
                assert_eq!(m.machine_types[0].resources.len(), 1);
                assert_eq!(m.machine_types[0].resources[0].cap, 9);
                assert_eq!(m.machine_types[0].resources[0].weights, vec![5, 6, 3]);
                assert_eq!(m.machine_types[0].resources[0].scaled_penalty, Rat128::ONE);
            }

            let partial = tiny_assignment_mip(sense, true);
            let pmodel = detect_assignment_structure(&partial);
            assert!(pmodel.is_some());
            if let Some(m) = pmodel {
                assert_eq!(m.coverage, ModelCoverage::Partial);
            }
        }
    }

    #[test]
    fn cheap_screen_rejects_unrelated_knapsack() {
        let vars: Vec<Variable> = (0..6u32)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -f64::from(j + 1),
            })
            .collect();
        let rows = vec![ConstraintRow {
            name: "cap".into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 5.0,
            cols: (0..6u32).map(ColIdx).collect(),
            vals: vec![2.0; 6],
        }];
        let prob = MipProblem::new(
            "knap".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        assert!(!passes_cheap_screen(&prob));
        assert!(detect_assignment_structure(&prob).is_none());
    }
}

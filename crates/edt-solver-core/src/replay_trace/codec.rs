use crate::lp::LpProblem;
use crate::problem::{MipProblem, ObjSense, RowSense, VarType};
use crate::replay_trace::{ReplayRecord, SUMMARY_RESERVE_BYTES};
use crate::toggles::{Component, SolverToggles};

#[inline]
fn usize_json_upper(n: usize) -> usize {
    (n.checked_ilog10().unwrap_or(0) + 1) as usize
}

#[inline]
fn f64_json_upper(v: f64) -> usize {
    if !v.is_finite() {
        6
    } else if v.fract() == 0.0 && v.abs() <= 1.0 {
        5
    } else if v.fract() == 0.0 && v.abs() < 1_000_000.0 {
        10
    } else {
        25
    }
}

#[inline]
fn str_json_upper(s: &str) -> usize {
    2 + s
        .bytes()
        .map(|b| match b {
            0..=0x1f => 6,
            b'"' | b'\\' => 2,
            _ => 1,
        })
        .sum::<usize>()
}

/// Strict upper bound on the serialized JSONL byte length of `rec` (including `\n`).
#[must_use]
pub fn estimate_record_bytes(rec: &ReplayRecord) -> usize {
    match rec {
        ReplayRecord::Header(h) => {
            340 + str_json_upper(&h.instance)
                + str_json_upper(&h.model_fingerprint)
                + str_json_upper(&h.lp_method)
                + h.disabled_components
                    .iter()
                    .map(|s| str_json_upper(s) + 1)
                    .sum::<usize>()
        }
        ReplayRecord::Epoch(e) => {
            let lb_b: usize = e.base_lb.iter().map(|b| f64_json_upper(b.0) + 1).sum();
            let ub_b: usize = e.base_ub.iter().map(|b| f64_json_upper(b.0) + 1).sum();
            let int_b: usize = e.int_vars.iter().map(|&j| usize_json_upper(j) + 1).sum();
            360 + str_json_upper(&e.matrix_fingerprint) + lb_b + ub_b + int_b
        }
        ReplayRecord::NodeLp(n) => {
            let delta_b: usize = n
                .bound_deltas
                .iter()
                .map(|&(j, l, u)| {
                    usize_json_upper(j) + f64_json_upper(l.0) + f64_json_upper(u.0) + 5
                })
                .sum();
            let cert_b = n.certificate.as_ref().map_or(4, |c| {
                96 + c
                    .rows
                    .iter()
                    .map(|r| {
                        let cb: usize = r.cols.iter().map(|&j| usize_json_upper(j) + 1).sum();
                        let vb: usize = r.vals.iter().map(|&v| f64_json_upper(v) + 1).sum();
                        140 + cb + vb
                    })
                    .sum::<usize>()
            });
            520 + str_json_upper(&n.matrix_fingerprint) + delta_b + cert_b
        }
        ReplayRecord::Summary(_) => SUMMARY_RESERVE_BYTES,
    }
}

#[derive(Debug, Clone, Copy)]
struct DetHasher(u64);

impl DetHasher {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn write_u64(&mut self, v: u64) {
        self.0 ^= v;
        self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
    }

    fn write_f64(&mut self, v: f64) {
        let norm = if v == 0.0 { 0.0_f64 } else { v };
        self.write_u64(norm.to_bits());
    }

    fn finish_hex(self) -> String {
        format!("{:016x}", self.0)
    }
}

const fn sense_tag(s: ObjSense) -> u64 {
    match s {
        ObjSense::Minimize => 1,
        ObjSense::Maximize => 2,
    }
}

const fn var_type_tag(vt: VarType) -> u64 {
    match vt {
        VarType::Continuous => 0,
        VarType::Integer => 1,
        VarType::Binary => 2,
    }
}

/// Deterministic 64-bit hex fingerprint of an original [`MipProblem`].
#[must_use]
pub fn fingerprint_mip(problem: &MipProblem) -> String {
    let mut h = DetHasher::new();
    h.write_u64(sense_tag(problem.obj_sense));
    h.write_f64(problem.obj_offset);
    h.write_u64(problem.vars.len() as u64);
    for v in &problem.vars {
        h.write_u64(var_type_tag(v.var_type));
        h.write_f64(v.lb);
        h.write_f64(v.ub);
        h.write_f64(v.obj);
    }
    h.write_u64(problem.rows.len() as u64);
    for r in &problem.rows {
        h.write_u64(match r.sense {
            RowSense::Le => 0,
            RowSense::Ge => 1,
            RowSense::Eq => 2,
            RowSense::Free => 3,
        });
        h.write_f64(r.lhs);
        h.write_f64(r.rhs);
        h.write_u64(r.cols.len() as u64);
        for (&c, &a) in r.cols.iter().zip(r.vals.iter()) {
            h.write_u64(u64::from(c.0));
            h.write_f64(a);
        }
    }
    h.finish_hex()
}

/// Deterministic 64-bit hex fingerprint of the transformed LP matrix, sides, and variable types.
#[must_use]
pub fn fingerprint_lp(lp: &LpProblem, reduced: &MipProblem) -> String {
    let mut h = DetHasher::new();
    h.write_u64(sense_tag(lp.orig_sense));
    h.write_f64(lp.min_obj_offset);
    h.write_u64(lp.num_cols as u64);
    h.write_u64(lp.num_rows as u64);
    for (j, &c_obj) in lp.obj.iter().enumerate().take(lp.num_cols) {
        let vt = reduced
            .vars
            .get(j)
            .map_or(VarType::Continuous, |v| v.var_type);
        h.write_u64(var_type_tag(vt));
        h.write_f64(c_obj);
    }
    for r in 0..lp.num_rows {
        h.write_f64(lp.row_lhs[r]);
        h.write_f64(lp.row_rhs[r]);
        let (start, end) = (lp.row_starts[r], lp.row_starts[r + 1]);
        h.write_u64((end - start) as u64);
        for pos in start..end {
            h.write_u64(lp.row_cols[pos] as u64);
            h.write_f64(lp.row_vals[pos]);
        }
    }
    h.finish_hex()
}

#[must_use]
pub(crate) fn disabled_component_names(toggles: &SolverToggles) -> Vec<String> {
    Component::ALL
        .iter()
        .filter(|&&c| c.default_enabled() && !toggles.is_enabled(c))
        .map(|c| c.as_str().to_string())
        .collect()
}

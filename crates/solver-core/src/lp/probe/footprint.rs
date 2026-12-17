//! Parent checkpoint payload accounting for [`DualSimplexSolver`] and [`ProbeParentSnapshot`].
//!
//! Counts cloned slice lengths (since spare `Vec` capacity is not copied) and uses exhaustive
//! struct destructuring so adding a snapshot field fails to compile until accounted for.

use super::{DualSimplexSolver, ProbeParentSnapshot};
use std::mem::size_of_val;

impl DualSimplexSolver {
    pub(super) fn snapshot_bytes(&self) -> usize {
        size_of::<ProbeParentSnapshot>()
            + self.factor.snapshot_bytes()
            + size_of_val(self.basic_vars.as_slice())
            + size_of_val(self.var_status.as_slice())
            + size_of_val(self.x_basic.as_slice())
            + self.model.num_cols() * size_of::<f64>()
            + size_of_val(self.dual_y.as_slice())
            + size_of_val(self.reduced_costs.as_slice())
            + size_of_val(self.dse_weights.as_slice())
    }
}

impl ProbeParentSnapshot {
    /// Total inline and heap payload bytes owned by this snapshot (excludes spare capacities).
    #[must_use]
    pub fn payload_bytes(&self) -> usize {
        let Self {
            basic_vars,
            var_status,
            x_basic,
            nonbasic_vals,
            dual_y,
            reduced_costs,
            dse_weights,
            factor,
            refactor_count_at_snap: _,
        } = self;
        size_of::<Self>()
            + factor.payload_bytes()
            + size_of_val(basic_vars.as_slice())
            + size_of_val(var_status.as_slice())
            + size_of_val(x_basic.as_slice())
            + size_of_val(nonbasic_vals.as_slice())
            + size_of_val(dual_y.as_slice())
            + size_of_val(reduced_costs.as_slice())
            + size_of_val(dse_weights.as_slice())
    }
}

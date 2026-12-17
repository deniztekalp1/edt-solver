//! Parent checkpoint payload. Count cloned lengths, since spare Vec capacity is not copied.
use super::{DualSimplexSolver, ProbeParentSnapshot};
use std::mem::size_of_val;

impl DualSimplexSolver {
    pub(super) fn snapshot_bytes(&self) -> usize {
        size_of::<ProbeParentSnapshot>()
            + self.factor.clone_bytes()
            + size_of_val(self.basic_vars.as_slice())
            + size_of_val(self.var_status.as_slice())
            + size_of_val(self.x_basic.as_slice())
            + self.model.num_cols() * size_of::<f64>()
            + size_of_val(self.dual_y.as_slice())
            + size_of_val(self.reduced_costs.as_slice())
            + size_of_val(self.dse_weights.as_slice())
    }
}

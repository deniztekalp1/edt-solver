//! Payload copied by the derived factor clone, including solve scratch and both U arenas.
use super::BasisFactor;
use std::mem::size_of_val;

impl BasisFactor {
    pub(in crate::lp) fn clone_bytes(&self) -> usize {
        self.u_cols.clone_bytes()
            + self.u_rows.clone_bytes()
            + size_of_val(self.row_perm.as_slice())
            + size_of_val(self.row_inv.as_slice())
            + size_of_val(self.col_perm.as_slice())
            + size_of_val(self.col_inv.as_slice())
            + size_of_val(self.l_col_starts.as_slice())
            + size_of_val(self.l_col_rows.as_slice())
            + size_of_val(self.l_col_vals.as_slice())
            + size_of_val(self.l_row_starts.as_slice())
            + size_of_val(self.l_row_cols.as_slice())
            + size_of_val(self.l_row_vals.as_slice())
            + size_of_val(self.u_diag.as_slice())
            + size_of_val(self.ft_eta_rows.as_slice())
            + size_of_val(self.ft_eta_starts.as_slice())
            + size_of_val(self.ft_eta_cols.as_slice())
            + size_of_val(self.ft_eta_vals.as_slice())
            + size_of_val(self.ft_eta_sigs.as_slice())
            + size_of_val(self.last_spike.as_slice())
            + size_of_val(self.work.as_slice())
            + size_of_val(self.mark.as_slice())
            + size_of_val(self.dfs_stack.as_slice())
            + size_of_val(self.order.as_slice())
            + size_of_val(self.seeds_buf.as_slice())
            + size_of_val(self.ft_r_buf.as_slice())
            + size_of_val(self.adaptive.active_bits.as_slice())
            + size_of_val(self.adaptive.summary_bits.as_slice())
            + size_of_val(self.adaptive.u_moved_mark.as_slice())
            + size_of_val(self.adaptive.u_moved_order.as_slice())
    }
}

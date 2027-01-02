use crate::lp::cholesky::{CholeskyError, MIN_DIAG_FLOOR};

pub(crate) const DENSE_TAIL_MIN: usize = 64;
const PANEL_NB: usize = 64;
const TILE_M: usize = 64;
const TILE_N: usize = 64;

#[inline]
const fn align4(n: usize) -> usize {
    (n + 3) & !3
}

#[inline]
fn fmadd(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

#[derive(Clone, Copy)]
struct PanelView<'a> {
    nb: usize,
    rem: usize,
    pw: &'a [[f64; 4]],
    pl: &'a [[f64; 8]],
}

#[derive(Clone, Copy)]
struct TrsmDims {
    j0: usize,
    nb: usize,
    rem: usize,
    ld: usize,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct DenseTail {
    pub(crate) dim: usize,
    pub(crate) ld: usize,
    pub(crate) l: Vec<f64>,
    pub(crate) raw_diag: Vec<f64>,
    w11: Vec<f64>,
    panel_w: Vec<[f64; 4]>,
    panel_l: Vec<[f64; 8]>,
}

impl DenseTail {
    pub(crate) fn new(dim: usize) -> Self {
        if dim == 0 {
            return Self::default();
        }
        let ld = align4(dim);
        let w_blocks = dim.div_ceil(4);
        let l_blocks = dim.div_ceil(8);
        Self {
            dim,
            ld,
            l: vec![0.0; dim * ld],
            raw_diag: vec![0.0; dim],
            w11: vec![0.0; PANEL_NB * PANEL_NB],
            panel_w: vec![[0.0; 4]; w_blocks * PANEL_NB],
            panel_l: vec![[0.0; 8]; l_blocks * PANEL_NB],
        }
    }

    pub(crate) fn clear_lower(&mut self) {
        let ld = self.ld;
        for r in 0..self.dim {
            self.l[r * ld..=r * ld + r].fill(0.0);
        }
    }

    pub(crate) fn factor(
        &mut self,
        d_tail: &mut [f64],
        reg_d: f64,
        regularized_pivots: &mut usize,
    ) -> Result<(), CholeskyError> {
        let d = self.dim;
        let ld = self.ld;
        let mut j0 = 0usize;
        while j0 < d {
            let j1 = (j0 + PANEL_NB).min(d);
            let nb = j1 - j0;

            self.factor_diag_panel(j0, nb, d_tail, reg_d, regularized_pivots)?;
            if j1 == d {
                break;
            }

            let rem = d - j1;
            let w_blocks = rem.div_ceil(4);
            let l_blocks = rem.div_ceil(8);
            for p in 0..nb {
                let src = &self.l[(j0 + p) * ld + j0..(j0 + p) * ld + j0 + p];
                self.w11[p * PANEL_NB..p * PANEL_NB + p].copy_from_slice(src);
            }
            let lower = &mut self.l[j1 * ld..];
            let dims = TrsmDims { j0, nb, rem, ld };
            trsm_and_pack_panel(
                dims,
                &self.w11,
                lower,
                &d_tail[j0..j1],
                &mut self.panel_w[..w_blocks * nb],
                &mut self.panel_l[..l_blocks * nb],
            );
            let panel = PanelView {
                nb,
                rem,
                pw: &self.panel_w[..w_blocks * nb],
                pl: &self.panel_l[..l_blocks * nb],
            };
            syrk_lower_blocked(&panel, j1, ld, lower);
            j0 = j1;
        }
        Ok(())
    }

    fn factor_diag_panel(
        &mut self,
        j0: usize,
        nb: usize,
        d_tail: &mut [f64],
        reg_d: f64,
        regularized_pivots: &mut usize,
    ) -> Result<(), CholeskyError> {
        let ld = self.ld;
        for p in 0..nb {
            let r = j0 + p;
            let row_base = r * ld + j0;
            for q in 0..p {
                let w_q = &self.w11[q * PANEL_NB..q * PANEL_NB + q];
                let l_p = &self.l[row_base..row_base + q];
                let dot = dot_slice(l_p, w_q);
                let w_pq = self.l[row_base + q] - dot;
                self.w11[p * PANEL_NB + q] = w_pq;
                self.l[row_base + q] = w_pq / d_tail[j0 + q];
            }
            let w_p = &self.w11[p * PANEL_NB..p * PANEL_NB + p];
            let l_p = &self.l[row_base..row_base + p];
            let diag_sub = dot_slice(l_p, w_p);
            let raw_diag = self.raw_diag[r];
            let mut dk = self.l[row_base + p] - diag_sub;
            if !dk.is_finite() || dk < -1e-2 * (1.0 + raw_diag.abs()) {
                return Err(CholeskyError::NumericalFailure);
            }
            let floor = MIN_DIAG_FLOOR.max(reg_d).max(1e-14 * raw_diag.abs());
            if dk < floor {
                dk = floor;
                *regularized_pivots += 1;
            }
            d_tail[r] = dk;
            self.l[row_base + p] = 1.0;
        }
        Ok(())
    }

    pub(crate) fn solve_l_forward(&self, rhs: &mut [f64]) {
        let d = self.dim;
        let ld = self.ld;
        for r in 1..d {
            let row = &self.l[r * ld..r * ld + r];
            rhs[r] -= dot_slice(row, &rhs[..r]);
        }
    }

    pub(crate) fn solve_lt_backward(&self, rhs: &mut [f64]) {
        let d = self.dim;
        let ld = self.ld;
        for r in (1..d).rev() {
            let xr = rhs[r];
            if xr != 0.0 {
                let row = &self.l[r * ld..r * ld + r];
                axpy_slice(&mut rhs[..r], row, xr);
            }
        }
    }
}

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let n4 = n & !3;
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut i = 0usize;
    while i < n4 {
        let ac = &a[i..i + 4];
        let bc = &b[i..i + 4];
        s0 = fmadd(ac[0], bc[0], s0);
        s1 = fmadd(ac[1], bc[1], s1);
        s2 = fmadd(ac[2], bc[2], s2);
        s3 = fmadd(ac[3], bc[3], s3);
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for k in n4..n {
        sum = fmadd(a[k], b[k], sum);
    }
    sum
}

#[inline]
fn axpy_slice(dst: &mut [f64], src: &[f64], scale: f64) {
    let n = dst.len().min(src.len());
    let dst = &mut dst[..n];
    let src = &src[..n];
    for k in 0..n {
        dst[k] = fmadd(-src[k], scale, dst[k]);
    }
}

fn trsm_and_pack_panel(
    dims: TrsmDims,
    l11: &[f64],
    lower: &mut [f64],
    d_panel: &[f64],
    panel_w: &mut [[f64; 4]],
    panel_l: &mut [[f64; 8]],
) {
    let TrsmDims { j0, nb, rem, ld } = dims;
    let nb = nb.min(PANEL_NB);
    let mut inv_d = [0.0_f64; PANEL_NB];
    for p in 0..nb {
        inv_d[p] = 1.0 / d_panel[p];
    }

    let rem_w_tail = rem % 4;
    if rem_w_tail != 0 {
        let last_blk = rem / 4;
        panel_w[last_blk * nb..(last_blk + 1) * nb].fill([0.0; 4]);
    }
    let rem_l_tail = rem % 8;
    if rem_l_tail != 0 {
        let last_blk = rem / 8;
        panel_l[last_blk * nb..(last_blk + 1) * nb].fill([0.0; 8]);
    }

    let mut ri = 0usize;
    while ri + 4 <= rem {
        let mut t0 = [0.0_f64; PANEL_NB];
        let mut t1 = [0.0_f64; PANEL_NB];
        let mut t2 = [0.0_f64; PANEL_NB];
        let mut t3 = [0.0_f64; PANEL_NB];
        let block = &mut lower[ri * ld..(ri + 4) * ld];
        let (b0, rest) = block.split_at_mut(ld);
        let (b1, rest) = rest.split_at_mut(ld);
        let (b2, b3) = rest.split_at_mut(ld);
        t0[..nb].copy_from_slice(&b0[j0..j0 + nb]);
        t1[..nb].copy_from_slice(&b1[j0..j0 + nb]);
        t2[..nb].copy_from_slice(&b2[j0..j0 + nb]);
        t3[..nb].copy_from_slice(&b3[j0..j0 + nb]);

        for p in 1..nb {
            let lrow = &l11[p * PANEL_NB..p * PANEL_NB + p];
            let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for (q, &lq) in lrow.iter().enumerate() {
                s0 = fmadd(t0[q], lq, s0);
                s1 = fmadd(t1[q], lq, s1);
                s2 = fmadd(t2[q], lq, s2);
                s3 = fmadd(t3[q], lq, s3);
            }
            t0[p] -= s0;
            t1[p] -= s1;
            t2[p] -= s2;
            t3[p] -= s3;
        }

        let wb_base = (ri / 4) * nb;
        let wb = &mut panel_w[wb_base..wb_base + nb];
        let lb_base = (ri / 8) * nb;
        let l_lane = ri & 7;
        let lb = &mut panel_l[lb_base..lb_base + nb];
        for p in 0..nb {
            let (w0, w1, w2, w3) = (t0[p], t1[p], t2[p], t3[p]);
            wb[p] = [w0, w1, w2, w3];
            let id = inv_d[p];
            let (l0, l1, l2, l3) = (w0 * id, w1 * id, w2 * id, w3 * id);
            t0[p] = l0;
            t1[p] = l1;
            t2[p] = l2;
            t3[p] = l3;
            lb[p][l_lane] = l0;
            lb[p][l_lane + 1] = l1;
            lb[p][l_lane + 2] = l2;
            lb[p][l_lane + 3] = l3;
        }
        b0[j0..j0 + nb].copy_from_slice(&t0[..nb]);
        b1[j0..j0 + nb].copy_from_slice(&t1[..nb]);
        b2[j0..j0 + nb].copy_from_slice(&t2[..nb]);
        b3[j0..j0 + nb].copy_from_slice(&t3[..nb]);
        ri += 4;
    }

    while ri < rem {
        let row = &mut lower[ri * ld + j0..ri * ld + j0 + nb];
        for p in 1..nb {
            let lrow = &l11[p * PANEL_NB..p * PANEL_NB + p];
            row[p] -= dot_slice(&row[..p], lrow);
        }
        let wb_base = (ri / 4) * nb;
        let w_lane = ri & 3;
        let lb_base = (ri / 8) * nb;
        let l_lane = ri & 7;
        let wb = &mut panel_w[wb_base..wb_base + nb];
        let lb = &mut panel_l[lb_base..lb_base + nb];
        for p in 0..nb {
            let w_val = row[p];
            let l_val = w_val * inv_d[p];
            row[p] = l_val;
            wb[p][w_lane] = w_val;
            lb[p][l_lane] = l_val;
        }
        ri += 1;
    }
}

fn syrk_lower_blocked(panel: &PanelView<'_>, j1: usize, ld: usize, lower: &mut [f64]) {
    let rem = panel.rem;
    let mut ib = 0usize;
    while ib < rem {
        let i_end = (ib + TILE_M).min(rem);
        let mut jb = 0usize;
        while jb < i_end {
            let j_end = (jb + TILE_N).min(i_end);
            let mut ri = ib;
            while ri + 4 <= i_end {
                let block = &mut lower[ri * ld..(ri + 4) * ld];
                let (b0, rest) = block.split_at_mut(ld);
                let (b1, rest) = rest.split_at_mut(ld);
                let (b2, b3) = rest.split_at_mut(ld);
                let rows = [
                    &mut b0[j1..j1 + rem],
                    &mut b1[j1..j1 + rem],
                    &mut b2[j1..j1 + rem],
                    &mut b3[j1..j1 + rem],
                ];
                update_4rows(panel, ri, jb, j_end, rows);
                ri += 4;
            }
            while ri < i_end {
                let row = &mut lower[ri * ld + j1..ri * ld + j1 + rem];
                let c_end = j_end.min(ri + 1);
                update_1row(panel, ri, jb, c_end, row);
                ri += 1;
            }
            jb += TILE_N;
        }
        ib += TILE_M;
    }
}

fn update_4rows(
    panel: &PanelView<'_>,
    ri: usize,
    jb: usize,
    j_end: usize,
    mut rows: [&mut [f64]; 4],
) {
    let nb = panel.nb;
    let wp_base = (ri / 4) * nb;
    let wp_block = &panel.pw[wp_base..wp_base + nb];
    let col_lim = j_end.min(ri + 4);
    let mut rj = jb;
    while rj + 8 <= col_lim && rj + 8 <= ri + 1 {
        let lp_base = (rj / 8) * nb;
        let lp_block = &panel.pl[lp_base..lp_base + nb];
        syrk_kernel_4x8(wp_block, lp_block, rj, &mut rows);
        rj += 8;
    }
    if rj < col_lim {
        for (r_off, row) in rows.iter_mut().enumerate() {
            let row_idx = ri + r_off;
            let c_end = col_lim.min(row_idx + 1);
            if rj < c_end {
                update_1row(panel, row_idx, rj, c_end, row);
            }
        }
    }
}

#[inline]
fn axpy8(acc: &mut [f64; 8], w: f64, lp: &[f64; 8]) {
    for k in 0..8 {
        acc[k] = fmadd(w, lp[k], acc[k]);
    }
}

#[inline]
fn syrk_kernel_4x8(
    wp_block: &[[f64; 4]],
    lp_block: &[[f64; 8]],
    rj: usize,
    rows: &mut [&mut [f64]; 4],
) {
    let mut c0 = [0.0_f64; 8];
    let mut c1 = [0.0_f64; 8];
    let mut c2 = [0.0_f64; 8];
    let mut c3 = [0.0_f64; 8];

    let n = wp_block.len().min(lp_block.len());
    let wp_s = &wp_block[..n];
    let lp_s = &lp_block[..n];
    for p in 0..n {
        let [w0, w1, w2, w3] = wp_s[p];
        let lp = &lp_s[p];
        axpy8(&mut c0, w0, lp);
        axpy8(&mut c1, w1, lp);
        axpy8(&mut c2, w2, lp);
        axpy8(&mut c3, w3, lp);
    }

    let [r0, r1, r2, r3] = rows;
    sub8(&mut r0[rj..rj + 8], &c0);
    sub8(&mut r1[rj..rj + 8], &c1);
    sub8(&mut r2[rj..rj + 8], &c2);
    sub8(&mut r3[rj..rj + 8], &c3);
}

#[inline]
fn sub8(dst: &mut [f64], src: &[f64; 8]) {
    for k in 0..8 {
        dst[k] -= src[k];
    }
}

fn update_1row(panel: &PanelView<'_>, ri: usize, jb: usize, c_end: usize, row: &mut [f64]) {
    let nb = panel.nb;
    let wp_base = (ri / 4) * nb;
    let w_lane = ri & 3;
    let wp_block = &panel.pw[wp_base..wp_base + nb];

    let mut rj = jb;
    while rj + 8 <= c_end {
        let lp_base = (rj / 8) * nb;
        let lp_block = &panel.pl[lp_base..lp_base + nb];
        let mut c0 = [0.0_f64; 8];
        let n = wp_block.len().min(lp_block.len());
        for p in 0..n {
            axpy8(&mut c0, wp_block[p][w_lane], &lp_block[p]);
        }
        let dst = &mut row[rj..rj + 8];
        for k in 0..8 {
            dst[k] -= c0[k];
        }
        rj += 8;
    }
    if rj < c_end {
        let lp_base = (rj / 8) * nb;
        let lp_block = &panel.pl[lp_base..lp_base + nb];
        let len = c_end - rj;
        let dst = &mut row[rj..c_end];
        let n = wp_block.len().min(lp_block.len());
        for p in 0..n {
            let w0 = wp_block[p][w_lane];
            let lp = &lp_block[p][..len];
            for k in 0..len {
                dst[k] = fmadd(-w0, lp[k], dst[k]);
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct WoodburyData {
    pub(crate) dense_cols: Vec<usize>,
    pub(crate) d_col_starts: Vec<usize>,
    pub(crate) d_col_rows: Vec<usize>,
    pub(crate) d_col_vals: Vec<f64>,
    pub(crate) u_scales: Vec<f64>,
    pub(crate) cap_l: Vec<f64>,
    pub(crate) cap_d: Vec<f64>,
    pub(crate) tmp_rhs: Vec<f64>,
    pub(crate) tmp_w: Vec<f64>,
    pub(crate) z_buf: Vec<f64>,
    pub(crate) valid: bool,
}

impl WoodburyData {
    pub(crate) fn new(
        m: usize,
        dense_cols: Vec<usize>,
        d_col_starts: Vec<usize>,
        d_col_rows: Vec<usize>,
        d_col_vals: Vec<f64>,
    ) -> Self {
        let k = dense_cols.len();
        let buf_m = if k > 0 { m } else { 0 };
        Self {
            dense_cols,
            d_col_starts,
            d_col_rows,
            d_col_vals,
            u_scales: vec![0.0; k],
            cap_l: vec![0.0; k * k],
            cap_d: vec![1.0; k],
            tmp_rhs: vec![0.0; buf_m],
            tmp_w: vec![0.0; buf_m],
            z_buf: vec![0.0; k],
            valid: false,
        }
    }

    pub(crate) fn scatter_u_col(&self, c: usize, dst: &mut [f64]) {
        let s = self.u_scales[c];
        if s == 0.0 {
            return;
        }
        for pos in self.d_col_starts[c]..self.d_col_starts[c + 1] {
            dst[self.d_col_rows[pos]] = s * self.d_col_vals[pos];
        }
    }

    pub(crate) fn clear_u_col(&self, c: usize, dst: &mut [f64]) {
        for pos in self.d_col_starts[c]..self.d_col_starts[c + 1] {
            dst[self.d_col_rows[pos]] = 0.0;
        }
    }

    pub(crate) fn dot_u_col(&self, c: usize, vec: &[f64]) -> f64 {
        let s = self.u_scales[c];
        if s == 0.0 {
            return 0.0;
        }
        let mut dot = 0.0_f64;
        for pos in self.d_col_starts[c]..self.d_col_starts[c + 1] {
            dot = fmadd(self.d_col_vals[pos], vec[self.d_col_rows[pos]], dot);
        }
        s * dot
    }

    pub(crate) fn record_cap_column(&mut self, j: usize, w_col: &[f64]) {
        let k = self.dense_cols.len();
        for i in j..k {
            let dot = self.dot_u_col(i, w_col);
            self.cap_l[i * k + j] = if i == j { 1.0 + dot } else { dot };
        }
    }

    pub(crate) fn factor_capacitance(&mut self) -> Result<(), CholeskyError> {
        let k = self.dense_cols.len();
        dense_ldl_factor(k, &mut self.cap_l, &mut self.cap_d)?;
        self.valid = true;
        Ok(())
    }

    pub(crate) fn compute_u_z(&mut self, x: &[f64], u_z: &mut [f64]) -> bool {
        if !self.valid || self.dense_cols.is_empty() {
            return false;
        }
        let k = self.dense_cols.len();
        for c in 0..k {
            self.z_buf[c] = self.dot_u_col(c, x);
        }
        dense_ldl_solve(k, &self.cap_l, &self.cap_d, &mut self.z_buf);
        u_z.fill(0.0);
        let mut any_nz = false;
        for c in 0..k {
            let sc = self.u_scales[c] * self.z_buf[c];
            if sc != 0.0 {
                any_nz = true;
                for pos in self.d_col_starts[c]..self.d_col_starts[c + 1] {
                    let r = self.d_col_rows[pos];
                    u_z[r] = fmadd(sc, self.d_col_vals[pos], u_z[r]);
                }
            }
        }
        any_nz
    }
}

fn dense_ldl_factor(k: usize, l: &mut [f64], d: &mut [f64]) -> Result<(), CholeskyError> {
    for j in 0..k {
        let mut dj = l[j * k + j];
        for p in 0..j {
            let ljp = l[j * k + p];
            dj -= ljp * ljp * d[p];
        }
        if !dj.is_finite() {
            return Err(CholeskyError::NumericalFailure);
        }
        d[j] = dj.max(MIN_DIAG_FLOOR);
        l[j * k + j] = 1.0;
        for i in (j + 1)..k {
            let mut sum = l[i * k + j];
            for p in 0..j {
                sum -= l[i * k + p] * l[j * k + p] * d[p];
            }
            l[i * k + j] = sum / d[j];
        }
    }
    Ok(())
}

fn dense_ldl_solve(k: usize, l: &[f64], d: &[f64], rhs: &mut [f64]) {
    for i in 0..k {
        let mut sum = rhs[i];
        for j in 0..i {
            sum -= l[i * k + j] * rhs[j];
        }
        rhs[i] = sum;
    }
    for i in 0..k {
        rhs[i] /= d[i];
    }
    for i in (0..k).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..k {
            sum -= l[j * k + i] * rhs[j];
        }
        rhs[i] = sum;
    }
}

#[inline]
pub(crate) fn dense_block_flops(d: usize) -> u64 {
    let d64 = d as u64;
    d64.saturating_mul(d64.saturating_sub(1))
        .saturating_mul(d64 + 1)
        / 6
}

#[inline]
pub(crate) fn axpy_l_col(
    l_rows: &[usize],
    l_vals: &[f64],
    p_start: usize,
    p_end: usize,
    contig_from: usize,
    scale: f64,
    y_work: &mut [f64],
) {
    if p_start >= p_end {
        return;
    }
    let total_len = p_end - p_start;
    let first_all = l_rows[p_start];
    if l_rows[p_end - 1] - first_all + 1 == total_len {
        axpy_slice(
            &mut y_work[first_all..first_all + total_len],
            &l_vals[p_start..p_end],
            scale,
        );
        return;
    }
    let split = contig_from.clamp(p_start, p_end);
    if p_start < split {
        let pre_len = split - p_start;
        if l_rows[split - 1] - first_all + 1 == pre_len {
            axpy_slice(
                &mut y_work[first_all..first_all + pre_len],
                &l_vals[p_start..split],
                scale,
            );
        } else {
            for p in p_start..split {
                y_work[l_rows[p]] = fmadd(-l_vals[p], scale, y_work[l_rows[p]]);
            }
        }
    }
    if split < p_end {
        let first_r = l_rows[split];
        let len = p_end - split;
        axpy_slice(
            &mut y_work[first_r..first_r + len],
            &l_vals[split..p_end],
            scale,
        );
    }
}

#[inline]
pub(crate) fn dot_l_col(
    l_rows: &[usize],
    l_vals: &[f64],
    p_start: usize,
    p_end: usize,
    contig_from: usize,
    x: &[f64],
) -> f64 {
    if p_start >= p_end {
        return 0.0;
    }
    let total_len = p_end - p_start;
    let first_all = l_rows[p_start];
    if l_rows[p_end - 1] - first_all + 1 == total_len {
        return dot_slice(
            &x[first_all..first_all + total_len],
            &l_vals[p_start..p_end],
        );
    }
    let mut sum = 0.0_f64;
    let split = contig_from.clamp(p_start, p_end);
    if p_start < split {
        let pre_len = split - p_start;
        if l_rows[split - 1] - first_all + 1 == pre_len {
            sum += dot_slice(&x[first_all..first_all + pre_len], &l_vals[p_start..split]);
        } else {
            for p in p_start..split {
                sum = fmadd(l_vals[p], x[l_rows[p]], sum);
            }
        }
    }
    if split < p_end {
        let first_r = l_rows[split];
        let len = p_end - split;
        sum += dot_slice(&x[first_r..first_r + len], &l_vals[split..p_end]);
    }
    sum
}

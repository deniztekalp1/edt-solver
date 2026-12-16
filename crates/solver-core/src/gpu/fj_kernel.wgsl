// Batched persistent-trajectory 4-role objective-guided Feasibility Jump compute shader (WGSL).
//
// Each GPU thread `tid < params.num_trajectories` owns one independent seeded
// trajectory sharing the single device-resident CSR/CSC sparse matrix uploaded
// once from `Arc<ScaledLpModel>`.
//
// Stratified 4-role portfolio (`role = tid & 3u`, `init_mode = (tid >> 2u) & 7u`):
// - Role 0: Pure Feasibility Jump (`obj_weight = 0.0`, fast weight escalation `2.0`).
// - Role 1: Objective-Guided FJ (`obj_weight = 0.08 -> 0.25` post-feasibility + escape kicks).
// - Role 2: Aggressive Escalation (`4.0`) + deterministic `xorshift32` noise perturbation.
// - Role 3: Variable-Flip + Periodic Basin Restart (`stagnant_steps >= 24`, diverse re-seeding).
//
// Memory layout (100% coalesced Structure-of-Arrays across Apple M2 32-wide SIMDgroups):
// - `u32_meta`, `f32_meta`: read-only packed CSR/CSC matrix, bounds, objective,
//   variable kinds, nonzero objective column list, and optional LP hint.
// - `traj_x`, `traj_best_x`: SoA `[col * num_trajectories + tid]`.
// - `traj_row_state`: SoA `vec2<f32>(activity, weight)` at `[row * num_trajectories + tid]`.
// - Lazy snapshot (`x_is_best`): avoids O(n) copies on consecutive improving polish steps and
//   avoids O(m) scans unless transitioning from infeasible to feasible.

struct Params {
    num_cols: u32,
    num_rows: u32,
    nnz: u32,
    num_trajectories: u32,
    num_steps: u32,
    seed_lo: u32,
    seed_hi: u32,
    has_lp_hint: u32,
    off_row_starts: u32,
    off_row_cols: u32,
    off_col_starts: u32,
    off_col_rows: u32,
    off_is_bin: u32,
    off_row_vals: u32,
    off_col_vals: u32,
    off_row_lhs: u32,
    off_row_rhs: u32,
    off_col_lb: u32,
    off_col_ub: u32,
    off_obj: u32,
    off_lp_hint: u32,
    inv_obj_scale_bits: u32,
    num_obj_cols: u32,
    off_obj_cols: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> u32_meta: array<u32>;
@group(0) @binding(2) var<storage, read> f32_meta: array<f32>;
@group(0) @binding(3) var<storage, read_write> traj_x: array<f32>;
@group(0) @binding(4) var<storage, read_write> traj_best_x: array<f32>;
@group(0) @binding(5) var<storage, read_write> traj_row_state: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> traj_out: array<u32>;

const NO_COL: u32 = 0xffffffffu;
const MAX_CANDS: u32 = 32u;
const FEAS_TOL: f32 = 1.0e-5;
const NO_BOUND_LO_CHECK: f32 = -1.0e29;
const NO_BOUND_HI_CHECK: f32 = 1.0e29;
const RESTART_STAGNANT_STEPS: u32 = 32u;
const POLISH_KICK_MISSES: u32 = 4u;
const KICK_VARS: u32 = 12u;

fn rng_next(state: ptr<function, u32>) -> u32 {
    let s = *state + 0x9e3779b9u;
    *state = s;
    var z = s;
    z = (z ^ (z >> 16u)) * 0x85ebca6bu;
    z = (z ^ (z >> 13u)) * 0xc2b2ae35u;
    return z ^ (z >> 16u);
}

fn rng_f32(state: ptr<function, u32>) -> f32 {
    return f32(rng_next(state) >> 8u) * (1.0 / 16777216.0);
}

fn xorshift32(s_in: u32) -> u32 {
    var x = s_in;
    if (x == 0u) {
        x = 0x9e3779b9u;
    }
    x = x ^ (x << 13u);
    x = x ^ (x >> 17u);
    x = x ^ (x << 5u);
    return x;
}

fn xorshift_jitter(state: ptr<function, u32>) -> f32 {
    let next = xorshift32(*state);
    *state = next;
    return f32(next >> 8u) * (1.0 / 16777216.0) - 0.5;
}

fn row_viol(act: f32, lhs: f32, rhs: f32) -> f32 {
    var v: f32 = 0.0;
    if (lhs > NO_BOUND_LO_CHECK && act < lhs) {
        let d = lhs - act;
        if (d > v) {
            v = d;
        }
    }
    if (rhs < NO_BOUND_HI_CHECK && act > rhs) {
        let d = act - rhs;
        if (d > v) {
            v = d;
        }
    }
    if (v <= FEAS_TOL) {
        return 0.0;
    }
    return v;
}

fn clamp_to_col_bounds(val: f32, lb: f32, ub: f32) -> f32 {
    var v = val;
    if (lb > NO_BOUND_LO_CHECK && v < lb) {
        v = lb;
    }
    if (ub < NO_BOUND_HI_CHECK && v > ub) {
        v = ub;
    }
    return v;
}

fn init_var_val(
    kind: u32,
    lb: f32,
    ub: f32,
    obj_j: f32,
    hint: f32,
    mode: u32,
    rng: ptr<function, u32>,
) -> f32 {
    if (kind == 0u) {
        return clamp_to_col_bounds(lb, lb, ub);
    }
    if (kind == 1u) {
        let u = rng_f32(rng);
        if (mode == 0u) {
            return 0.0;
        } else if (mode == 1u) {
            if (obj_j < 0.0) {
                return 1.0;
            }
            return 0.0;
        } else if (mode == 2u) {
            if (params.has_lp_hint != 0u) {
                if (hint >= 0.5) {
                    return 1.0;
                }
                return 0.0;
            }
            if (u < 0.02) {
                return 1.0;
            }
            return 0.0;
        } else if (mode == 3u) {
            if (params.has_lp_hint != 0u) {
                let p = clamp(hint, 0.02, 0.98);
                if (u < p) {
                    return 1.0;
                }
                return 0.0;
            }
            if (u < 0.05) {
                return 1.0;
            }
            return 0.0;
        } else if (mode == 4u) {
            if (u < 0.10) {
                return 1.0;
            }
            return 0.0;
        } else if (mode == 5u) {
            if (u < 0.25) {
                return 1.0;
            }
            return 0.0;
        } else if (mode == 6u) {
            if (u < 0.50) {
                return 1.0;
            }
            return 0.0;
        } else {
            if (u < 0.85) {
                return 1.0;
            }
            return 0.0;
        }
    }

    var lo = lb;
    var hi = ub;
    if (lo <= NO_BOUND_LO_CHECK) {
        lo = -100.0;
    }
    if (hi >= NO_BOUND_HI_CHECK) {
        hi = 100.0;
    }
    if (hi < lo) {
        hi = lo;
    }
    let mid = 0.5 * (lo + hi);

    var v: f32 = 0.0;
    if (mode == 0u) {
        v = clamp_to_col_bounds(0.0, lb, ub);
    } else if (mode == 1u) {
        if (obj_j < 0.0) {
            v = hi;
        } else {
            v = lo;
        }
    } else if (mode == 2u) {
        if (params.has_lp_hint != 0u) {
            v = clamp_to_col_bounds(hint, lb, ub);
        } else {
            v = clamp_to_col_bounds(0.0, lb, ub);
        }
    } else if (mode == 3u) {
        if (params.has_lp_hint != 0u) {
            v = clamp_to_col_bounds(hint, lb, ub);
        } else {
            v = lo;
        }
    } else if (mode == 4u) {
        if (kind == 2u) {
            v = lo + rng_f32(rng) * min(hi - lo, 4.0);
        } else {
            v = clamp_to_col_bounds(0.0, lb, ub);
        }
    } else if (mode == 5u) {
        v = lo + rng_f32(rng) * min(hi - lo, 10.0);
    } else if (mode == 6u) {
        v = mid;
    } else {
        v = lo + rng_f32(rng) * min(hi - lo, 25.0);
    }

    if (kind == 2u) {
        v = floor(v + 0.5);
        v = clamp_to_col_bounds(v, lb, ub);
    }
    return v;
}

fn snapshot_best_soa(tid: u32) {
    let n = params.num_cols;
    let t_stride = params.num_trajectories;
    for (var j: u32 = 0u; j < n; j = j + 1u) {
        let idx = j * t_stride + tid;
        traj_best_x[idx] = traj_x[idx];
    }
}

fn role_obj_weight(role: u32, found_feas: bool) -> f32 {
    if (role == 0u) {
        return 1.0e-4;
    } else if (role == 1u) {
        if (found_feas) {
            return 0.25;
        }
        return 0.06;
    } else if (role == 2u) {
        if (found_feas) {
            return 0.10;
        }
        return 0.02;
    } else {
        if (found_feas) {
            return 0.15;
        }
        return 0.04;
    }
}

fn role_weight_step(role: u32) -> f32 {
    if (role == 0u) {
        return 2.0;
    } else if (role == 1u) {
        return 1.0;
    } else if (role == 2u) {
        return 4.0;
    }
    return 1.5;
}

fn role_noise_amp(role: u32) -> f32 {
    if (role == 2u) {
        return 0.06;
    } else if (role == 3u) {
        return 0.02;
    }
    return 0.0;
}

@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= params.num_trajectories) {
        return;
    }

    let n = params.num_cols;
    let m = params.num_rows;
    let t_stride = params.num_trajectories;
    let inv_obj_scale = bitcast<f32>(params.inv_obj_scale_bits);
    let n_obj = params.num_obj_cols;

    var rng: u32 = params.seed_lo ^ (params.seed_hi * 0x9e3779b9u) ^ ((tid + 1u) * 0x85ebca6bu);
    let _w0 = rng_next(&rng);
    let _w1 = rng_next(&rng);

    var tabu_ring = array<u32, 8>(
        NO_COL, NO_COL, NO_COL, NO_COL, NO_COL, NO_COL, NO_COL, NO_COL
    );
    var tabu_head: u32 = 0u;
    var viol_cache = array<u32, 16>(
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u
    );
    var viol_cache_len: u32 = 0u;
    var viol_cache_cur: u32 = 0u;

    let role = ((tid * 4u) / max(t_stride, 1u)) & 3u;
    let role_start = (role * max(t_stride, 1u)) / 4u;
    let role_end = ((role + 1u) * max(t_stride, 1u)) / 4u;
    var init_mode: u32 = tid & 7u;
    if (role_end > role_start) {
        init_mode = (((tid - role_start) * 8u) / (role_end - role_start)) & 7u;
    }
    var restart_epoch: u32 = 0u;
    var stagnant_steps: u32 = 0u;
    var polish_misses: u32 = 0u;

    var cur_obj: f32 = 0.0;
    for (var j: u32 = 0u; j < n; j = j + 1u) {
        let kind = u32_meta[params.off_is_bin + j];
        let lb = f32_meta[params.off_col_lb + j];
        let ub = f32_meta[params.off_col_ub + j];
        let obj_j = f32_meta[params.off_obj + j];
        let hint = f32_meta[params.off_lp_hint + j];
        let xj = init_var_val(kind, lb, ub, obj_j, hint, init_mode, &rng);
        traj_x[j * t_stride + tid] = xj;
        cur_obj = cur_obj + obj_j * xj;
    }

    var row_cursor: u32 = 0u;
    var col_cursor: u32 = 0u;
    if (m > 0u) {
        row_cursor = rng_next(&rng) % m;
    }
    if (n_obj > 0u) {
        col_cursor = rng_next(&rng) % n_obj;
    }

    var viol_count: u32 = 0u;
    var viol_sum: f32 = 0.0;
    for (var r: u32 = 0u; r < m; r = r + 1u) {
        let r_start = u32_meta[params.off_row_starts + r];
        let r_end = u32_meta[params.off_row_starts + r + 1u];
        var act: f32 = 0.0;
        for (var p: u32 = r_start; p < r_end; p = p + 1u) {
            let c = u32_meta[params.off_row_cols + p];
            let a = f32_meta[params.off_row_vals + p];
            act = act + a * traj_x[c * t_stride + tid];
        }
        traj_row_state[r * t_stride + tid] = vec2<f32>(act, 1.0);
        let v = row_viol(
            act,
            f32_meta[params.off_row_lhs + r],
            f32_meta[params.off_row_rhs + r],
        );
        if (v > 0.0) {
            viol_count = viol_count + 1u;
            viol_sum = viol_sum + v;
            if (viol_cache_len < 16u && r >= row_cursor) {
                viol_cache[viol_cache_len] = r;
                viol_cache_len = viol_cache_len + 1u;
            }
        }
    }

    var best_viol_count: u32 = viol_count;
    var best_viol_sum: f32 = viol_sum;
    var best_obj: f32 = cur_obj;
    var has_snapshot: u32 = 0u;
    var x_is_best: u32 = 0u;
    if (viol_count == 0u) {
        x_is_best = 1u;
    }

    let w_step = role_weight_step(role);
    let noise_amp = role_noise_amp(role);

    for (var step: u32 = 0u; step < params.num_steps; step = step + 1u) {
        var step_rng: u32 = xorshift32(
            params.seed_lo
                ^ (params.seed_hi * 0x9e3779b9u)
                ^ ((tid + 1u) * 0x85ebca6bu)
                ^ ((step + 1u) * 0xc2b2ae35u),
        );

        // Role 3: periodic deterministic basin restart when stagnant.
        if (role == 3u && stagnant_steps >= RESTART_STAGNANT_STEPS && n > 0u && step + 6u < params.num_steps) {
            if (x_is_best != 0u) {
                snapshot_best_soa(tid);
                has_snapshot = 1u;
                x_is_best = 0u;
            }
            restart_epoch = restart_epoch + 1u;
            stagnant_steps = 0u;
            polish_misses = 0u;
            for (var ti: u32 = 0u; ti < 8u; ti = ti + 1u) {
                tabu_ring[ti] = NO_COL;
            }
            tabu_head = 0u;

            let restart_mode = (init_mode + restart_epoch) & 7u;
            let kick_n = min(n, KICK_VARS);
            let kick_stride = max(1u, n / kick_n);
            step_rng = xorshift32(step_rng);
            let kick_off = step_rng % n;

            for (var k: u32 = 0u; k < kick_n; k = k + 1u) {
                let j = (kick_off + k * kick_stride) % n;
                let kind = u32_meta[params.off_is_bin + j];
                let lb = f32_meta[params.off_col_lb + j];
                let ub = f32_meta[params.off_col_ub + j];
                let obj_j = f32_meta[params.off_obj + j];
                let hint = f32_meta[params.off_lp_hint + j];
                let new_val = init_var_val(kind, lb, ub, obj_j, hint, restart_mode, &rng);
                let old_x = traj_x[j * t_stride + tid];
                let dx = new_val - old_x;
                if (abs(dx) <= 1.0e-6) {
                    continue;
                }
                traj_x[j * t_stride + tid] = new_val;
                cur_obj = cur_obj + obj_j * dx;
                let c_start = u32_meta[params.off_col_starts + j];
                let c_end = u32_meta[params.off_col_starts + j + 1u];
                for (var cp: u32 = c_start; cp < c_end; cp = cp + 1u) {
                    let r2 = u32_meta[params.off_col_rows + cp];
                    let a2 = f32_meta[params.off_col_vals + cp];
                    let rs_idx = r2 * t_stride + tid;
                    let rs_old = traj_row_state[rs_idx];
                    let old_a = rs_old.x;
                    let new_a = old_a + a2 * dx;
                    let new_w = max(1.0, rs_old.y * 0.5);
                    traj_row_state[rs_idx] = vec2<f32>(new_a, new_w);
                    let lhs2 = f32_meta[params.off_row_lhs + r2];
                    let rhs2 = f32_meta[params.off_row_rhs + r2];
                    let ov = row_viol(old_a, lhs2, rhs2);
                    let nv = row_viol(new_a, lhs2, rhs2);
                    if (ov > 0.0 && nv == 0.0 && viol_count > 0u) {
                        viol_count = viol_count - 1u;
                    } else if (ov == 0.0 && nv > 0.0) {
                        viol_count = viol_count + 1u;
                        if (viol_cache_len < 16u) {
                            viol_cache[viol_cache_len] = r2;
                            viol_cache_len = viol_cache_len + 1u;
                        }
                    }
                    viol_sum = max(0.0, viol_sum + (nv - ov));
                }
            }

            var r_imp: bool = false;
            if (viol_count == 0u) {
                if (best_viol_count > 0u || cur_obj < best_obj - 1.0e-7) {
                    best_viol_count = 0u;
                    best_viol_sum = 0.0;
                    best_obj = cur_obj;
                    x_is_best = 1u;
                    r_imp = true;
                }
            } else if (viol_count < best_viol_count
                || (viol_count == best_viol_count && viol_sum < best_viol_sum - 1.0e-5))
            {
                best_viol_count = viol_count;
                best_viol_sum = viol_sum;
                best_obj = cur_obj;
                r_imp = true;
            }
            if (r_imp) {
                stagnant_steps = 0u;
            } else {
                stagnant_steps = stagnant_steps + 1u;
            }
            continue;
        }

        let obj_w = role_obj_weight(role, best_viol_count == 0u);
        var chosen_j: u32 = NO_COL;
        var chosen_val: f32 = 0.0;
        var is_polish_move: bool = false;

        if (viol_count > 0u && m > 0u) {
            var r_target: u32 = NO_COL;
            var act_target: f32 = 0.0;
            var lhs_target: f32 = 0.0;
            var rhs_target: f32 = 0.0;

            while (viol_cache_len > 0u) {
                let idx = viol_cache_cur % viol_cache_len;
                let r = viol_cache[idx];
                let a_r = traj_row_state[r * t_stride + tid].x;
                let l_r = f32_meta[params.off_row_lhs + r];
                let u_r = f32_meta[params.off_row_rhs + r];
                if (row_viol(a_r, l_r, u_r) > 0.0) {
                    r_target = r;
                    act_target = a_r;
                    lhs_target = l_r;
                    rhs_target = u_r;
                    viol_cache_cur = (idx + 1u) % viol_cache_len;
                    break;
                }
                viol_cache_len = viol_cache_len - 1u;
                viol_cache[idx] = viol_cache[viol_cache_len];
            }

            if (r_target == NO_COL) {
                let scan_limit = min(m, 2048u);
                for (var scan: u32 = 0u; scan < scan_limit; scan = scan + 1u) {
                    let r = (row_cursor + scan) % m;
                    let a_r = traj_row_state[r * t_stride + tid].x;
                    let l_r = f32_meta[params.off_row_lhs + r];
                    let u_r = f32_meta[params.off_row_rhs + r];
                    if (row_viol(a_r, l_r, u_r) > 0.0) {
                        viol_cache[viol_cache_len] = r;
                        viol_cache_len = viol_cache_len + 1u;
                        if (viol_cache_len >= 16u) {
                            row_cursor = (r + 1u) % m;
                            break;
                        }
                    }
                }
                if (viol_cache_len == 0u) {
                    if (scan_limit < m) {
                        row_cursor = (row_cursor + scan_limit) % m;
                    } else {
                        viol_count = 0u;
                        viol_sum = 0.0;
                    }
                } else {
                    let r = viol_cache[0];
                    r_target = r;
                    act_target = traj_row_state[r * t_stride + tid].x;
                    lhs_target = f32_meta[params.off_row_lhs + r];
                    rhs_target = f32_meta[params.off_row_rhs + r];
                    viol_cache_cur = 1u % viol_cache_len;
                }
            }

            if (r_target != NO_COL) {
                let is_low = (lhs_target > NO_BOUND_LO_CHECK && act_target < lhs_target);
                var need: f32 = 0.0;
                if (is_low) {
                    need = lhs_target - act_target;
                } else {
                    need = rhs_target - act_target;
                }

                let r_start = u32_meta[params.off_row_starts + r_target];
                let r_end = u32_meta[params.off_row_starts + r_target + 1u];
                let r_len = r_end - r_start;
                let sample_n = min(r_len, MAX_CANDS);
                var offset: u32 = 0u;
                var stride: u32 = 1u;
                if (r_len > MAX_CANDS) {
                    offset = rng_next(&rng) % r_len;
                    stride = max(1u, r_len / MAX_CANDS);
                }

                var best_j: u32 = NO_COL;
                var best_new_val: f32 = 0.0;
                var best_score: f32 = 1.0e30;

                var fb_j: u32 = NO_COL;
                var fb_new_val: f32 = 0.0;
                var fb_score: f32 = 1.0e30;

                for (var k: u32 = 0u; k < sample_n; k = k + 1u) {
                    let pos = r_start + ((offset + k * stride) % r_len);
                    let j = u32_meta[params.off_row_cols + pos];
                    let kind = u32_meta[params.off_is_bin + j];
                    if (kind == 0u) {
                        continue;
                    }
                    let a_t = f32_meta[params.off_row_vals + pos];
                    if (abs(a_t) <= 1.0e-9) {
                        continue;
                    }
                    let old_x = traj_x[j * t_stride + tid];
                    let lb = f32_meta[params.off_col_lb + j];
                    let ub = f32_meta[params.off_col_ub + j];
                    var cand_x: f32 = old_x;

                    if (kind == 1u) {
                        if (old_x > 0.5) {
                            cand_x = 0.0;
                        } else {
                            cand_x = 1.0;
                        }
                        let dx_check = cand_x - old_x;
                        if (is_low && a_t * dx_check <= 0.0) {
                            continue;
                        }
                        if (!is_low && a_t * dx_check >= 0.0) {
                            continue;
                        }
                    } else {
                        let step_raw = need / a_t;
                        var raw = old_x + step_raw;
                        if (kind == 2u) {
                            if (step_raw > 0.0) {
                                raw = ceil(raw - 1.0e-6);
                            } else {
                                raw = floor(raw + 1.0e-6);
                            }
                        }
                        cand_x = clamp_to_col_bounds(raw, lb, ub);
                        if (abs(cand_x - old_x) <= 1.0e-6) {
                            continue;
                        }
                    }

                    let dx = cand_x - old_x;
                    let c_start = u32_meta[params.off_col_starts + j];
                    let c_end = u32_meta[params.off_col_starts + j + 1u];
                    var delta_score: f32 = 0.0;
                    var delta_vcount: i32 = 0i;
                    for (var cp: u32 = c_start; cp < c_end; cp = cp + 1u) {
                        let r2 = u32_meta[params.off_col_rows + cp];
                        let a2 = f32_meta[params.off_col_vals + cp];
                        let rs = traj_row_state[r2 * t_stride + tid];
                        let old_a = rs.x;
                        let new_a = old_a + a2 * dx;
                        let lhs2 = f32_meta[params.off_row_lhs + r2];
                        let rhs2 = f32_meta[params.off_row_rhs + r2];
                        let ov = row_viol(old_a, lhs2, rhs2);
                        let nv = row_viol(new_a, lhs2, rhs2);
                        delta_score = delta_score + rs.y * (nv - ov);
                        if (ov > 0.0 && nv == 0.0) {
                            delta_vcount = delta_vcount - 1i;
                        } else if (ov == 0.0 && nv > 0.0) {
                            delta_vcount = delta_vcount + 1i;
                        }
                    }

                    let norm_dobj = clamp((f32_meta[params.off_obj + j] * dx) * inv_obj_scale, -20.0, 20.0);
                    var jitter: f32 = 0.0;
                    if (noise_amp > 0.0) {
                        jitter = xorshift_jitter(&step_rng) * noise_amp;
                    }
                    let score = delta_score + obj_w * norm_dobj + jitter;

                    let next_vcount_i = i32(viol_count) + delta_vcount;
                    let aspires = (next_vcount_i <= 0i)
                        || (next_vcount_i < i32(best_viol_count));
                    let in_ring = (j == tabu_ring[0]) || (j == tabu_ring[1])
                        || (j == tabu_ring[2]) || (j == tabu_ring[3])
                        || (j == tabu_ring[4]) || (j == tabu_ring[5])
                        || (j == tabu_ring[6]) || (j == tabu_ring[7]);
                    let is_tabu = in_ring && !aspires;

                    if (!is_tabu && score < best_score) {
                        best_score = score;
                        best_j = j;
                        best_new_val = cand_x;
                    }
                    if (score < fb_score) {
                        fb_score = score;
                        fb_j = j;
                        fb_new_val = cand_x;
                    }
                }

                if (best_j != NO_COL && best_score < -1.0e-7) {
                    chosen_j = best_j;
                    chosen_val = best_new_val;
                } else {
                    let rs_idx = r_target * t_stride + tid;
                    let rs_old = traj_row_state[rs_idx];
                    traj_row_state[rs_idx] = vec2<f32>(rs_old.x, min(rs_old.y + w_step, 1000.0));
                    if (best_j != NO_COL) {
                        chosen_j = best_j;
                        chosen_val = best_new_val;
                    } else if (fb_j != NO_COL) {
                        chosen_j = fb_j;
                        chosen_val = fb_new_val;
                    }
                }
            }
        } else if (n_obj > 0u) {
            // Post-feasibility slack-aware objective descent + feasible-region escape kicks.
            let sample_n = min(n_obj, MAX_CANDS);
            var best_delta_obj: f32 = -1.0e-7;
            var kick_j: u32 = NO_COL;
            var kick_val: f32 = 0.0;
            var best_kick_score: f32 = 1.0e30;

            for (var k: u32 = 0u; k < sample_n; k = k + 1u) {
                let obj_idx = (col_cursor + k) % n_obj;
                let j = u32_meta[params.off_obj_cols + obj_idx];
                let kind = u32_meta[params.off_is_bin + j];
                let obj_j = f32_meta[params.off_obj + j];
                if (kind == 0u || abs(obj_j) <= 1.0e-9) {
                    continue;
                }
                let old_x = traj_x[j * t_stride + tid];
                let lb = f32_meta[params.off_col_lb + j];
                let ub = f32_meta[params.off_col_ub + j];
                var dir: f32 = 1.0;
                if (obj_j > 0.0) {
                    dir = -1.0;
                }

                var bound_step: f32 = 0.0;
                if (kind == 1u) {
                    if ((dir < 0.0 && old_x > 0.5) || (dir > 0.0 && old_x < 0.5)) {
                        bound_step = 1.0;
                    } else {
                        continue;
                    }
                } else {
                    if (dir < 0.0) {
                        if (lb > NO_BOUND_LO_CHECK) {
                            bound_step = old_x - lb;
                        } else {
                            bound_step = 1.0e6;
                        }
                    } else {
                        if (ub < NO_BOUND_HI_CHECK) {
                            bound_step = ub - old_x;
                        } else {
                            bound_step = 1.0e6;
                        }
                    }
                    var min_req: f32 = 1.0e-6;
                    if (kind == 2u) {
                        min_req = 1.0 - 1.0e-5;
                    }
                    if (bound_step < min_req) {
                        continue;
                    }
                }

                let c_start = u32_meta[params.off_col_starts + j];
                let c_end = u32_meta[params.off_col_starts + j + 1u];
                var max_step: f32 = bound_step;
                for (var cp: u32 = c_start; cp < c_end; cp = cp + 1u) {
                    let r2 = u32_meta[params.off_col_rows + cp];
                    let slope = f32_meta[params.off_col_vals + cp] * dir;
                    let old_a = traj_row_state[r2 * t_stride + tid].x;
                    if (slope > 1.0e-9) {
                        let rhs2 = f32_meta[params.off_row_rhs + r2];
                        if (rhs2 < NO_BOUND_HI_CHECK) {
                            let slack = max(0.0, rhs2 - old_a);
                            max_step = min(max_step, slack / slope);
                        }
                    } else if (slope < -1.0e-9) {
                        let lhs2 = f32_meta[params.off_row_lhs + r2];
                        if (lhs2 > NO_BOUND_LO_CHECK) {
                            let slack = max(0.0, old_a - lhs2);
                            max_step = min(max_step, slack / (-slope));
                        }
                    }
                    if (max_step <= 1.0e-6) {
                        break;
                    }
                }

                var found_polish: bool = false;
                var cand_x: f32 = old_x;
                if (max_step > 1.0e-6) {
                    if (kind == 1u) {
                        if (max_step >= 1.0 - 1.0e-5) {
                            if (dir < 0.0) {
                                cand_x = 0.0;
                            } else {
                                cand_x = 1.0;
                            }
                            found_polish = true;
                        }
                    } else if (kind == 2u) {
                        let step_i = floor(max_step + 1.0e-5);
                        if (step_i >= 1.0) {
                            cand_x = clamp_to_col_bounds(old_x + dir * step_i, lb, ub);
                            found_polish = true;
                        }
                    } else {
                        cand_x = clamp_to_col_bounds(old_x + dir * (max_step * 0.99999), lb, ub);
                        found_polish = true;
                    }
                }

                if (found_polish) {
                    let dx = cand_x - old_x;
                    if (abs(dx) <= 1.0e-6) {
                        found_polish = false;
                    } else {
                        var ok: bool = true;
                        for (var cp: u32 = c_start; cp < c_end; cp = cp + 1u) {
                            let r2 = u32_meta[params.off_col_rows + cp];
                            let a2 = f32_meta[params.off_col_vals + cp];
                            let new_a = traj_row_state[r2 * t_stride + tid].x + a2 * dx;
                            if (row_viol(
                                new_a,
                                f32_meta[params.off_row_lhs + r2],
                                f32_meta[params.off_row_rhs + r2],
                            ) > 0.0) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) {
                            let delta_obj = obj_j * dx;
                            if (delta_obj < best_delta_obj) {
                                best_delta_obj = delta_obj;
                                chosen_j = j;
                                chosen_val = cand_x;
                            }
                        } else {
                            found_polish = false;
                        }
                    }
                }

                if (!found_polish && role != 0u) {
                    let in_ring = (j == tabu_ring[0]) || (j == tabu_ring[1])
                        || (j == tabu_ring[2]) || (j == tabu_ring[3])
                        || (j == tabu_ring[4]) || (j == tabu_ring[5])
                        || (j == tabu_ring[6]) || (j == tabu_ring[7]);
                    if (!in_ring) {
                        var kv: f32 = old_x;
                        if (kind == 1u) {
                            if (dir < 0.0) {
                                kv = 0.0;
                            } else {
                                kv = 1.0;
                            }
                        } else if (kind == 2u) {
                            kv = clamp_to_col_bounds(old_x + dir, lb, ub);
                        } else {
                            kv = clamp_to_col_bounds(old_x + dir * min(bound_step, 1.0), lb, ub);
                        }
                        let kdx = kv - old_x;
                        if (abs(kdx) > 1.0e-6) {
                            let deg = f32(c_end - c_start);
                            let imp = min(abs(obj_j * kdx) * inv_obj_scale, 20.0);
                            var k_noise: f32 = 0.0;
                            if (noise_amp > 0.0) {
                                k_noise = xorshift_jitter(&step_rng) * 0.5;
                            }
                            let k_score = deg - 2.0 * imp + k_noise;
                            if (k_score < best_kick_score) {
                                best_kick_score = k_score;
                                kick_j = j;
                                kick_val = kv;
                            }
                        }
                    }
                }
            }
            col_cursor = (col_cursor + sample_n) % n_obj;

            if (chosen_j != NO_COL) {
                polish_misses = 0u;
                is_polish_move = true;
            } else {
                polish_misses = polish_misses + 1u;
                if (role != 0u
                    && polish_misses >= POLISH_KICK_MISSES
                    && kick_j != NO_COL
                    && step + 4u < params.num_steps)
                {
                    polish_misses = 0u;
                    chosen_j = kick_j;
                    chosen_val = kick_val;
                    is_polish_move = false;
                }
            }
        }

        if (chosen_j != NO_COL) {
            if (!is_polish_move && x_is_best != 0u) {
                snapshot_best_soa(tid);
                has_snapshot = 1u;
                x_is_best = 0u;
            }

            let old_x = traj_x[chosen_j * t_stride + tid];
            let dx = chosen_val - old_x;
            traj_x[chosen_j * t_stride + tid] = chosen_val;
            tabu_ring[tabu_head] = chosen_j;
            tabu_head = (tabu_head + 1u) & 7u;
            cur_obj = cur_obj + f32_meta[params.off_obj + chosen_j] * dx;

            let c_start = u32_meta[params.off_col_starts + chosen_j];
            let c_end = u32_meta[params.off_col_starts + chosen_j + 1u];
            for (var cp: u32 = c_start; cp < c_end; cp = cp + 1u) {
                let r2 = u32_meta[params.off_col_rows + cp];
                let a2 = f32_meta[params.off_col_vals + cp];
                let rs_idx = r2 * t_stride + tid;
                let rs_old = traj_row_state[rs_idx];
                let old_a = rs_old.x;
                let new_a = old_a + a2 * dx;
                traj_row_state[rs_idx] = vec2<f32>(new_a, rs_old.y);
                let lhs2 = f32_meta[params.off_row_lhs + r2];
                let rhs2 = f32_meta[params.off_row_rhs + r2];
                let ov = row_viol(old_a, lhs2, rhs2);
                let nv = row_viol(new_a, lhs2, rhs2);
                if (ov > 0.0 && nv == 0.0 && viol_count > 0u) {
                    viol_count = viol_count - 1u;
                } else if (ov == 0.0 && nv > 0.0) {
                    viol_count = viol_count + 1u;
                    if (viol_cache_len < 16u) {
                        viol_cache[viol_cache_len] = r2;
                        viol_cache_len = viol_cache_len + 1u;
                    }
                }
                viol_sum = max(0.0, viol_sum + (nv - ov));
            }

            var improved: bool = false;
            if (viol_count == 0u) {
                if (best_viol_count > 0u || cur_obj < best_obj - 1.0e-7) {
                    best_viol_count = 0u;
                    best_viol_sum = 0.0;
                    best_obj = cur_obj;
                    x_is_best = 1u;
                    improved = true;
                }
            } else if (viol_count < best_viol_count
                || (viol_count == best_viol_count && viol_sum < best_viol_sum - 1.0e-5))
            {
                best_viol_count = viol_count;
                best_viol_sum = viol_sum;
                best_obj = cur_obj;
                improved = true;
            }
            if (improved) {
                stagnant_steps = 0u;
            } else {
                stagnant_steps = stagnant_steps + 1u;
            }
        } else {
            stagnant_steps = stagnant_steps + 1u;
        }
    }

    var use_best_buf: u32 = 0u;
    if (x_is_best == 0u && has_snapshot != 0u) {
        use_best_buf = 1u;
    }
    let out_base = tid * 4u;
    traj_out[out_base + 0u] = best_viol_count;
    traj_out[out_base + 1u] = bitcast<u32>(best_viol_sum);
    traj_out[out_base + 2u] = bitcast<u32>(best_obj);
    traj_out[out_base + 3u] = (use_best_buf << 31u) | (viol_count & 0x7fffffffu);
}

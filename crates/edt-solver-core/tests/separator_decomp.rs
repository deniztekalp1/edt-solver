use edt_solver_core::budget::Budget;
use edt_solver_core::index::ColIdx;
use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::reformulate::rational::Rat128;
use edt_solver_core::search::heuristics::verify_original_solution;
use edt_solver_core::search::separator_blocks::{biconnected_components, glue_block_colorings};
use edt_solver_core::search::separator_cert::{
    VerifiedColorBound, verify_non_k_colorable_certificate,
};
use edt_solver_core::search::separator_color::{
    KColorResult, check_k_colorable, shrink_obstruction,
};
use edt_solver_core::search::separator_decomp::build_certificate;
use edt_solver_core::search::separator_detect::{extract_coloring_model, passes_cheap_screen};
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::SolveStatus;
use edt_solver_core::toggles::{Component, SolverToggles};

fn grotzsch_edges() -> Vec<(usize, usize)> {
    let mut edges = Vec::new();
    for i in 0..5 {
        edges.push((i, (i + 1) % 5));
        edges.push((i, 5 + (i + 1) % 5));
        edges.push((i, 5 + (i + 4) % 5));
        edges.push((5 + i, 10));
    }
    edges
}

struct ColorMipSpec<'a> {
    name: &'a str,
    num_verts: usize,
    edges: &'a [(usize, usize)],
    k_colors: usize,
    sense: ObjSense,
    color_obj: f64,
    obj_offset: f64,
    split_le1_form: bool,
}

fn build_coloring_mip(spec: &ColorMipSpec<'_>) -> MipProblem {
    let ColorMipSpec {
        name,
        num_verts,
        edges,
        k_colors,
        sense,
        color_obj,
        obj_offset,
        split_le1_form,
    } = *spec;
    let mut vars = Vec::with_capacity(k_colors + num_verts * k_colors);
    for c in 0..k_colors {
        vars.push(Variable {
            name: format!("c{c}"),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj: color_obj,
        });
    }
    for v in 0..num_verts {
        for c in 0..k_colors {
            vars.push(Variable {
                name: format!("x_{v}_{c}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            });
        }
    }
    let x_idx = |v: usize, c: usize| ColIdx((k_colors + v * k_colors + c) as u32);
    let mut rows = Vec::new();
    for v in 0..num_verts {
        rows.push(ConstraintRow {
            name: format!("assign_{v}"),
            sense: RowSense::Eq,
            lhs: 1.0,
            rhs: 1.0,
            cols: (0..k_colors).map(|c| x_idx(v, c)).collect(),
            vals: vec![1.0; k_colors],
        });
    }
    if split_le1_form {
        for v in 0..num_verts {
            for c in 0..k_colors {
                rows.push(ConstraintRow {
                    name: format!("act_{v}_{c}"),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(c as u32), x_idx(v, c)],
                    vals: vec![-1.0, 1.0],
                });
            }
        }
        for (ei, &(u, v)) in edges.iter().enumerate() {
            for c in 0..k_colors {
                rows.push(ConstraintRow {
                    name: format!("edge_{ei}_{c}"),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![x_idx(u, c), x_idx(v, c)],
                    vals: vec![1.0, 1.0],
                });
            }
        }
    } else {
        for (ei, &(u, v)) in edges.iter().enumerate() {
            for c in 0..k_colors {
                rows.push(ConstraintRow {
                    name: format!("edge_{ei}_{c}"),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(c as u32), x_idx(u, c), x_idx(v, c)],
                    vals: vec![-1.0, 1.0, 1.0],
                });
            }
        }
    }
    MipProblem::new(
        name.to_string(),
        "obj".to_string(),
        sense,
        obj_offset,
        vars,
        rows,
    )
}

fn build_articulated_grotzsch_graph(wing_tris: usize) -> (usize, Vec<(usize, usize)>) {
    let mut edges = grotzsch_edges();
    let mut next_v = 11usize;
    let mut attach_left = 0usize;
    for _ in 0..wing_tris {
        let a = next_v;
        let b = next_v + 1;
        next_v += 2;
        edges.push((attach_left, a));
        edges.push((attach_left, b));
        edges.push((a, b));
        attach_left = b;
    }
    let mut attach_right = 10usize;
    for _ in 0..wing_tris {
        let a = next_v;
        let b = next_v + 1;
        next_v += 2;
        edges.push((attach_right, a));
        edges.push((attach_right, b));
        edges.push((a, b));
        attach_right = b;
    }
    (next_v, edges)
}

fn lcg_shuffle<T>(slice: &mut [T], seed: &mut u64) {
    let n = slice.len();
    for i in (1..n).rev() {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let j = ((*seed >> 33) as usize) % (i + 1);
        slice.swap(i, j);
    }
}

fn permute_mip(prob: &MipProblem, mut seed: u64) -> MipProblem {
    let n = prob.num_vars();
    let m = prob.num_rows();
    let mut col_perm: Vec<usize> = (0..n).collect();
    let mut row_perm: Vec<usize> = (0..m).collect();
    lcg_shuffle(&mut col_perm, &mut seed);
    lcg_shuffle(&mut row_perm, &mut seed);
    let mut inv_col = vec![0usize; n];
    for (new_c, &old_c) in col_perm.iter().enumerate() {
        inv_col[old_c] = new_c;
    }
    let vars: Vec<Variable> = col_perm.iter().map(|&old| prob.vars[old].clone()).collect();
    let rows: Vec<ConstraintRow> = row_perm
        .iter()
        .map(|&old_r| {
            let r = &prob.rows[old_r];
            let mut pairs: Vec<(ColIdx, f64)> = r
                .cols
                .iter()
                .zip(r.vals.iter())
                .map(|(&c, &v)| (ColIdx(inv_col[c.as_usize()] as u32), v))
                .collect();
            lcg_shuffle(&mut pairs, &mut seed);
            let (cols, vals) = pairs.into_iter().unzip();
            ConstraintRow {
                name: r.name.clone(),
                sense: r.sense,
                lhs: r.lhs,
                rhs: r.rhs,
                cols,
                vals,
            }
        })
        .collect();
    MipProblem::new(
        prob.name.clone(),
        prob.obj_name.clone(),
        prob.obj_sense,
        prob.obj_offset,
        vars,
        rows,
    )
}

#[test]
fn shuffled_articulated_4_chromatic_20_orderings() {
    let (num_verts, edges) = build_articulated_grotzsch_graph(40);
    let base = build_coloring_mip(&ColorMipSpec {
        name: "art_grotzsch",
        num_verts,
        edges: &edges,
        k_colors: 4,
        sense: ObjSense::Minimize,
        color_obj: 1.0,
        obj_offset: 0.0,
        split_le1_form: false,
    });
    for seed in 1u64..=20 {
        let shuffled = permute_mip(&base, seed * 7919 + 17);
        let out = solve_mip(
            &shuffled,
            &SolveConfig {
                time_limit_s: 10.0,
                seed,
                ..SolveConfig::default()
            },
        );
        assert_eq!(out.stats.status, SolveStatus::Optimal, "seed {seed}");
        assert!((out.stats.primal_bound.unwrap_or(-1.0) - 4.0).abs() < 1e-6);
        assert!((out.stats.dual_bound.unwrap_or(-1.0) - 4.0).abs() < 1e-6);
        assert_eq!(out.stats.lp_iters, 0, "seed {seed} should close pre-LP");
        assert!(
            out.stats
                .telemetry
                .heuristics
                .contains_key("separator_decomp"),
            "seed {seed} should record separator_decomp telemetry"
        );
        assert!(out.solution.is_some(), "seed {seed} must have solution");
        if let Some(sol) = out.solution.as_ref() {
            let verified = verify_original_solution(&shuffled, &sol.values);
            assert!(verified.is_some(), "seed {seed} solution failed verify");
        }
    }
}

#[test]
fn block_gluing_primal_and_articulated_coloring_verify() {
    let (num_verts, edges) = build_articulated_grotzsch_graph(12);
    let mut adj = vec![Vec::new(); num_verts];
    for &(u, v) in &edges {
        adj[u].push(v);
        adj[v].push(u);
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
    }
    let blocks = biconnected_components(&adj);
    assert_eq!(blocks.len(), 25);
    assert_eq!(blocks[0].verts.len(), 3);
    assert_eq!(blocks.last().map(|b| b.verts.len()), Some(11));

    let budget = Budget::unbounded();
    let mut block_cols = Vec::with_capacity(blocks.len());
    for block in &blocks {
        let res = check_k_colorable(&block.local_adj, 4, 10_000, budget);
        assert!(matches!(res, KColorResult::Colorable(_)), "got {res:?}");
        if let KColorResult::Colorable(c) = res {
            block_cols.push(c);
        }
    }
    let glued = glue_block_colorings(num_verts, &adj, &blocks, &block_cols);
    assert!(glued.is_some(), "gluing must succeed");
    if let Some((used, global_colors)) = glued {
        assert_eq!(used, 4);
        assert_eq!(global_colors.len(), num_verts);
        for &(u, v) in &edges {
            assert_ne!(global_colors[u], global_colors[v]);
        }
    }

    let mip = build_coloring_mip(&ColorMipSpec {
        name: "gluing_split_le1",
        num_verts,
        edges: &edges,
        k_colors: 4,
        sense: ObjSense::Minimize,
        color_obj: 1.0,
        obj_offset: 0.0,
        split_le1_form: true,
    });
    let out = solve_mip(&mip, &SolveConfig::default());
    assert_eq!(out.stats.status, SolveStatus::Optimal);
    assert!((out.stats.primal_bound.unwrap_or(-1.0) - 4.0).abs() < 1e-6);
    assert!((out.stats.dual_bound.unwrap_or(-1.0) - 4.0).abs() < 1e-6);
    assert!(out.solution.is_some());
    if let Some(sol) = out.solution.as_ref() {
        assert!(verify_original_solution(&mip, &sol.values).is_some());
    }
}

#[test]
fn infeasible_4_chromatic_with_3_colors_proven_infeasible() {
    let (num_verts, edges) = build_articulated_grotzsch_graph(8);
    let mip = build_coloring_mip(&ColorMipSpec {
        name: "grotzsch_3col_infeas",
        num_verts,
        edges: &edges,
        k_colors: 3,
        sense: ObjSense::Minimize,
        color_obj: 1.0,
        obj_offset: 0.0,
        split_le1_form: false,
    });
    let out = solve_mip(&mip, &SolveConfig::default());
    assert_eq!(out.stats.status, SolveStatus::Infeasible);
    assert_eq!(out.stats.lp_iters, 0);
    assert!(out.solution.is_none());
}

#[test]
fn certificate_replay_rejects_tampered_witnesses() {
    let edges = grotzsch_edges();
    let mip = build_coloring_mip(&ColorMipSpec {
        name: "tamper_base",
        num_verts: 11,
        edges: &edges,
        k_colors: 4,
        sense: ObjSense::Minimize,
        color_obj: 1.0,
        obj_offset: 0.0,
        split_le1_form: false,
    });
    let budget = Budget::unbounded();
    assert!(passes_cheap_screen(&mip, budget));
    let model_opt = extract_coloring_model(&mip, budget);
    assert!(model_opt.is_some());
    let Some(model) = model_opt else {
        return;
    };
    let blocks = biconnected_components(&model.adj);
    assert_eq!(blocks.len(), 1);
    assert!(matches!(
        check_k_colorable(&blocks[0].local_adj, 3, 10_000, budget),
        KColorResult::Uncolorable { .. }
    ));
    let obs = shrink_obstruction(&blocks[0], 3, 5_000, budget);
    let cert_opt = build_certificate(&model, &obs, 3);
    assert!(cert_opt.is_some());
    let Some(valid_cert) = cert_opt else {
        return;
    };
    assert_eq!(
        verify_non_k_colorable_certificate(&mip, &valid_cert, 50_000, budget),
        Some(VerifiedColorBound::LowerBound {
            min_colors: 4,
            exact_min_bound: Rat128::from_i64(4),
        })
    );

    let mut bad_edge = valid_cert.clone();
    bad_edge.sub_edges[0].conflict_rows[0] = bad_edge.sub_edges[0].conflict_rows[1];
    assert!(verify_non_k_colorable_certificate(&mip, &bad_edge, 50_000, budget).is_none());

    let mut bad_choice = valid_cert.clone();
    bad_choice.sub_verts[0].choice_row = bad_choice.sub_edges[0].conflict_rows[0];
    assert!(verify_non_k_colorable_certificate(&mip, &bad_choice, 50_000, budget).is_none());

    let mut bad_act = valid_cert.clone();
    bad_act.sub_verts[0].act_rows[0] = bad_act.sub_verts[0].choice_row;
    assert!(verify_non_k_colorable_certificate(&mip, &bad_act, 50_000, budget).is_none());

    let mut bad_cost = valid_cert.clone();
    bad_cost.color_cost = Rat128::from_i64(2);
    assert!(verify_non_k_colorable_certificate(&mip, &bad_cost, 50_000, budget).is_none());

    let mut colorable_sub = valid_cert.clone();
    colorable_sub.sub_edges.pop();
    assert!(verify_non_k_colorable_certificate(&mip, &colorable_sub, 50_000, budget).is_none());

    let mut unbounded_mip = mip.clone();
    unbounded_mip.vars.push(Variable {
        name: "z_unb".to_string(),
        var_type: VarType::Continuous,
        lb: f64::NEG_INFINITY,
        ub: 10.0,
        obj: 1.0,
    });
    assert!(
        verify_non_k_colorable_certificate(&unbounded_mip, &valid_cert, 50_000, budget).is_none()
    );
}

#[test]
fn maximize_offset_nonunit_cost_extra_vars_and_paranoia() {
    let edges = grotzsch_edges();
    let mut mip = build_coloring_mip(&ColorMipSpec {
        name: "max_nonunit_offset",
        num_verts: 11,
        edges: &edges,
        k_colors: 4,
        sense: ObjSense::Maximize,
        color_obj: -2.5,
        obj_offset: 20.0,
        split_le1_form: false,
    });
    mip.vars.push(Variable {
        name: "z_pos".to_string(),
        var_type: VarType::Continuous,
        lb: 0.0,
        ub: 4.0,
        obj: 1.5,
    });
    mip.vars.push(Variable {
        name: "z_neg".to_string(),
        var_type: VarType::Continuous,
        lb: 2.0,
        ub: 5.0,
        obj: -1.0,
    });
    let out = solve_mip(&mip, &SolveConfig::default());
    assert_eq!(out.stats.status, SolveStatus::Optimal);
    assert!((out.stats.primal_bound.unwrap_or(-1.0) - 14.0).abs() < 1e-6);
    assert!((out.stats.dual_bound.unwrap_or(-1.0) - 14.0).abs() < 1e-6);
    assert!(out.solution.is_some());
    if let Some(sol) = out.solution.as_ref() {
        assert!(verify_original_solution(&mip, &sol.values).is_some());
        let dbg = DebugSolution::new(sol.values.clone(), 1e-6);
        let out_paranoia = solve_mip(
            &mip,
            &SolveConfig {
                debug_solution: Some(dbg),
                ..SolveConfig::default()
            },
        );
        assert_eq!(out_paranoia.stats.status, SolveStatus::Optimal);
        assert!((out_paranoia.stats.primal_bound.unwrap_or(-1.0) - 14.0).abs() < 1e-6);
    }
}

#[test]
fn partial_coverage_side_constraint_and_disable_toggle() {
    let edges = grotzsch_edges();
    let mut mip = build_coloring_mip(&ColorMipSpec {
        name: "partial_side_constraint",
        num_verts: 11,
        edges: &edges,
        k_colors: 4,
        sense: ObjSense::Minimize,
        color_obj: 1.0,
        obj_offset: 0.0,
        split_le1_form: false,
    });
    mip.rows.push(ConstraintRow {
        name: "side_fix".to_string(),
        sense: RowSense::Eq,
        lhs: 1.0,
        rhs: 1.0,
        cols: vec![ColIdx(4)],
        vals: vec![1.0],
    });
    let out = solve_mip(&mip, &SolveConfig::default());
    assert_eq!(out.stats.status, SolveStatus::Optimal);
    assert!((out.stats.primal_bound.unwrap_or(-1.0) - 4.0).abs() < 1e-6);
    assert!((out.stats.dual_bound.unwrap_or(-1.0) - 4.0).abs() < 1e-6);
    assert!(out.solution.is_some());
    if let Some(sol) = out.solution.as_ref() {
        assert!(verify_original_solution(&mip, &sol.values).is_some());
    }

    let mut toggles = SolverToggles::default();
    toggles.disable(Component::SeparatorDecomp);
    let out_off = solve_mip(
        &mip,
        &SolveConfig {
            toggles,
            ..SolveConfig::default()
        },
    );
    assert_eq!(out_off.stats.status, SolveStatus::Optimal);
    assert!(
        !out_off
            .stats
            .telemetry
            .heuristics
            .contains_key("separator_decomp")
    );
}

#[test]
fn tiny_work_limit_terminates_cleanly_without_wrong_bound() {
    let (num_verts, edges) = build_articulated_grotzsch_graph(30);
    let mip = build_coloring_mip(&ColorMipSpec {
        name: "budget_interrupt",
        num_verts,
        edges: &edges,
        k_colors: 4,
        sense: ObjSense::Minimize,
        color_obj: 1.0,
        obj_offset: 0.0,
        split_le1_form: false,
    });
    let out = solve_mip(
        &mip,
        &SolveConfig {
            deterministic: true,
            work_limit: Some(500),
            ..SolveConfig::default()
        },
    );
    assert!(matches!(
        out.stats.status,
        SolveStatus::WorkLimit | SolveStatus::Optimal
    ));
    if let Some(db) = out.stats.dual_bound {
        assert!(db <= 4.0 + 1e-6, "invalid dual bound {db}");
    }
    if let Some(sol) = out.solution.as_ref() {
        assert!(verify_original_solution(&mip, &sol.values).is_some());
    }
}

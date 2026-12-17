#!/usr/bin/env python3
"""Semantic mutation audit for the MIP solver verification suite.

Applies targeted, realistic mathematical and soundness defects one at a time inside
isolated temporary `git worktree` checkouts (sharing a dedicated `CARGO_TARGET_DIR`
for fast incremental rebuilds), runs the verification suite:
  1. `cargo test --workspace --no-run` (compile gate — never counts as a kill)
  2. `cargo test --workspace`
  3. `cargo test --workspace --features edt-solver-cli/paranoia --no-run`
  4. `cargo test --workspace --features edt-solver-cli/paranoia`
  5. `python3 -m unittest benchmarks/test_bench.py`

and classifies each mutation as:
  - KILLED_BY_TEST      : caught by standard `cargo test --workspace`
  - KILLED_BY_PARANOIA  : escaped standard tests, caught by `--features edt-solver-cli/paranoia`
  - KILLED_BY_BENCH     : escaped Rust tests, caught by `benchmarks/test_bench.py`
  - ESCAPED             : compiled cleanly and passed every verification stage
  - TIMEOUT             : exceeded per-stage timeout (e.g. infinite loop)
  - COMPILE_ERROR       : failed to compile (bug in mutation spec, never inflates kill rate)
  - STALE_TARGET        : target substring did not match uniquely in the checked-out revision
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
from typing import Sequence

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_TARGET_DIR = pathlib.Path("/tmp/mutation_audit_target")


@dataclasses.dataclass(frozen=True)
class Mutation:
    id: str
    category: str
    rel_path: str
    target: str
    replacement: str
    description: str


@dataclasses.dataclass
class MutationResult:
    id: str
    category: str
    rel_path: str
    description: str
    outcome: str
    killed_by: str
    elapsed_s: float
    detail: str = ""


MUTATIONS: tuple[Mutation, ...] = (
    Mutation(
        id="M01_dual_bound_drop_small_rc",
        category="dual-bound",
        rel_path="crates/edt-solver-core/src/lp/safe_dual.rs",
        target=(
            "    for ((&c, &l), &u) in reduced_costs.iter().zip(col_bounds.0).zip(col_bounds.1) {\n"
            "        b = add_directed(b, term_bound_down(c, l, u)?, false);\n"
            "    }"
        ),
        replacement=(
            "    for ((&c, &l), &u) in reduced_costs.iter().zip(col_bounds.0).zip(col_bounds.1) {\n"
            "        if c.abs() <= 1e-12 {\n"
            "            continue;\n"
            "        }\n"
            "        b = add_directed(b, term_bound_down(c, l, u)?, false);\n"
            "    }"
        ),
        description=(
            "Drops reduced costs with |d| <= 1e-12 in compute_safe_dual_bound, "
            "allowing invalid Neumaier-Shcherbina dual bounds on large domains."
        ),
    ),
    Mutation(
        id="M02_dual_cutoff_as_optimal",
        category="lp-status",
        rel_path="crates/edt-solver-core/src/lp/dual_simplex.rs",
        target=(
            "            PhaseResult::DualCutoff => self.build_solution(LpStatus::DualCutoff, obj_override),"
        ),
        replacement=(
            "            PhaseResult::DualCutoff => self.build_solution(LpStatus::Optimal, obj_override),"
        ),
        description=(
            "Maps PhaseResult::DualCutoff back to LpStatus::Optimal, exposing an "
            "infeasible basic primal vector as optimal."
        ),
    ),
    Mutation(
        id="M03_parallel_swallow_panic",
        category="parallel-soundness",
        rel_path="crates/edt-solver-core/src/search/parallel.rs",
        target=(
            "        match h.join() {\n"
            "            Ok(mut chunk) => out.append(&mut chunk),\n"
            "            Err(_) => worker_failed = true,\n"
            "        }"
        ),
        replacement=(
            "        match h.join() {\n"
            "            Ok(mut chunk) => {\n"
            "                let _ = chunk.pop();\n"
            "                out.append(&mut chunk);\n"
            "            }\n"
            "            Err(_) => {},\n"
            "        }"
        ),
        description=(
            "Silently drops the last evaluated node from each parallel worker batch and "
            "ignores worker join errors."
        ),
    ),
    Mutation(
        id="M04_verify_accept_nan",
        category="verifier-soundness",
        rel_path="crates/edt-solver-verify/src/lib.rs",
        target=(
            "        if !val.is_finite() {\n"
            "            max_bound_viol = f64::INFINITY;\n"
            "            failures.push(format!(\n"
            "                \"variable '{}' has non-finite value {val}\",\n"
            "                var.name\n"
            "            ));\n"
            "            continue;\n"
            "        }"
        ),
        replacement=(
            "        if !val.is_finite() {\n"
            "            continue;\n"
            "        }"
        ),
        description=(
            "Skips rejecting non-finite (NaN/Inf) variable values in edt-solver-verify::check_solution."
        ),
    ),
    Mutation(
        id="M05_fbbt_overtighten",
        category="domain-propagation",
        rel_path="crates/edt-solver-core/src/search/fbbt.rs",
        target=(
            "                let b = (rhs - mwo) / a;\n"
            "                if b.is_finite() && b.abs() <= 1e14 {\n"
            "                    if a > 0.0 {\n"
            "                        nu = nu.min(b);\n"
            "                    } else {\n"
            "                        nl = nl.max(b);\n"
            "                    }\n"
            "                }"
        ),
        replacement=(
            "                let b = (rhs - mwo) / a;\n"
            "                if b.is_finite() && b.abs() <= 1e14 {\n"
            "                    if a > 0.0 {\n"
            "                        nu = nu.min(b - 1e-1);\n"
            "                    } else {\n"
            "                        nl = nl.max(b + 1e-1);\n"
            "                    }\n"
            "                }"
        ),
        description=(
            "Overtightens search FBBT implied variable bounds by 1e-1, "
            "cutting off valid feasible solutions."
        ),
    ),
    Mutation(
        id="M06_postsolve_sign_flip",
        category="presolve-postsolve",
        rel_path="crates/edt-solver-core/src/presolve/postsolve.rs",
        target=(
            "                PostsolveOp::Linear(sub) => {\n"
            "                    let mut val = sub.offset;\n"
            "                    for &(col, coeff) in &sub.terms {\n"
            "                        val += coeff * orig[col];\n"
            "                    }\n"
            "                    orig[sub.elim_orig] = val;\n"
            "                }"
        ),
        replacement=(
            "                PostsolveOp::Linear(sub) => {\n"
            "                    let mut val = sub.offset;\n"
            "                    for &(col, coeff) in &sub.terms {\n"
            "                        val -= coeff * orig[col];\n"
            "                    }\n"
            "                    orig[sub.elim_orig] = val;\n"
            "                }"
        ),
        description=(
            "Flips the sign of linear substitution terms during reverse-order postsolve."
        ),
    ),
    Mutation(
        id="M07_cut_rhs_tighten",
        category="cutting-planes",
        rel_path="crates/edt-solver-core/src/cuts/mod.rs",
        target=(
            "        for c in &mut pool[mark..] {\n"
            "            c.family = fam;\n"
            "        }\n"
            "        verify_cuts_paranoia(env, &pool[mark..], label);"
        ),
        replacement=(
            "        for c in &mut pool[mark..] {\n"
            "            c.family = fam;\n"
            "            c.rhs -= 0.5;\n"
            "        }\n"
            "        verify_cuts_paranoia(env, &pool[mark..], label);"
        ),
        description=(
            "Tightens every separated cutting plane's RHS by -0.5, producing invalid cuts."
        ),
    ),
    Mutation(
        id="M08_incumbent_skip_feas",
        category="incumbent-verification",
        rel_path="crates/edt-solver-core/src/search/heuristics.rs",
        target=(
            "        if !within_tol(low_viol.max(high_viol), FEAS_TOL) {\n"
            "            return None;\n"
            "        }"
        ),
        replacement="        let _ = (low_viol, high_viol);",
        description=(
            "Skips linear row-violation checks in verify_original_solution, "
            "allowing infeasible incumbents."
        ),
    ),
    Mutation(
        id="M09_obj_int_round_up",
        category="dual-rounding",
        rel_path="crates/edt-solver-core/src/search/types.rs",
        target=(
            "pub(super) fn round_min_dual(min_dual: f64, obj_is_integral: bool) -> f64 {\n"
            "    if obj_is_integral && min_dual.is_finite() && min_dual.abs() < 1e14 {\n"
            "        (min_dual - 1e-5).ceil()\n"
            "    } else {\n"
            "        min_dual\n"
            "    }\n"
            "}"
        ),
        replacement=(
            "pub(super) fn round_min_dual(min_dual: f64, obj_is_integral: bool) -> f64 {\n"
            "    let _ = obj_is_integral;\n"
            "    if min_dual.is_finite() && min_dual.abs() < 1e14 {\n"
            "        (min_dual - 1e-5).ceil()\n"
            "    } else {\n"
            "        min_dual\n"
            "    }\n"
            "}"
        ),
        description=(
            "Rounds dual lower bound up to an integer even when the objective is non-integral."
        ),
    ),
    Mutation(
        id="M10_rc_fix_wrong_sign",
        category="reduced-cost-fixing",
        rel_path="crates/edt-solver-core/src/search/submip.rs",
        target=(
            "            VarStatus::AT_LOWER if d > 1e-6 && lp.col_lb[j].is_finite() => {\n"
            "                let new_ub = (lp.col_lb[j] + gap / d + 1e-6).floor();\n"
            "                if new_ub < lp.col_ub[j] - 0.5 && new_ub >= lp.col_lb[j] - BOUND_TOL {\n"
            "                    let orig_c = ColIdx(map.reduced_to_orig[j] as u32);\n"
            "                    if let Some(dbg) = debug_sol {\n"
            "                        dbg.check_var_bound(orig_c, lp.col_lb[j], new_ub, \"root_rc_fix_ub\");\n"
            "                    }\n"
            "                    lp.col_ub[j] = new_ub;\n"
            "                    fixed += 1;\n"
            "                }\n"
            "            }"
        ),
        replacement=(
            "            VarStatus::AT_LOWER if d > 1e-6 && lp.col_lb[j].is_finite() => {\n"
            "                let new_ub = (lp.col_lb[j] + gap / d + 1e-6).floor();\n"
            "                if new_ub < lp.col_ub[j] - 0.5 && new_ub >= lp.col_lb[j] - BOUND_TOL {\n"
            "                    let bad_lb = (new_ub + 1.0).min(lp.col_ub[j]);\n"
            "                    let orig_c = ColIdx(map.reduced_to_orig[j] as u32);\n"
            "                    if let Some(dbg) = debug_sol {\n"
            "                        dbg.check_var_bound(orig_c, bad_lb, lp.col_ub[j], \"root_rc_fix_ub\");\n"
            "                    }\n"
            "                    lp.col_lb[j] = bad_lb;\n"
            "                    fixed += 1;\n"
            "                }\n"
            "            }"
        ),
        description=(
            "Flips root reduced-cost fixing direction on AtLower variables "
            "(fixes into the pruned upper region instead of tightening ub)."
        ),
    ),
    Mutation(
        id="M11_bnb_prune_loose",
        category="bnb-pruning",
        rel_path="crates/edt-solver-core/src/search/node.rs",
        target=(
            "    if lp_sol.status == LpStatus::DualCutoff\n"
            "        || st\n"
            "            .inc\n"
            "            .min_obj\n"
            "            .is_some_and(|bm| gap_closed(bm, node_safe_min_dual))\n"
            "    {"
        ),
        replacement=(
            "    if lp_sol.status == LpStatus::DualCutoff\n"
            "        || st\n"
            "            .inc\n"
            "            .min_obj\n"
            "            .is_some_and(|bm| gap_closed(bm, node_safe_min_dual + 1.5))\n"
            "    {"
        ),
        description=(
            "Prunes B&B nodes even when dual_bound < incumbent - 1.0 (offset by +1.5)."
        ),
    ),
    Mutation(
        id="M12_det_budget_ignore",
        category="deterministic-budget",
        rel_path="crates/edt-solver-core/src/lp/dual_simplex.rs",
        target=(
            "        loop {\n"
            "            if self.iters >= self.config.max_iters {\n"
            "                if let Some(orig_c) = saved_cost {\n"
            "                    self.cost = orig_c;\n"
            "                }\n"
            "                return PhaseResult::IterationLimit;\n"
            "            }"
        ),
        replacement=(
            "        loop {\n"
            "            if false && self.iters >= self.config.max_iters {\n"
            "                if let Some(orig_c) = saved_cost {\n"
            "                    self.cost = orig_c;\n"
            "                }\n"
            "                return PhaseResult::IterationLimit;\n"
            "            }"
        ),
        description=(
            "Ignores the LP iteration budget cap (self.config.max_iters) in Dual Simplex Phase II."
        ),
    ),
    Mutation(
        id="M13_near_parallel_merge",
        category="presolve-parallel-rows",
        rel_path="crates/edt-solver-core/src/presolve/fbbt.rs",
        target=(
            "        if !lb.is_finite() || !ub.is_finite() {\n"
            "            return None;\n"
            "        }\n"
            "        err_bound += diff * lb.abs().max(ub.abs());\n"
            "        if !err_bound.is_finite() || err_bound > 1e-9 {\n"
            "            return None;\n"
            "        }"
        ),
        replacement="        let _ = (lb, ub, diff);",
        description=(
            "Reintroduces unbounded approximate parallel-row merging without domain error bounding."
        ),
    ),
    Mutation(
        id="M14_intorg_lo_ub_clobber",
        category="mps-parser",
        rel_path="crates/edt-solver-mps/src/lib.rs",
        target=(
            "            if v.is_int && !v.has_lb && !v.has_ub {\n"
            "                v.ub = 1.0;\n"
            "            }"
        ),
        replacement=(
            "            if v.is_int && !v.has_ub && !(v.has_lb && v.lb > 1.0) {\n"
            "                v.ub = 1.0;\n"
            "            }"
        ),
        description=(
            "Reintroduces INTORG upper-bound clobbering to 1.0 when LO <= 1.0 has no UP bound."
        ),
    ),
    Mutation(
        id="M15_allint_silent_drop",
        category="integral-leaf-soundness",
        rel_path="crates/edt-solver-core/src/search/leaf.rs",
        target=(
            "    if let Some((orig_vals, _)) =\n"
            "        try_polish_and_verify(ctx.orig_problem, ctx.reduced, ctx.map, &lp_sol.primal)\n"
            "    {\n"
            "        return IntegralLeafOutcome::Verified(orig_vals);\n"
            "    }\n"
            "\n"
            "    let mut unscaled = DualSimplexSolver::new(ctx.lp, false);"
        ),
        replacement=(
            "    if let Some((orig_vals, _)) =\n"
            "        try_polish_and_verify(ctx.orig_problem, ctx.reduced, ctx.map, &lp_sol.primal)\n"
            "    {\n"
            "        return IntegralLeafOutcome::Verified(orig_vals);\n"
            "    }\n"
            "\n"
            "    if true {\n"
            "        return IntegralLeafOutcome::Infeasible;\n"
            "    }\n"
            "    let mut unscaled = DualSimplexSolver::new(ctx.lp, false);"
        ),
        description=(
            "Silently drops an unverified integer-feasible LP leaf instead of running unscaled repair."
        ),
    ),
    Mutation(
        id="M16_drop_unresolved_numerical_node",
        category="numerical-recovery-soundness",
        rel_path="crates/edt-solver-core/src/search/mod.rs",
        target=(
            "        if !self.incomplete\n"
            "            && !self.worker_failed\n"
            "            && self.active_plunge.is_none()\n"
            "            && self.open_nodes.is_empty()\n"
            "            && self.unresolved_nodes.is_empty()\n"
            "        {"
        ),
        replacement=(
            "        if !self.incomplete\n"
            "            && !self.worker_failed\n"
            "            && self.active_plunge.is_none()\n"
            "            && self.open_nodes.is_empty()\n"
            "            && true\n"
            "        {"
        ),
        description=(
            "Ignores unfathomed unresolved numerical nodes in TreeState::finish, "
            "allowing false Optimal or Infeasible verdicts."
        ),
    ),
)

FAILED_TEST_RE = re.compile(r"^test\s+(\S+)\s+\.\.\.\s+FAILED$", re.MULTILINE)
PANIC_RE = re.compile(r"^thread '([^']+)' panicked", re.MULTILINE)
UNITTEST_FAIL_RE = re.compile(r"^(?:FAIL|ERROR):\s+(\S+)", re.MULTILINE)


def run_cmd(
    cmd: Sequence[str],
    *,
    cwd: pathlib.Path,
    env: dict[str, str] | None = None,
    timeout_s: float | None = None,
) -> tuple[int | None, str]:
    """Runs a subprocess and returns `(returncode, combined_output)`. `returncode` is None on timeout."""
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode, proc.stdout
    except subprocess.TimeoutExpired as exc:
        out = ""
        if exc.stdout:
            out = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else exc.stdout
            )
        return None, f"TIMEOUT after {timeout_s:.1f}s\n{out}"


def extract_failed_tests(output: str) -> str:
    """Extracts concise failing test names from cargo test or unittest output."""
    names = FAILED_TEST_RE.findall(output)
    if not names:
        names = UNITTEST_FAIL_RE.findall(output)
    if not names:
        names = PANIC_RE.findall(output)
    if not names:
        return "nonzero exit"
    deduped = list(dict.fromkeys(names))
    if len(deduped) <= 2:
        return ", ".join(deduped)
    return f"{deduped[0]}, {deduped[1]} (+{len(deduped) - 2} more)"


def summarize_error_tail(output: str, max_lines: int = 12) -> str:
    lines = [ln for ln in output.splitlines() if ln.strip()]
    return "\n".join(lines[-max_lines:])


def remove_worktree(repo_root: pathlib.Path, wt_dir: pathlib.Path) -> None:
    """Reliably removes a temporary git worktree and prunes git metadata."""
    if wt_dir.exists():
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(wt_dir)],
            cwd=repo_root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    if wt_dir.exists():
        shutil.rmtree(wt_dir, ignore_errors=True)
    subprocess.run(
        ["git", "worktree", "prune"],
        cwd=repo_root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def apply_mutation(wt_dir: pathlib.Path, mut: Mutation) -> tuple[bool, str]:
    """Applies a mutation's exact substring replacement. Requires exactly 1 match."""
    target_file = wt_dir / mut.rel_path
    if not target_file.is_file():
        return False, f"file not found: {mut.rel_path}"
    text = target_file.read_text(encoding="utf-8")
    count = text.count(mut.target)
    if count != 1:
        return False, f"expected 1 match for target in {mut.rel_path}, found {count}"
    mutated = text.replace(mut.target, mut.replacement, 1)
    if mutated == text:
        return False, f"replacement is identical to target in {mut.rel_path}"
    target_file.write_text(mutated, encoding="utf-8")
    return True, ""


def validate_mutations_on_worktree(
    wt_dir: pathlib.Path, mutations: Sequence[Mutation]
) -> list[str]:
    """Verifies every mutation target matches uniquely without modifying files."""
    errors: list[str] = []
    for mut in mutations:
        target_file = wt_dir / mut.rel_path
        if not target_file.is_file():
            errors.append(f"{mut.id}: file not found: {mut.rel_path}")
            continue
        text = target_file.read_text(encoding="utf-8")
        count = text.count(mut.target)
        if count != 1:
            errors.append(
                f"{mut.id}: stale target in {mut.rel_path} (expected 1 match, found {count})"
            )
    return errors


def evaluate_mutation(
    repo_root: pathlib.Path,
    rev: str,
    wt_dir: pathlib.Path,
    mut: Mutation,
    env: dict[str, str],
    timeout_s: float,
) -> MutationResult:
    """Runs one mutation inside a fresh isolated temporary git worktree."""
    t0 = time.monotonic()
    remove_worktree(repo_root, wt_dir)
    try:
        rc, out = run_cmd(
            ["git", "worktree", "add", "--detach", str(wt_dir), rev],
            cwd=repo_root,
            timeout_s=60.0,
        )
        if rc != 0:
            return MutationResult(
                id=mut.id,
                category=mut.category,
                rel_path=mut.rel_path,
                description=mut.description,
                outcome="STALE_TARGET",
                killed_by="worktree add failed",
                elapsed_s=time.monotonic() - t0,
                detail=summarize_error_tail(out),
            )

        ok, msg = apply_mutation(wt_dir, mut)
        if not ok:
            return MutationResult(
                id=mut.id,
                category=mut.category,
                rel_path=mut.rel_path,
                description=mut.description,
                outcome="STALE_TARGET",
                killed_by=msg,
                elapsed_s=time.monotonic() - t0,
                detail=msg,
            )

        # Stage 1a: compile check for standard tests (must not count compile errors as kills).
        rc, out = run_cmd(
            ["cargo", "test", "--workspace", "--no-run"],
            cwd=wt_dir,
            env=env,
            timeout_s=timeout_s,
        )
        if rc is None:
            return MutationResult(
                id=mut.id,
                category=mut.category,
                rel_path=mut.rel_path,
                description=mut.description,
                outcome="TIMEOUT",
                killed_by="cargo test --no-run timeout",
                elapsed_s=time.monotonic() - t0,
                detail=summarize_error_tail(out),
            )
        if rc != 0:
            return MutationResult(
                id=mut.id,
                category=mut.category,
                rel_path=mut.rel_path,
                description=mut.description,
                outcome="COMPILE_ERROR",
                killed_by="cargo test --no-run",
                elapsed_s=time.monotonic() - t0,
                detail=summarize_error_tail(out),
            )

        # Stage 1b: standard workspace tests.
        rc, out = run_cmd(
            ["cargo", "test", "--workspace"],
            cwd=wt_dir,
            env=env,
            timeout_s=timeout_s,
        )
        if rc is None:
            return MutationResult(
                id=mut.id,
                category=mut.category,
                rel_path=mut.rel_path,
                description=mut.description,
                outcome="TIMEOUT",
                killed_by="cargo test --workspace (timeout)",
                elapsed_s=time.monotonic() - t0,
                detail=summarize_error_tail(out),
            )
        if rc != 0:
            return MutationResult(
                id=mut.id,
                category=mut.category,
                rel_path=mut.rel_path,
                description=mut.description,
                outcome="KILLED_BY_TEST",
                killed_by=extract_failed_tests(out),
                elapsed_s=time.monotonic() - t0,
                detail=summarize_error_tail(out),
            )

        # Stage 2a: compile check for paranoia feature.
        rc, out = run_cmd(
            ["cargo", "test", "--workspace", "--features", "edt-solver-cli/paranoia", "--no-run"],
            cwd=wt_dir,
            env=env,
            timeout_s=timeout_s,
        )
        if rc is None:
            return MutationResult(
                id=mut.id,
                category=mut.category,
                rel_path=mut.rel_path,
                description=mut.description,
                outcome="TIMEOUT",
                killed_by="paranoia --no-run timeout",
                elapsed_s=time.monotonic() - t0,
                detail=summarize_error_tail(out),
            )
        if rc != 0:
            return MutationResult(
                id=mut.id,
                category=mut.category,
                rel_path=mut.rel_path,
                description=mut.description,
                outcome="COMPILE_ERROR",
                killed_by="cargo test --features edt-solver-cli/paranoia --no-run",
                elapsed_s=time.monotonic() - t0,
                detail=summarize_error_tail(out),
            )

        # Stage 2b: paranoia workspace tests.
        rc, out = run_cmd(
            ["cargo", "test", "--workspace", "--features", "edt-solver-cli/paranoia"],
            cwd=wt_dir,
            env=env,
            timeout_s=timeout_s,
        )
        if rc is None:
            return MutationResult(
                id=mut.id,
                category=mut.category,
                rel_path=mut.rel_path,
                description=mut.description,
                outcome="TIMEOUT",
                killed_by="paranoia test timeout",
                elapsed_s=time.monotonic() - t0,
                detail=summarize_error_tail(out),
            )
        if rc != 0:
            return MutationResult(
                id=mut.id,
                category=mut.category,
                rel_path=mut.rel_path,
                description=mut.description,
                outcome="KILLED_BY_PARANOIA",
                killed_by=extract_failed_tests(out),
                elapsed_s=time.monotonic() - t0,
                detail=summarize_error_tail(out),
            )

        # Stage 3: benchmark harness verification tests.
        rc, out = run_cmd(
            [sys.executable, "-m", "unittest", "benchmarks/test_bench.py"],
            cwd=wt_dir,
            env=env,
            timeout_s=timeout_s,
        )
        if rc is None:
            return MutationResult(
                id=mut.id,
                category=mut.category,
                rel_path=mut.rel_path,
                description=mut.description,
                outcome="TIMEOUT",
                killed_by="test_bench.py timeout",
                elapsed_s=time.monotonic() - t0,
                detail=summarize_error_tail(out),
            )
        if rc != 0:
            return MutationResult(
                id=mut.id,
                category=mut.category,
                rel_path=mut.rel_path,
                description=mut.description,
                outcome="KILLED_BY_BENCH",
                killed_by=extract_failed_tests(out),
                elapsed_s=time.monotonic() - t0,
                detail=summarize_error_tail(out),
            )

        return MutationResult(
            id=mut.id,
            category=mut.category,
            rel_path=mut.rel_path,
            description=mut.description,
            outcome="ESCAPED",
            killed_by="-",
            elapsed_s=time.monotonic() - t0,
        )
    finally:
        remove_worktree(repo_root, wt_dir)


def warm_baseline_worktree(
    repo_root: pathlib.Path,
    rev: str,
    wt_dir: pathlib.Path,
    env: dict[str, str],
    timeout_s: float,
) -> tuple[bool, str]:
    """Verifies clean baseline passes and warms incremental Cargo build artifacts."""
    remove_worktree(repo_root, wt_dir)
    try:
        rc, out = run_cmd(
            ["git", "worktree", "add", "--detach", str(wt_dir), rev],
            cwd=repo_root,
            timeout_s=60.0,
        )
        if rc != 0:
            return False, f"git worktree add failed:\n{summarize_error_tail(out)}"

        stale = validate_mutations_on_worktree(wt_dir, MUTATIONS)
        if stale:
            return False, "Stale mutation target(s):\n" + "\n".join(f"  - {e}" for e in stale)

        for label, cmd in (
            ("cargo test --workspace", ["cargo", "test", "--workspace"]),
            (
                "cargo test --workspace --features edt-solver-cli/paranoia",
                ["cargo", "test", "--workspace", "--features", "edt-solver-cli/paranoia"],
            ),
            (
                "benchmarks/test_bench.py",
                [sys.executable, "-m", "unittest", "benchmarks/test_bench.py"],
            ),
        ):
            rc, out = run_cmd(cmd, cwd=wt_dir, env=env, timeout_s=timeout_s)
            if rc != 0:
                return False, f"Clean baseline failed at '{label}':\n{summarize_error_tail(out)}"
        return True, ""
    finally:
        remove_worktree(repo_root, wt_dir)


def format_markdown_table(results: Sequence[MutationResult]) -> str:
    lines = [
        "| ID | Category | Outcome | Killed By | Elapsed |",
        "| :--- | :--- | :--- | :--- | ---: |",
    ]
    for r in results:
        killed_cell = r.killed_by.replace("|", "\\|")
        lines.append(
            f"| `{r.id}` | `{r.category}` | **{r.outcome}** | `{killed_cell}` | {r.elapsed_s:.2f}s |"
        )
    return "\n".join(lines)


def resolve_commit(repo_root: pathlib.Path, rev: str) -> str:
    rc, out = run_cmd(["git", "rev-parse", "--short", rev], cwd=repo_root)
    if rc != 0:
        raise RuntimeError(f"Unable to resolve git rev '{rev}': {out.strip()}")
    return out.strip()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run semantic mutation audit against isolated git worktrees."
    )
    parser.add_argument(
        "--rev",
        default="HEAD",
        help="Git revision to audit (default: HEAD).",
    )
    parser.add_argument(
        "--target-dir",
        type=pathlib.Path,
        default=DEFAULT_TARGET_DIR,
        help=f"Shared CARGO_TARGET_DIR for incremental builds (default: {DEFAULT_TARGET_DIR}).",
    )
    parser.add_argument(
        "--only",
        default="",
        help="Comma-separated mutation IDs or prefixes to run (default: all).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-stage command timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "--json-out",
        type=pathlib.Path,
        default=None,
        help="Optional path to write structured JSON results.",
    )
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Skip verifying/warming clean baseline before running mutations.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only check that every mutation target matches uniquely, then exit.",
    )
    parser.add_argument(
        "--fail-on-escape",
        action="store_true",
        help="Exit non-zero if any mutation escapes.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    short_sha = resolve_commit(ROOT, args.rev)

    selected = list(MUTATIONS)
    if args.only.strip():
        prefixes = [p.strip() for p in args.only.split(",") if p.strip()]
        selected = [
            m for m in MUTATIONS if any(m.id == p or m.id.startswith(p) for p in prefixes)
        ]
        if not selected:
            print(f"No mutations matched --only={args.only!r}", file=sys.stderr)
            return 2

    if args.validate_only:
        errors = validate_mutations_on_worktree(ROOT, selected)
        if errors:
            print("MUTATION TARGET VALIDATION FAILED:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 2
        print(f"Validated {len(selected)} mutations cleanly on {ROOT.name} ({short_sha}).")
        return 0

    args.target_dir.mkdir(parents=True, exist_ok=True)
    wt_dir = pathlib.Path(f"/tmp/mutation_audit_wt_{os.getpid()}")

    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(args.target_dir)
    env["CARGO_TERM_COLOR"] = "never"

    print(
        f"Semantic Mutation Audit | rev={args.rev} ({short_sha}) | "
        f"mutations={len(selected)} | target_dir={args.target_dir}"
    )

    t_start = time.monotonic()
    try:
        if not args.skip_baseline:
            print("Warming & verifying clean baseline worktree...", flush=True)
            t_base = time.monotonic()
            ok, err = warm_baseline_worktree(ROOT, args.rev, wt_dir, env, args.timeout)
            if not ok:
                print(f"BASELINE FAILED:\n{err}", file=sys.stderr)
                return 2
            print(f"Clean baseline passed ({time.monotonic() - t_base:.2f}s).", flush=True)

        results: list[MutationResult] = []
        for idx, mut in enumerate(selected, start=1):
            print(f"[{idx:02d}/{len(selected):02d}] {mut.id} ({mut.category})...", end=" ", flush=True)
            res = evaluate_mutation(ROOT, args.rev, wt_dir, mut, env, args.timeout)
            results.append(res)
            print(f"{res.outcome} ({res.elapsed_s:.2f}s) [{res.killed_by}]", flush=True)
    finally:
        remove_worktree(ROOT, wt_dir)

    total_elapsed = time.monotonic() - t_start
    killed_test = sum(1 for r in results if r.outcome == "KILLED_BY_TEST")
    killed_paranoia = sum(1 for r in results if r.outcome == "KILLED_BY_PARANOIA")
    killed_bench = sum(1 for r in results if r.outcome == "KILLED_BY_BENCH")
    timeouts = sum(1 for r in results if r.outcome == "TIMEOUT")
    escaped = [r for r in results if r.outcome == "ESCAPED"]
    compile_errors = [r for r in results if r.outcome == "COMPILE_ERROR"]
    stale_targets = [r for r in results if r.outcome == "STALE_TARGET"]

    valid_total = len(results) - len(compile_errors) - len(stale_targets)
    killed_total = killed_test + killed_paranoia + killed_bench
    kill_rate = (100.0 * killed_total / valid_total) if valid_total > 0 else 0.0
    escape_rate = (100.0 * len(escaped) / valid_total) if valid_total > 0 else 0.0

    print()
    print(format_markdown_table(results))
    print()
    print(
        f"Summary ({short_sha}, {total_elapsed:.2f}s): "
        f"killed={killed_total}/{valid_total} ({kill_rate:.1f}%) "
        f"[test={killed_test}, paranoia={killed_paranoia}, bench={killed_bench}], "
        f"escaped={len(escaped)}/{valid_total} ({escape_rate:.1f}%), "
        f"timeout={timeouts}, compile_error={len(compile_errors)}, stale={len(stale_targets)}"
    )

    if escaped:
        print("\nEscaping mutations:")
        for r in escaped:
            print(f"  - {r.id} ({r.category}, {r.rel_path}): {r.description}")

    if compile_errors or stale_targets:
        print("\nInvalid mutations (MUST FIX — excluded from kill rate):", file=sys.stderr)
        for r in compile_errors + stale_targets:
            print(f"  - {r.id} [{r.outcome}]: {r.killed_by}\n{r.detail}", file=sys.stderr)

    if args.json_out is not None:
        payload = {
            "rev": args.rev,
            "commit": short_sha,
            "total_elapsed_s": round(total_elapsed, 3),
            "summary": {
                "total": len(results),
                "valid_total": valid_total,
                "killed_total": killed_total,
                "killed_by_test": killed_test,
                "killed_by_paranoia": killed_paranoia,
                "killed_by_bench": killed_bench,
                "escaped": len(escaped),
                "timeout": timeouts,
                "compile_error": len(compile_errors),
                "stale_target": len(stale_targets),
                "kill_rate_pct": round(kill_rate, 2),
                "escape_rate_pct": round(escape_rate, 2),
            },
            "results": [dataclasses.asdict(r) for r in results],
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report -> {args.json_out}")

    if compile_errors or stale_targets:
        return 2
    if args.fail_on_escape and escaped:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

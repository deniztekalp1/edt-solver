//! Core data structures, strongly-typed indices, telemetry types, and the solver entrypoint.

pub(crate) mod arith;
pub mod budget;
pub(crate) mod conflict_graph;
mod conflict_graph_ops;
pub mod cuts;
pub mod index;
pub(crate) mod indicator;
pub mod lp;
pub mod paranoia;
pub mod presolve;
pub mod problem;
pub mod profiler;
pub mod reformulate;
pub mod replay;
pub mod row_activity;
mod row_activity_inc;
pub mod search;
pub mod solution;
pub mod solve;
pub mod stats;
mod stats_telemetry;
pub mod toggles;
pub mod trace_log;
pub mod types;
pub mod work;

pub use budget::{Budget, Timer, clear_interrupt, is_interrupted, request_interrupt};
pub use index::{ColIdx, CutId, NodeId, RowIdx};
pub use paranoia::DebugSolution;
pub use problem::{IndicatorConstraint, MipProblem, ObjSense, ProblemStats, RowSense, VarType};
pub use profiler::{ComponentProfile, ComponentProfiler, ProfileComponent, ProfileMark};
pub use solve::{Solution, SolveConfig, SolveOutput, solve_mip, solve_mip_with_trace_sink};
pub use stats::{
    CutFamilyStats, HeuristicStats, PhaseTimings, SolveStats, SolveStatus, SubsystemTelemetry,
    TraceEvent, compute_primal_dual_integral,
};
pub use toggles::{Component, SolverToggles};
pub use trace_log::{TraceLog, TraceSink};
pub use types::{ExactLpDual, MinObj, MipDualBound, OrigObj, StopReason, VerifiedOutcome};
pub use work::{WorkCollect, WorkSession, WorkStopGuard};

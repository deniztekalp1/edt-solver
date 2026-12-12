//! Core data structures, strongly-typed indices, telemetry types, and the solver entrypoint.

pub mod index;
pub mod lp;
pub mod paranoia;
pub mod problem;
pub mod solve;
pub mod stats;

pub use index::{ColIdx, NodeId, RowIdx};
pub use paranoia::DebugSolution;
pub use problem::{MipProblem, ObjSense, ProblemStats, RowSense, VarType};
pub use solve::{Solution, SolveConfig, SolveOutput, solve_mip};
pub use stats::{PhaseTimings, SolveStats, SolveStatus, TraceEvent};

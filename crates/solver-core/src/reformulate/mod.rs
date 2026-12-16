//! Exact MILP model reformulations applied between presolve and branch-and-bound.
//!
//! Includes identical-block pattern reformulation (Dantzig-Wolfe aggregation),
//! exact connected-component decomposition, and certified GCD objective-lattice scaling.

pub mod components;
pub mod lattice;
pub mod pattern;
mod pattern_detect;
mod pattern_enum;

pub use components::{
    ComponentDecomposition, ComponentSubproblem, TrivialVar, decompose_connected_components,
};
pub use lattice::{ObjLattice, detect_exact_obj_lattice, round_min_dual_to_lattice};
pub use pattern::{
    PatternFamilyMap, PatternReformulation, ReformulatedMip, try_pattern_reformulation,
    try_pattern_reformulation_with_budget,
};

//! Exact MILP model reformulations applied between presolve and branch-and-bound.
//!
//! Currently implements general identical-block pattern reformulation (Dantzig-Wolfe
//! aggregation of families of identical disjoint bounded integer blocks).

pub mod pattern;
mod pattern_detect;
mod pattern_enum;

pub use pattern::{
    PatternFamilyMap, PatternReformulation, ReformulatedMip, try_pattern_reformulation,
};

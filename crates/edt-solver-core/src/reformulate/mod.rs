//! Exact MILP model reformulations applied between presolve and branch-and-bound.

pub mod lattice;
pub mod rational;

pub use lattice::{
    ObjLattice, certified_lattice_optimal, detect_exact_obj_lattice, round_min_dual_to_lattice,
};
pub use rational::Rat128;

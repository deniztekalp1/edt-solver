//! Exact MILP model reformulations applied between presolve and branch-and-bound.
//!
//! Includes certified GCD objective-lattice detection/scaling and exact 128-bit rationals.

pub mod lattice;
pub mod rational;

pub use lattice::{
    ObjLattice, certified_lattice_optimal, detect_exact_obj_lattice, round_min_dual_to_lattice,
};
pub use rational::Rat128;

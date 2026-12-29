//! Exact MILP model reformulations applied between presolve and branch-and-bound.
//!
//! Includes certified GCD objective-lattice detection and scaling.

pub mod lattice;

pub use lattice::{
    ObjLattice, certified_lattice_optimal, detect_exact_obj_lattice, round_min_dual_to_lattice,
};

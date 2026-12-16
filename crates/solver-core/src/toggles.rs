//! Component enable/disable toggles for controlled A/B ablations.
//!
//! Uses a deterministic `BTreeSet<Component>` so any presolve pass, cut family, or
//! primal heuristic can be disabled via `--disable <comma-list>` without editing code.

use std::collections::BTreeSet;
use std::fmt;

/// Toggleable algorithmic component in the solver pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Component {
    // Presolve passes
    TwoVarSub,
    SingletonCol,
    ImpliedFree,
    ParallelCols,
    DomCols,
    Sparsify,
    RowEnum,
    Cliques,
    IntegerDiv,
    ExactOne,
    Implications,
    Gf2,
    Probing,
    // Cut families & pools
    Cmir,
    FlowCover,
    KnapsackCover,
    CliqueCuts,
    ImpliedBoundCuts,
    ZeroHalf,
    Gmi,
    MixingFlowCuts,
    DisjunctiveCuts,
    NodeCuts,
    GlobalCutPool,
    // Search & reformulation
    Symmetry,
    Restarts,
    Lattice,
    // Primal heuristics
    Rounding,
    Diving,
    FeasJump,
    Repair,
    Rens,
    RinsDive,
    RinsSubmip,
    LocalBranching,
    Polish1Opt,
    Polish2Opt,
    // Reformulations
    PatternReformulation,
    ConnectedComponents,
}

impl Component {
    /// Canonical CLI name for this component.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TwoVarSub => "two_var_sub",
            Self::SingletonCol => "singleton_col",
            Self::ImpliedFree => "implied_free",
            Self::ParallelCols => "parallel_cols",
            Self::DomCols => "dom_cols",
            Self::Sparsify => "sparsify",
            Self::RowEnum => "row_enum",
            Self::Cliques => "cliques",
            Self::IntegerDiv => "integer_div",
            Self::ExactOne => "exact_one",
            Self::Implications => "implications",
            Self::Gf2 => "gf2",
            Self::Probing => "probing",
            Self::Cmir => "cmir",
            Self::FlowCover => "flow_cover",
            Self::KnapsackCover => "knapsack_cover",
            Self::CliqueCuts => "clique_cuts",
            Self::ImpliedBoundCuts => "implied_bound_cuts",
            Self::ZeroHalf => "zero_half",
            Self::Gmi => "gmi",
            Self::MixingFlowCuts => "mixing_flow",
            Self::DisjunctiveCuts => "disjunctive",
            Self::NodeCuts => "node_cuts",
            Self::GlobalCutPool => "global_cut_pool",
            Self::Symmetry => "symmetry",
            Self::Restarts => "restarts",
            Self::Lattice => "lattice",
            Self::Rounding => "rounding",
            Self::Diving => "diving",
            Self::FeasJump => "feas_jump",
            Self::Repair => "repair",
            Self::Rens => "rens",
            Self::RinsDive => "rins_dive",
            Self::RinsSubmip => "rins_submip",
            Self::LocalBranching => "local_branching",
            Self::Polish1Opt => "polish_1opt",
            Self::Polish2Opt => "polish_2opt",
            Self::PatternReformulation => "pattern_reformulation",
            Self::ConnectedComponents => "connected_components",
        }
    }

    /// Parses a component name (case-insensitive).
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "two_var_sub" => Some(Self::TwoVarSub),
            "singleton_col" => Some(Self::SingletonCol),
            "implied_free" => Some(Self::ImpliedFree),
            "parallel_cols" => Some(Self::ParallelCols),
            "dom_cols" => Some(Self::DomCols),
            "sparsify" => Some(Self::Sparsify),
            "row_enum" => Some(Self::RowEnum),
            "cliques" => Some(Self::Cliques),
            "integer_div" => Some(Self::IntegerDiv),
            "exact_one" => Some(Self::ExactOne),
            "implications" => Some(Self::Implications),
            "gf2" => Some(Self::Gf2),
            "probing" => Some(Self::Probing),
            "cmir" => Some(Self::Cmir),
            "flow_cover" => Some(Self::FlowCover),
            "knapsack_cover" => Some(Self::KnapsackCover),
            "clique_cuts" => Some(Self::CliqueCuts),
            "implied_bound_cuts" => Some(Self::ImpliedBoundCuts),
            "zero_half" => Some(Self::ZeroHalf),
            "gmi" => Some(Self::Gmi),
            "mixing_flow" => Some(Self::MixingFlowCuts),
            "disjunctive" => Some(Self::DisjunctiveCuts),
            "node_cuts" => Some(Self::NodeCuts),
            "global_cut_pool" => Some(Self::GlobalCutPool),
            "symmetry" => Some(Self::Symmetry),
            "restarts" => Some(Self::Restarts),
            "lattice" => Some(Self::Lattice),
            "rounding" => Some(Self::Rounding),
            "diving" => Some(Self::Diving),
            "feas_jump" => Some(Self::FeasJump),
            "repair" => Some(Self::Repair),
            "rens" => Some(Self::Rens),
            "rins_dive" => Some(Self::RinsDive),
            "rins_submip" => Some(Self::RinsSubmip),
            "local_branching" => Some(Self::LocalBranching),
            "polish_1opt" => Some(Self::Polish1Opt),
            "polish_2opt" => Some(Self::Polish2Opt),
            "pattern_reformulation" => Some(Self::PatternReformulation),
            "connected_components" => Some(Self::ConnectedComponents),
            _ => None,
        }
    }

    /// All toggleable component names (for error messages and tooling).
    pub const ALL: &'static [Self] = &[
        Self::TwoVarSub,
        Self::SingletonCol,
        Self::ImpliedFree,
        Self::ParallelCols,
        Self::DomCols,
        Self::Sparsify,
        Self::RowEnum,
        Self::Cliques,
        Self::IntegerDiv,
        Self::ExactOne,
        Self::Implications,
        Self::Gf2,
        Self::Probing,
        Self::Cmir,
        Self::FlowCover,
        Self::KnapsackCover,
        Self::CliqueCuts,
        Self::ImpliedBoundCuts,
        Self::ZeroHalf,
        Self::Gmi,
        Self::MixingFlowCuts,
        Self::DisjunctiveCuts,
        Self::NodeCuts,
        Self::GlobalCutPool,
        Self::Symmetry,
        Self::Restarts,
        Self::Lattice,
        Self::Rounding,
        Self::Diving,
        Self::FeasJump,
        Self::Repair,
        Self::Rens,
        Self::RinsDive,
        Self::RinsSubmip,
        Self::LocalBranching,
        Self::Polish1Opt,
        Self::Polish2Opt,
        Self::PatternReformulation,
        Self::ConnectedComponents,
    ];
}

impl fmt::Display for Component {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Set of disabled algorithmic components (empty = all components enabled).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SolverToggles {
    disabled: BTreeSet<Component>,
}

impl SolverToggles {
    /// Parses a comma-separated list of component names to disable.
    ///
    /// # Errors
    /// Returns an error listing valid component names if any token is unknown.
    pub fn from_disable_csv(csv: &str) -> Result<Self, String> {
        let mut disabled = BTreeSet::new();
        for raw in csv.split(',') {
            let token = raw.trim();
            if token.is_empty() {
                continue;
            }
            let Some(comp) = Component::parse(token) else {
                let valid: Vec<&str> = Component::ALL.iter().map(|c| c.as_str()).collect();
                return Err(format!(
                    "unknown --disable component '{token}' (valid: {})",
                    valid.join(", ")
                ));
            };
            disabled.insert(comp);
        }
        Ok(Self { disabled })
    }

    /// Returns `true` iff `component` is currently enabled.
    #[must_use]
    pub fn is_enabled(&self, component: Component) -> bool {
        !self.disabled.contains(&component)
    }

    /// Disables a single component programmatically.
    pub fn disable(&mut self, component: Component) {
        self.disabled.insert(component);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_disable_list_and_rejects_typos() {
        let toggles = SolverToggles::from_disable_csv("zero_half, rens, GMI").ok();
        assert!(toggles.is_some());
        if let Some(t) = toggles {
            assert!(!t.is_enabled(Component::ZeroHalf));
            assert!(!t.is_enabled(Component::Rens));
            assert!(!t.is_enabled(Component::Gmi));
            assert!(t.is_enabled(Component::Cmir));
            assert!(t.is_enabled(Component::FeasJump));
        }
        assert!(SolverToggles::from_disable_csv("not_a_pass").is_err());
    }

    #[test]
    fn all_components_roundtrip_as_str_and_parse_uniquely() {
        let mut seen_names = BTreeSet::new();
        let mut seen_variants = BTreeSet::new();
        for &comp in Component::ALL {
            let name = comp.as_str();
            assert!(
                seen_names.insert(name),
                "duplicate canonical component name '{name}'"
            );
            assert!(
                seen_variants.insert(comp),
                "duplicate variant in Component::ALL: {comp:?}"
            );
            assert_eq!(
                Component::parse(name),
                Some(comp),
                "round-trip failed for '{name}'"
            );
            assert_eq!(
                Component::parse(&name.to_ascii_uppercase()),
                Some(comp),
                "case-insensitive parse failed for '{name}'"
            );
        }
        assert_eq!(Component::ALL.len(), 39);
    }

    #[test]
    fn post_pr25_components_parse_and_disable_cleanly_in_solve() {
        use crate::index::ColIdx;
        use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
        use crate::solve::{SolveConfig, solve_mip};
        use crate::stats::SolveStatus;

        let csv = "integer_div,exact_one,implications,clique_cuts,implied_bound_cuts,\
                   node_cuts,global_cut_pool,symmetry,restarts,lattice,repair,\
                   local_branching,polish_2opt";
        let toggles = SolverToggles::from_disable_csv(csv);
        assert!(toggles.is_ok(), "failed to parse new toggles: {toggles:?}");
        let Ok(toggles) = toggles else {
            return;
        };
        for comp in [
            Component::IntegerDiv,
            Component::ExactOne,
            Component::Implications,
            Component::CliqueCuts,
            Component::ImpliedBoundCuts,
            Component::NodeCuts,
            Component::GlobalCutPool,
            Component::Symmetry,
            Component::Restarts,
            Component::Lattice,
            Component::Repair,
            Component::LocalBranching,
            Component::Polish2Opt,
        ] {
            assert!(!toggles.is_enabled(comp), "{comp} should be disabled");
        }

        // Solve a small MIP with all 13 new components disabled and confirm clean optimality
        // with zero calls to disabled presolve passes and heuristics.
        let vars: Vec<Variable> = (0..6)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -(f64::from(j) + 2.0),
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 5.0,
                cols: (0..6).map(ColIdx).collect(),
                vals: vec![2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
            },
            ConstraintRow {
                name: "r1".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
        ];
        let prob = MipProblem::new(
            "toggles_all_new_off".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let out = solve_mip(
            &prob,
            &SolveConfig {
                toggles,
                ..SolveConfig::default()
            },
        );
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        for skipped_pre in ["integer_div", "exact_one", "implications"] {
            assert!(
                !out.stats
                    .telemetry
                    .presolve_passes
                    .contains_key(skipped_pre),
                "disabled presolve pass '{skipped_pre}' should not have run"
            );
        }
        for skipped_cut in ["clique", "implied_bound"] {
            assert!(
                !out.stats.telemetry.cuts_by_family.contains_key(skipped_cut),
                "disabled cut family '{skipped_cut}' should not have run"
            );
        }
        for skipped_heur in [
            "elastic_repair",
            "elite_crossover",
            "local_branching",
            "polish_2opt",
        ] {
            assert!(
                !out.stats.telemetry.heuristics.contains_key(skipped_heur),
                "disabled heuristic '{skipped_heur}' should not have run"
            );
        }
    }
}

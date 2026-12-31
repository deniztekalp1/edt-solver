//! Component disable toggles for controlled A/B ablations.
//!
//! Uses a deterministic `BTreeSet<Component>` so any presolve pass, cut family, or
//! primal heuristic can be disabled via `--disable <comma-list>` without editing code.

use crate::presolve::BlockProjectionConfig;
use crate::search::rins_two_round::RinsTwoRoundConfig;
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
    CliqueStrengthen,
    IntegerDiv,
    Implications,
    DisjSimplify,
    Gf2,
    Probing,
    PairedProbe,
    RowAggregation,
    RowAggregationOptional,
    RowAggregationCleanup,
    BlockProjection,
    // Cut families
    Cmir,
    FlowCover,
    KnapsackCover,
    CliqueCuts,
    ImpliedBoundCuts,
    ZeroHalf,
    McfCuts,
    Gmi,
    // Cut management
    CutPool,
    InterRoundHeur,
    CutIncumbentCutoff,
    TreeLpPurge,
    TreePoolCuts,
    TreeFreshCuts,
    // Search & reformulation
    AssignmentPricing,
    Symmetry,
    Restarts,
    Lattice,
    Barrier,
    ObjProp,
    MultiDualRc,
    SeparatorDecomp,
    TargetReform,
    // Primal heuristics
    CentralRound,
    Rounding,
    Diving,
    FeasJump,
    LocalMip,
    Rens,
    RinsDive,
    RinsSubmip,
    Polish1Opt,
    Polish2Opt,
    PackingHeur,
    HeurAdaptiveFixRate,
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
            Self::CliqueStrengthen => "clique_strengthen",
            Self::IntegerDiv => "integer_div",
            Self::Implications => "implications",
            Self::DisjSimplify => "disj_simplify",
            Self::Gf2 => "gf2",
            Self::Probing => "probing",
            Self::PairedProbe => "paired_probe",
            Self::RowAggregation => "row_aggregation",
            Self::RowAggregationOptional => "row_aggregation_optional",
            Self::RowAggregationCleanup => "row_aggregation_cleanup",
            Self::BlockProjection => "block_projection",
            Self::Cmir => "cmir",
            Self::FlowCover => "flow_cover",
            Self::KnapsackCover => "knapsack_cover",
            Self::CliqueCuts => "clique_cuts",
            Self::ImpliedBoundCuts => "implied_bound_cuts",
            Self::ZeroHalf => "zero_half",
            Self::McfCuts => "mcf_cuts",
            Self::Gmi => "gmi",
            Self::CutPool => "cut_pool",
            Self::InterRoundHeur => "inter_round_heur",
            Self::CutIncumbentCutoff => "cut_incumbent_cutoff",
            Self::TreeLpPurge => "tree_lp_purge",
            Self::TreePoolCuts => "tree_pool_cuts",
            Self::TreeFreshCuts => "tree_fresh_cuts",
            Self::AssignmentPricing => "assignment_pricing",
            Self::Symmetry => "symmetry",
            Self::Restarts => "restarts",
            Self::Lattice => "lattice",
            Self::Barrier => "barrier",
            Self::ObjProp => "obj_prop",
            Self::MultiDualRc => "multi_dual_rc",
            Self::SeparatorDecomp => "separator_decomp",
            Self::TargetReform => "target_reform",
            Self::CentralRound => "central_round",
            Self::Rounding => "rounding",
            Self::Diving => "diving",
            Self::FeasJump => "feas_jump",
            Self::LocalMip => "local_mip",
            Self::Rens => "rens",
            Self::RinsDive => "rins_dive",
            Self::RinsSubmip => "rins_submip",
            Self::Polish1Opt => "polish_1opt",
            Self::Polish2Opt => "polish_2opt",
            Self::PackingHeur => "packing_heur",
            Self::HeurAdaptiveFixRate => "heur_adaptive_fix_rate",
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
            "clique_strengthen" => Some(Self::CliqueStrengthen),
            "integer_div" => Some(Self::IntegerDiv),
            "implications" => Some(Self::Implications),
            "disj_simplify" => Some(Self::DisjSimplify),
            "gf2" => Some(Self::Gf2),
            "probing" => Some(Self::Probing),
            "paired_probe" => Some(Self::PairedProbe),
            "row_aggregation" => Some(Self::RowAggregation),
            "row_aggregation_optional" => Some(Self::RowAggregationOptional),
            "row_aggregation_cleanup" => Some(Self::RowAggregationCleanup),
            "block_projection" => Some(Self::BlockProjection),
            "cmir" => Some(Self::Cmir),
            "flow_cover" => Some(Self::FlowCover),
            "knapsack_cover" => Some(Self::KnapsackCover),
            "clique_cuts" => Some(Self::CliqueCuts),
            "implied_bound_cuts" => Some(Self::ImpliedBoundCuts),
            "zero_half" => Some(Self::ZeroHalf),
            "mcf_cuts" => Some(Self::McfCuts),
            "gmi" => Some(Self::Gmi),
            "cut_pool" => Some(Self::CutPool),
            "inter_round_heur" => Some(Self::InterRoundHeur),
            "cut_incumbent_cutoff" => Some(Self::CutIncumbentCutoff),
            "tree_lp_purge" => Some(Self::TreeLpPurge),
            "tree_pool_cuts" => Some(Self::TreePoolCuts),
            "tree_fresh_cuts" => Some(Self::TreeFreshCuts),
            "assignment_pricing" => Some(Self::AssignmentPricing),
            "symmetry" => Some(Self::Symmetry),
            "restarts" => Some(Self::Restarts),
            "lattice" => Some(Self::Lattice),
            "barrier" => Some(Self::Barrier),
            "obj_prop" => Some(Self::ObjProp),
            "multi_dual_rc" => Some(Self::MultiDualRc),
            "separator_decomp" => Some(Self::SeparatorDecomp),
            "target_reform" => Some(Self::TargetReform),
            "central_round" => Some(Self::CentralRound),
            "rounding" => Some(Self::Rounding),
            "diving" => Some(Self::Diving),
            "feas_jump" => Some(Self::FeasJump),
            "local_mip" => Some(Self::LocalMip),
            "rens" => Some(Self::Rens),
            "rins_dive" => Some(Self::RinsDive),
            "rins_submip" => Some(Self::RinsSubmip),
            "polish_1opt" => Some(Self::Polish1Opt),
            "polish_2opt" => Some(Self::Polish2Opt),
            "packing_heur" => Some(Self::PackingHeur),
            "heur_adaptive_fix_rate" => Some(Self::HeurAdaptiveFixRate),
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
        Self::CliqueStrengthen,
        Self::IntegerDiv,
        Self::Implications,
        Self::DisjSimplify,
        Self::Gf2,
        Self::Probing,
        Self::PairedProbe,
        Self::RowAggregation,
        Self::RowAggregationOptional,
        Self::RowAggregationCleanup,
        Self::BlockProjection,
        Self::Cmir,
        Self::FlowCover,
        Self::KnapsackCover,
        Self::CliqueCuts,
        Self::ImpliedBoundCuts,
        Self::ZeroHalf,
        Self::McfCuts,
        Self::Gmi,
        Self::CutPool,
        Self::InterRoundHeur,
        Self::CutIncumbentCutoff,
        Self::TreeLpPurge,
        Self::TreePoolCuts,
        Self::TreeFreshCuts,
        Self::AssignmentPricing,
        Self::Symmetry,
        Self::Restarts,
        Self::Lattice,
        Self::Barrier,
        Self::ObjProp,
        Self::MultiDualRc,
        Self::SeparatorDecomp,
        Self::TargetReform,
        Self::CentralRound,
        Self::Rounding,
        Self::Diving,
        Self::FeasJump,
        Self::LocalMip,
        Self::Rens,
        Self::RinsDive,
        Self::RinsSubmip,
        Self::Polish1Opt,
        Self::Polish2Opt,
        Self::PackingHeur,
        Self::HeurAdaptiveFixRate,
    ];
}

impl fmt::Display for Component {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Set of disabled algorithmic components (all components are enabled by default).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SolverToggles {
    disabled: BTreeSet<Component>,
    rins_two_round_cfg: RinsTwoRoundConfig,
    block_projection_cfg: BlockProjectionConfig,
    primal_only_presolve: bool,
}

fn parse_component_csv(csv: &str) -> Result<BTreeSet<Component>, String> {
    let mut set = BTreeSet::new();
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
        set.insert(comp);
    }
    Ok(set)
}

impl SolverToggles {
    /// Parses a comma-separated list of component names to disable.
    ///
    /// # Errors
    /// Returns an error listing valid component names if any token is unknown.
    pub fn from_disable_csv(csv: &str) -> Result<Self, String> {
        Ok(Self {
            disabled: parse_component_csv(csv)?,
            rins_two_round_cfg: RinsTwoRoundConfig::default(),
            block_projection_cfg: BlockProjectionConfig::default(),
            primal_only_presolve: false,
        })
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

    /// Returns the active configuration for strict root RINS.
    #[must_use]
    pub const fn rins_two_round_config(&self) -> RinsTwoRoundConfig {
        self.rins_two_round_cfg
    }

    /// Overrides the configuration for strict root RINS.
    pub const fn set_rins_two_round_config(&mut self, cfg: RinsTwoRoundConfig) {
        self.rins_two_round_cfg = cfg;
    }

    #[must_use]
    pub const fn block_projection_config(&self) -> BlockProjectionConfig {
        self.block_projection_cfg
    }

    pub const fn set_block_projection_config(&mut self, cfg: BlockProjectionConfig) {
        self.block_projection_cfg = cfg;
    }

    /// Returns `true` iff presolve must skip all dual (objective-dependent) reductions.
    #[must_use]
    pub const fn is_primal_only_presolve(&self) -> bool {
        self.primal_only_presolve
    }

    /// Returns a clone restricting presolve to primal-exact reductions (preserving feasible set).
    #[must_use]
    pub fn primal_exact_presolve(&self) -> Self {
        let mut copy = self.clone();
        copy.primal_only_presolve = true;
        for c in [
            Component::DomCols,
            Component::ParallelCols,
            Component::SingletonCol,
            Component::ImpliedFree,
            Component::RowAggregation,
            Component::RowAggregationOptional,
            Component::BlockProjection,
            Component::AssignmentPricing,
            Component::TargetReform,
        ] {
            copy.disable(c);
        }
        copy
    }

    /// Returns a clone with below-root tree cut separation disabled (for primal-only sub-MIPs).
    #[must_use]
    pub fn without_tree_cuts(&self) -> Self {
        let mut copy = self.clone();
        copy.disable(Component::TreePoolCuts);
        copy.disable(Component::TreeFreshCuts);
        copy.disable(Component::BlockProjection);
        copy.disable(Component::SeparatorDecomp);
        copy.disable(Component::AssignmentPricing);
        copy.disable(Component::TargetReform);
        copy.disable(Component::CentralRound);
        copy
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
        assert_eq!(Component::ALL.len(), 54);
        let def = SolverToggles::default();
        for &comp in Component::ALL {
            assert!(def.is_enabled(comp), "{comp} should be enabled by default");
        }
        assert_eq!(Component::parse("heur_root_budget"), None);
        assert_eq!(Component::parse("rins_two_round"), None);
    }

    #[test]
    fn default_on_components_disable_independently_via_csv() {
        let def = SolverToggles::default();
        for comp in [
            Component::HeurAdaptiveFixRate,
            Component::RinsSubmip,
            Component::PackingHeur,
            Component::RowAggregation,
            Component::RowAggregationOptional,
            Component::RowAggregationCleanup,
            Component::BlockProjection,
            Component::SeparatorDecomp,
            Component::TargetReform,
            Component::AssignmentPricing,
            Component::CentralRound,
        ] {
            assert!(def.is_enabled(comp), "{comp} should be enabled by default");
        }
        assert_eq!(
            Component::HeurAdaptiveFixRate.as_str(),
            "heur_adaptive_fix_rate"
        );
        assert_eq!(
            Component::parse("HEUR_ADAPTIVE_FIX_RATE"),
            Some(Component::HeurAdaptiveFixRate)
        );

        let disabled = SolverToggles::from_disable_csv(
            "heur_adaptive_fix_rate, rins_submip, packing_heur, row_aggregation, central_round",
        );
        assert!(disabled.is_ok());
        if let Ok(t) = disabled {
            assert!(!t.is_enabled(Component::HeurAdaptiveFixRate));
            assert!(!t.is_enabled(Component::RinsSubmip));
            assert!(!t.is_enabled(Component::PackingHeur));
            assert!(!t.is_enabled(Component::RowAggregation));
            assert!(!t.is_enabled(Component::CentralRound));
            assert!(t.is_enabled(Component::RowAggregationOptional));
            assert!(t.is_enabled(Component::RowAggregationCleanup));
        }

        let no_cleanup = SolverToggles::from_disable_csv("row_aggregation_cleanup");
        assert!(no_cleanup.is_ok());
        if let Ok(t) = no_cleanup {
            assert!(t.is_enabled(Component::RowAggregation));
            assert!(!t.is_enabled(Component::RowAggregationCleanup));
        }

        assert!(SolverToggles::from_disable_csv("heur_root_budget").is_err());
        assert!(SolverToggles::from_disable_csv("rins_two_round").is_err());
    }

    #[test]
    fn post_pr25_components_parse_and_disable_cleanly_in_solve() {
        use crate::index::ColIdx;
        use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
        use crate::solve::{SolveConfig, solve_mip};
        use crate::stats::SolveStatus;

        let csv = "integer_div,implications,clique_cuts,implied_bound_cuts,\
                   symmetry,restarts,lattice,polish_2opt";
        let toggles = SolverToggles::from_disable_csv(csv);
        assert!(toggles.is_ok(), "failed to parse new toggles: {toggles:?}");
        let Ok(toggles) = toggles else {
            return;
        };
        for comp in [
            Component::IntegerDiv,
            Component::Implications,
            Component::CliqueCuts,
            Component::ImpliedBoundCuts,
            Component::Symmetry,
            Component::Restarts,
            Component::Lattice,
            Component::Polish2Opt,
        ] {
            assert!(!toggles.is_enabled(comp), "{comp} should be disabled");
        }

        // Solve a small MIP with all 8 remaining post-PR25 components disabled and confirm clean optimality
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
        for skipped_pre in ["integer_div", "implications"] {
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
        assert!(
            !out.stats.telemetry.heuristics.contains_key("polish_2opt"),
            "disabled heuristic 'polish_2opt' should not have run"
        );
    }
}

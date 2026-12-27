//! Component enable/disable toggles for controlled A/B ablations.
//!
//! Uses a deterministic `BTreeSet<Component>` so any presolve pass, cut family, or
//! primal heuristic can be disabled via `--disable <comma-list>` without editing code.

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
    Gf2,
    Probing,
    RowAggregation,
    RowAggregationOptional,
    RowAggregationCleanup,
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
    Symmetry,
    Restarts,
    Lattice,
    Barrier,
    ObjProp,
    // Primal heuristics
    Rounding,
    Diving,
    FeasJump,
    LocalMip,
    Rens,
    RinsDive,
    RinsSubmip,
    RinsTwoRound,
    Polish1Opt,
    Polish2Opt,
    PackingHeur,
    HeurRootBudget,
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
            Self::Gf2 => "gf2",
            Self::Probing => "probing",
            Self::RowAggregation => "row_aggregation",
            Self::RowAggregationOptional => "row_aggregation_optional",
            Self::RowAggregationCleanup => "row_aggregation_cleanup",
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
            Self::Symmetry => "symmetry",
            Self::Restarts => "restarts",
            Self::Lattice => "lattice",
            Self::Barrier => "barrier",
            Self::ObjProp => "obj_prop",
            Self::Rounding => "rounding",
            Self::Diving => "diving",
            Self::FeasJump => "feas_jump",
            Self::LocalMip => "local_mip",
            Self::Rens => "rens",
            Self::RinsDive => "rins_dive",
            Self::RinsSubmip => "rins_submip",
            Self::RinsTwoRound => "rins_two_round",
            Self::Polish1Opt => "polish_1opt",
            Self::Polish2Opt => "polish_2opt",
            Self::PackingHeur => "packing_heur",
            Self::HeurRootBudget => "heur_root_budget",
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
            "gf2" => Some(Self::Gf2),
            "probing" => Some(Self::Probing),
            "row_aggregation" => Some(Self::RowAggregation),
            "row_aggregation_optional" => Some(Self::RowAggregationOptional),
            "row_aggregation_cleanup" => Some(Self::RowAggregationCleanup),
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
            "symmetry" => Some(Self::Symmetry),
            "restarts" => Some(Self::Restarts),
            "lattice" => Some(Self::Lattice),
            "barrier" => Some(Self::Barrier),
            "obj_prop" => Some(Self::ObjProp),
            "rounding" => Some(Self::Rounding),
            "diving" => Some(Self::Diving),
            "feas_jump" => Some(Self::FeasJump),
            "local_mip" => Some(Self::LocalMip),
            "rens" => Some(Self::Rens),
            "rins_dive" => Some(Self::RinsDive),
            "rins_submip" => Some(Self::RinsSubmip),
            "rins_two_round" => Some(Self::RinsTwoRound),
            "polish_1opt" => Some(Self::Polish1Opt),
            "polish_2opt" => Some(Self::Polish2Opt),
            "packing_heur" => Some(Self::PackingHeur),
            "heur_root_budget" => Some(Self::HeurRootBudget),
            "heur_adaptive_fix_rate" => Some(Self::HeurAdaptiveFixRate),
            _ => None,
        }
    }

    /// Returns `true` iff this component is enabled in [`SolverToggles::default()`].
    #[must_use]
    pub const fn default_enabled(self) -> bool {
        !matches!(
            self,
            Self::RinsTwoRound | Self::HeurRootBudget | Self::HeurAdaptiveFixRate
        )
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
        Self::Gf2,
        Self::Probing,
        Self::RowAggregation,
        Self::RowAggregationOptional,
        Self::RowAggregationCleanup,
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
        Self::Symmetry,
        Self::Restarts,
        Self::Lattice,
        Self::Barrier,
        Self::ObjProp,
        Self::Rounding,
        Self::Diving,
        Self::FeasJump,
        Self::LocalMip,
        Self::Rens,
        Self::RinsDive,
        Self::RinsSubmip,
        Self::RinsTwoRound,
        Self::Polish1Opt,
        Self::Polish2Opt,
        Self::PackingHeur,
        Self::HeurRootBudget,
        Self::HeurAdaptiveFixRate,
    ];
}

impl fmt::Display for Component {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Set of disabled and explicitly enabled algorithmic components.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SolverToggles {
    disabled: BTreeSet<Component>,
    enabled: BTreeSet<Component>,
    rins_two_round_cfg: RinsTwoRoundConfig,
}

fn parse_component_csv(csv: &str, flag: &str) -> Result<BTreeSet<Component>, String> {
    let mut set = BTreeSet::new();
    for raw in csv.split(',') {
        let token = raw.trim();
        if token.is_empty() {
            continue;
        }
        let Some(comp) = Component::parse(token) else {
            let valid: Vec<&str> = Component::ALL.iter().map(|c| c.as_str()).collect();
            return Err(format!(
                "unknown {flag} component '{token}' (valid: {})",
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
            disabled: parse_component_csv(csv, "--disable")?,
            enabled: BTreeSet::new(),
            rins_two_round_cfg: RinsTwoRoundConfig::default(),
        })
    }

    /// Parses optional `--disable` and `--enable` CLI CSV lists (`--disable` wins over `--enable`).
    ///
    /// # Errors
    /// Returns an error listing valid component names if any token is unknown.
    pub fn from_cli_csvs(disable: Option<&str>, enable: Option<&str>) -> Result<Self, String> {
        let mut toggles = match disable {
            Some(csv) => Self::from_disable_csv(csv)?,
            None => Self::default(),
        };
        if let Some(csv) = enable {
            toggles.apply_enable_csv(csv)?;
        }
        Ok(toggles)
    }

    /// Applies a comma-separated list of component names to enable.
    ///
    /// # Errors
    /// Returns an error listing valid component names if any token is unknown.
    pub fn apply_enable_csv(&mut self, csv: &str) -> Result<(), String> {
        for comp in parse_component_csv(csv, "--enable")? {
            self.enabled.insert(comp);
        }
        Ok(())
    }

    /// Returns `true` iff `component` is currently enabled (`--disable` overrides `--enable`).
    #[must_use]
    pub fn is_enabled(&self, component: Component) -> bool {
        !self.disabled.contains(&component)
            && (component.default_enabled() || self.enabled.contains(&component))
    }

    /// Enables a single opt-in component programmatically.
    pub fn enable(&mut self, component: Component) {
        self.enabled.insert(component);
    }

    /// Disables a single component programmatically.
    pub fn disable(&mut self, component: Component) {
        self.disabled.insert(component);
    }

    /// Returns the active configuration for [`Component::RinsTwoRound`].
    #[must_use]
    pub const fn rins_two_round_config(&self) -> RinsTwoRoundConfig {
        self.rins_two_round_cfg
    }

    /// Overrides the configuration for [`Component::RinsTwoRound`].
    pub const fn set_rins_two_round_config(&mut self, cfg: RinsTwoRoundConfig) {
        self.rins_two_round_cfg = cfg;
    }

    /// Returns a clone with below-root tree cut separation disabled (for primal-only sub-MIPs).
    #[must_use]
    pub fn without_tree_cuts(&self) -> Self {
        let mut copy = self.clone();
        copy.disable(Component::TreePoolCuts);
        copy.disable(Component::TreeFreshCuts);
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
        assert_eq!(Component::ALL.len(), 48);
        for &comp in Component::ALL {
            let expected = !matches!(
                comp,
                Component::RinsTwoRound
                    | Component::HeurRootBudget
                    | Component::HeurAdaptiveFixRate
            );
            assert_eq!(
                comp.default_enabled(),
                expected,
                "{comp} default_enabled mismatch"
            );
        }
    }

    #[test]
    fn heur_adaptive_fix_rate_is_off_by_default_and_disable_overrides_enable() {
        let def = SolverToggles::default();
        assert!(!def.is_enabled(Component::HeurAdaptiveFixRate));
        assert_eq!(
            Component::HeurAdaptiveFixRate.as_str(),
            "heur_adaptive_fix_rate"
        );
        assert_eq!(
            Component::parse("heur_adaptive_fix_rate"),
            Some(Component::HeurAdaptiveFixRate)
        );
        assert_eq!(
            Component::parse("HEUR_ADAPTIVE_FIX_RATE"),
            Some(Component::HeurAdaptiveFixRate)
        );

        let enabled = SolverToggles::from_cli_csvs(None, Some("heur_adaptive_fix_rate"));
        assert!(enabled.is_ok());
        if let Ok(t) = enabled {
            assert!(t.is_enabled(Component::HeurAdaptiveFixRate));
            assert!(!t.is_enabled(Component::HeurRootBudget));
        }

        let disable_wins = SolverToggles::from_cli_csvs(
            Some("heur_adaptive_fix_rate"),
            Some("heur_adaptive_fix_rate"),
        );
        assert!(disable_wins.is_ok());
        if let Ok(t) = disable_wins {
            assert!(!t.is_enabled(Component::HeurAdaptiveFixRate));
        }
    }

    #[test]
    fn heur_root_budget_is_off_by_default_and_disable_overrides_enable() {
        let def = SolverToggles::default();
        assert!(!def.is_enabled(Component::HeurRootBudget));
        assert_eq!(Component::HeurRootBudget.as_str(), "heur_root_budget");
        assert_eq!(
            Component::parse("heur_root_budget"),
            Some(Component::HeurRootBudget)
        );
        assert_eq!(
            Component::parse("HEUR_ROOT_BUDGET"),
            Some(Component::HeurRootBudget)
        );

        let enabled = SolverToggles::from_cli_csvs(None, Some("heur_root_budget"));
        assert!(enabled.is_ok());
        if let Ok(t) = enabled {
            assert!(t.is_enabled(Component::HeurRootBudget));
            assert!(!t.is_enabled(Component::RinsTwoRound));
        }

        let disable_wins =
            SolverToggles::from_cli_csvs(Some("heur_root_budget"), Some("heur_root_budget"));
        assert!(disable_wins.is_ok());
        if let Ok(t) = disable_wins {
            assert!(!t.is_enabled(Component::HeurRootBudget));
        }
    }

    #[test]
    fn packing_heur_is_on_by_default_and_independent_of_row_aggregation() {
        let def = SolverToggles::default();
        assert!(def.is_enabled(Component::PackingHeur));
        assert!(def.is_enabled(Component::RowAggregation));

        let pack_only = SolverToggles::from_cli_csvs(Some("row_aggregation"), Some("packing_heur"));
        assert!(pack_only.is_ok());
        if let Ok(t) = pack_only {
            assert!(t.is_enabled(Component::PackingHeur));
            assert!(!t.is_enabled(Component::RowAggregation));
        }

        let row_agg_only =
            SolverToggles::from_cli_csvs(Some("packing_heur"), Some("row_aggregation"));
        assert!(row_agg_only.is_ok());
        if let Ok(t) = row_agg_only {
            assert!(!t.is_enabled(Component::PackingHeur));
            assert!(t.is_enabled(Component::RowAggregation));
        }

        let disable_wins = SolverToggles::from_cli_csvs(Some("packing_heur"), Some("packing_heur"));
        assert!(disable_wins.is_ok());
        if let Ok(t) = disable_wins {
            assert!(!t.is_enabled(Component::PackingHeur));
        }
    }

    #[test]
    fn row_aggregation_optional_is_on_by_default_and_independent() {
        let def = SolverToggles::default();
        assert!(def.is_enabled(Component::RowAggregationOptional));
        assert!(def.is_enabled(Component::RowAggregation));
        assert!(def.is_enabled(Component::PackingHeur));

        let opt_only = SolverToggles::from_cli_csvs(
            Some("row_aggregation,packing_heur"),
            Some("row_aggregation_optional"),
        );
        assert!(opt_only.is_ok());
        if let Ok(t) = opt_only {
            assert!(t.is_enabled(Component::RowAggregationOptional));
            assert!(!t.is_enabled(Component::RowAggregation));
            assert!(!t.is_enabled(Component::PackingHeur));
            assert!(t.is_enabled(Component::RowAggregationCleanup));
        }

        let exact_only = SolverToggles::from_cli_csvs(
            Some("row_aggregation_optional,packing_heur"),
            Some("row_aggregation"),
        );
        assert!(exact_only.is_ok());
        if let Ok(t) = exact_only {
            assert!(t.is_enabled(Component::RowAggregation));
            assert!(!t.is_enabled(Component::RowAggregationOptional));
            assert!(!t.is_enabled(Component::PackingHeur));
        }

        let disable_wins = SolverToggles::from_cli_csvs(
            Some("row_aggregation_optional"),
            Some("row_aggregation,row_aggregation_optional"),
        );
        assert!(disable_wins.is_ok());
        if let Ok(t) = disable_wins {
            assert!(t.is_enabled(Component::RowAggregation));
            assert!(!t.is_enabled(Component::RowAggregationOptional));
        }
    }

    #[test]
    fn enable_and_disable_csvs_follow_default_on_and_disable_wins() {
        let def = SolverToggles::default();
        assert!(def.is_enabled(Component::RowAggregation));
        assert!(def.is_enabled(Component::RowAggregationCleanup));

        let both = SolverToggles::from_cli_csvs(
            Some("row_aggregation,row_aggregation_cleanup"),
            Some("row_aggregation"),
        );
        assert!(both.is_ok());
        if let Ok(t) = both {
            assert!(!t.is_enabled(Component::RowAggregation));
            assert!(!t.is_enabled(Component::RowAggregationCleanup));
        }

        let no_cleanup =
            SolverToggles::from_cli_csvs(Some("row_aggregation_cleanup"), Some("row_aggregation"));
        assert!(no_cleanup.is_ok());
        if let Ok(t) = no_cleanup {
            assert!(t.is_enabled(Component::RowAggregation));
            assert!(!t.is_enabled(Component::RowAggregationCleanup));
        }

        assert!(SolverToggles::from_cli_csvs(None, Some("unknown_comp")).is_err());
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

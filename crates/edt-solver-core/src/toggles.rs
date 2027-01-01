//! Component disable toggles for controlled A/B ablations.
//!
//! Uses a deterministic `BTreeSet<Component>` so any presolve pass, cut family,
//! primal heuristic, or coarse subsystem group (`presolve`, `cuts`, `heuristics`,
//! `local_search`, `submip`, `reformulations`, `search`) can be disabled via
//! `--disable <comma-list>` without editing code.

use crate::presolve::BlockProjectionConfig;
use crate::search::rins_two_round::RinsTwoRoundConfig;
use std::collections::BTreeSet;
use std::fmt;

/// Coarse subsystem category for hierarchical group disables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ComponentGroup {
    Presolve,
    Cuts,
    CutManage,
    Search,
    Reformulations,
    Heuristics,
    LocalSearch,
    Submip,
}

impl ComponentGroup {
    /// Canonical CLI group alias accepted by `--disable`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Presolve => "presolve",
            Self::Cuts => "cuts",
            Self::CutManage => "cut_manage",
            Self::Search => "search",
            Self::Reformulations => "reformulations",
            Self::Heuristics => "heuristics",
            Self::LocalSearch => "local_search",
            Self::Submip => "submip",
        }
    }

    /// Parses a coarse group alias (case-insensitive).
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "presolve" => Some(Self::Presolve),
            "cuts" => Some(Self::Cuts),
            "cut_manage" => Some(Self::CutManage),
            "search" => Some(Self::Search),
            "reformulations" => Some(Self::Reformulations),
            "heuristics" => Some(Self::Heuristics),
            "local_search" => Some(Self::LocalSearch),
            "submip" => Some(Self::Submip),
            _ => None,
        }
    }

    /// Returns `true` iff `component` belongs to this group (transitively for parent groups).
    #[must_use]
    pub const fn contains(self, component: Component) -> bool {
        let g = component.group();
        match self {
            Self::Presolve => matches!(g, Self::Presolve),
            Self::Cuts => matches!(g, Self::Cuts | Self::CutManage),
            Self::CutManage => matches!(g, Self::CutManage),
            Self::Search => matches!(g, Self::Search),
            Self::Reformulations => matches!(g, Self::Reformulations),
            Self::Heuristics => matches!(g, Self::Heuristics | Self::LocalSearch | Self::Submip),
            Self::LocalSearch => matches!(g, Self::LocalSearch),
            Self::Submip => matches!(g, Self::Submip),
        }
    }
}

macro_rules! define_components {
    ($( $variant:ident => ($name:literal, $group:ident) ),+ $(,)?) => {
        /// Toggleable algorithmic component in the solver pipeline.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        pub enum Component {
            $( $variant, )+
        }

        impl Component {
            /// Canonical CLI name for this component.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $( Self::$variant => $name, )+
                }
            }

            /// Primary subsystem group owning this component.
            #[must_use]
            pub const fn group(self) -> ComponentGroup {
                match self {
                    $( Self::$variant => ComponentGroup::$group, )+
                }
            }

            /// Parses a component name (case-insensitive).
            #[must_use]
            pub fn parse(name: &str) -> Option<Self> {
                match name.trim().to_ascii_lowercase().as_str() {
                    $( $name => Some(Self::$variant), )+
                    _ => None,
                }
            }

            /// All toggleable component names (for error messages and tooling).
            pub const ALL: &'static [Self] = &[
                $( Self::$variant, )+
            ];
        }
    };
}

define_components! {
    // Presolve passes
    TwoVarSub => ("two_var_sub", Presolve),
    SingletonCol => ("singleton_col", Presolve),
    ImpliedFree => ("implied_free", Presolve),
    ParallelCols => ("parallel_cols", Presolve),
    DomCols => ("dom_cols", Presolve),
    Sparsify => ("sparsify", Presolve),
    RowEnum => ("row_enum", Presolve),
    Cliques => ("cliques", Presolve),
    CliqueStrengthen => ("clique_strengthen", Presolve),
    IntegerDiv => ("integer_div", Presolve),
    Implications => ("implications", Presolve),
    DisjSimplify => ("disj_simplify", Presolve),
    Gf2 => ("gf2", Presolve),
    Probing => ("probing", Presolve),
    PairedProbe => ("paired_probe", Presolve),
    RowAggregation => ("row_aggregation", Presolve),
    RowAggregationOptional => ("row_aggregation_optional", Presolve),
    RowAggregationCleanup => ("row_aggregation_cleanup", Presolve),
    BlockProjection => ("block_projection", Presolve),
    // Cut families
    Cmir => ("cmir", Cuts),
    FlowCover => ("flow_cover", Cuts),
    KnapsackCover => ("knapsack_cover", Cuts),
    CliqueCuts => ("clique_cuts", Cuts),
    ImpliedBoundCuts => ("implied_bound_cuts", Cuts),
    ZeroHalf => ("zero_half", Cuts),
    McfCuts => ("mcf_cuts", Cuts),
    Gmi => ("gmi", Cuts),
    // Cut management
    CutPool => ("cut_pool", CutManage),
    InterRoundHeur => ("inter_round_heur", CutManage),
    CutIncumbentCutoff => ("cut_incumbent_cutoff", CutManage),
    TreeLpPurge => ("tree_lp_purge", CutManage),
    TreePoolCuts => ("tree_pool_cuts", CutManage),
    TreeFreshCuts => ("tree_fresh_cuts", CutManage),
    // Search & reformulation
    AssignmentPricing => ("assignment_pricing", Reformulations),
    Symmetry => ("symmetry", Search),
    Restarts => ("restarts", Search),
    Lattice => ("lattice", Search),
    Barrier => ("barrier", Search),
    ObjProp => ("obj_prop", Search),
    MultiDualRc => ("multi_dual_rc", Search),
    SeparatorDecomp => ("separator_decomp", Reformulations),
    TargetReform => ("target_reform", Reformulations),
    // Primal heuristics
    CentralRound => ("central_round", Heuristics),
    Rounding => ("rounding", Heuristics),
    Diving => ("diving", Heuristics),
    FeasJump => ("feas_jump", LocalSearch),
    LocalMip => ("local_mip", LocalSearch),
    Rens => ("rens", Submip),
    RinsDive => ("rins_dive", Heuristics),
    RinsSubmip => ("rins_submip", Submip),
    Polish1Opt => ("polish_1opt", LocalSearch),
    Polish2Opt => ("polish_2opt", LocalSearch),
    PackingHeur => ("packing_heur", Reformulations),
    HeurAdaptiveFixRate => ("heur_adaptive_fix_rate", Submip),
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
        if let Some(comp) = Component::parse(token) {
            set.insert(comp);
        } else if let Some(group) = ComponentGroup::parse(token) {
            for &comp in Component::ALL {
                if group.contains(comp) {
                    set.insert(comp);
                }
            }
        } else {
            let valid: Vec<&str> = Component::ALL.iter().map(|c| c.as_str()).collect();
            return Err(format!(
                "unknown --disable component '{token}' (valid: {})",
                valid.join(", ")
            ));
        }
    }
    Ok(set)
}

impl SolverToggles {
    /// Parses a comma-separated list of component or group names to disable.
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

    /// Disables every component belonging to `group` (transitively).
    pub fn disable_group(&mut self, group: ComponentGroup) {
        for &comp in Component::ALL {
            if group.contains(comp) {
                self.disabled.insert(comp);
            }
        }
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
    fn group_disable_expands_transitively() {
        let t = SolverToggles::from_disable_csv("heuristics, reformulations").ok();
        assert!(t.is_some());
        if let Some(t) = t {
            assert!(!t.is_enabled(Component::CentralRound));
            assert!(!t.is_enabled(Component::FeasJump));
            assert!(!t.is_enabled(Component::LocalMip));
            assert!(!t.is_enabled(Component::Rens));
            assert!(!t.is_enabled(Component::RinsSubmip));
            assert!(!t.is_enabled(Component::AssignmentPricing));
            assert!(!t.is_enabled(Component::TargetReform));
            assert!(!t.is_enabled(Component::SeparatorDecomp));
            assert!(!t.is_enabled(Component::PackingHeur));
            assert!(t.is_enabled(Component::Cmir));
            assert!(t.is_enabled(Component::Probing));
        }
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
            assert_eq!(
                ComponentGroup::parse(name),
                None,
                "component name '{name}' collides with group alias"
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

    #[test]
    fn disable_csv_covers_presolve_cut_manage_and_search_components() {
        let csv = "sparsify,row_enum,integer_div,gf2,inter_round_heur,cut_incumbent_cutoff,restarts,polish_1opt";
        let toggles = SolverToggles::from_disable_csv(csv);
        assert!(toggles.is_ok());
        if let Ok(t) = toggles {
            for comp in [
                Component::Sparsify,
                Component::RowEnum,
                Component::IntegerDiv,
                Component::Gf2,
                Component::InterRoundHeur,
                Component::CutIncumbentCutoff,
                Component::Restarts,
                Component::Polish1Opt,
            ] {
                assert!(!t.is_enabled(comp));
            }
            assert!(t.is_enabled(Component::Cmir));
        }
    }
}

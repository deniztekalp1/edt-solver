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
    Gf2,
    Probing,
    // Cut families
    Cmir,
    FlowCover,
    KnapsackCover,
    ZeroHalf,
    Gmi,
    MixingFlowCuts,
    DisjunctiveCuts,
    // Primal heuristics
    Rounding,
    Diving,
    FeasJump,
    Rens,
    RinsDive,
    RinsSubmip,
    Polish1Opt,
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
            Self::Gf2 => "gf2",
            Self::Probing => "probing",
            Self::Cmir => "cmir",
            Self::FlowCover => "flow_cover",
            Self::KnapsackCover => "knapsack_cover",
            Self::ZeroHalf => "zero_half",
            Self::Gmi => "gmi",
            Self::MixingFlowCuts => "mixing_flow",
            Self::DisjunctiveCuts => "disjunctive",
            Self::Rounding => "rounding",
            Self::Diving => "diving",
            Self::FeasJump => "feas_jump",
            Self::Rens => "rens",
            Self::RinsDive => "rins_dive",
            Self::RinsSubmip => "rins_submip",
            Self::Polish1Opt => "polish_1opt",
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
            "gf2" => Some(Self::Gf2),
            "probing" => Some(Self::Probing),
            "cmir" => Some(Self::Cmir),
            "flow_cover" => Some(Self::FlowCover),
            "knapsack_cover" => Some(Self::KnapsackCover),
            "zero_half" => Some(Self::ZeroHalf),
            "gmi" => Some(Self::Gmi),
            "mixing_flow" => Some(Self::MixingFlowCuts),
            "disjunctive" => Some(Self::DisjunctiveCuts),
            "rounding" => Some(Self::Rounding),
            "diving" => Some(Self::Diving),
            "feas_jump" => Some(Self::FeasJump),
            "rens" => Some(Self::Rens),
            "rins_dive" => Some(Self::RinsDive),
            "rins_submip" => Some(Self::RinsSubmip),
            "polish_1opt" => Some(Self::Polish1Opt),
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
        Self::Gf2,
        Self::Probing,
        Self::Cmir,
        Self::FlowCover,
        Self::KnapsackCover,
        Self::ZeroHalf,
        Self::Gmi,
        Self::MixingFlowCuts,
        Self::DisjunctiveCuts,
        Self::Rounding,
        Self::Diving,
        Self::FeasJump,
        Self::Rens,
        Self::RinsDive,
        Self::RinsSubmip,
        Self::Polish1Opt,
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
}

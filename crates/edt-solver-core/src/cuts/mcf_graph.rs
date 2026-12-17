use crate::cuts::VubInfo;
use crate::cuts::pool::collect_merged_row;
use crate::lp::LpProblem;

const MAX_ROW_LEN: usize = 128;
const MAX_BUNDLES: usize = 8_000;
const MAX_BUNDLES_PER_COL: usize = 4;
const MAX_FLOW_NODES: usize = 4_000;

pub(super) struct CapBundle {
    pub(super) flows: Vec<(usize, f64)>,
    pub(super) caps: Vec<(usize, f64)>,
    pub(super) rhs: f64,
}

pub(super) struct FlowNode {
    pub(super) row: usize,
    pub(super) demand: f64,
    pub(super) comp: usize,
}

#[derive(Clone, Copy)]
pub(super) struct FlowEdge {
    pub(super) neighbor: usize,
    pub(super) flow_col: usize,
    pub(super) rel_sign: f64,
}

#[derive(Clone, Copy)]
enum FlowOcc {
    None,
    One(usize, f64),
    Two((usize, f64), (usize, f64)),
    Many,
}

#[derive(Default)]
pub(super) struct McfGraph {
    pub(super) nodes: Vec<FlowNode>,
    pub(super) adj: Vec<Vec<FlowEdge>>,
    pub(super) bundles: Vec<CapBundle>,
    pub(super) col_to_bundles: Vec<Vec<usize>>,
}

impl McfGraph {
    pub(super) fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub(super) fn build(
        lp: &LpProblem,
        is_int: &[bool],
        vubs: &[Option<VubInfo>],
        orig_num_rows: usize,
    ) -> Self {
        if is_int.iter().all(|&b| b) {
            return Self::default();
        }
        let mut terms = Vec::new();
        let cand_rows = collect_candidate_flow_rows(lp, is_int, orig_num_rows, &mut terms);
        if cand_rows.is_empty() || !cand_rows.iter().any(|&(_, d)| d.abs() > 1e-6) {
            return Self::default();
        }
        let mut g = Self {
            nodes: Vec::new(),
            adj: Vec::new(),
            bundles: Vec::new(),
            col_to_bundles: vec![Vec::new(); lp.num_cols],
        };
        extract_cap_bundles(lp, is_int, orig_num_rows, &mut terms, &mut g);
        filter_flow_nodes(lp, is_int, vubs, &cand_rows, &mut terms, &mut g);
        if g.nodes.is_empty() || !g.nodes.iter().any(|n| n.demand.abs() > 1e-6) {
            return Self::default();
        }
        build_flow_adjacency(lp, is_int, &mut terms, &mut g);
        assign_components(&mut g);
        crate::work::add((orig_num_rows + lp.num_cols + lp.row_vals.len()).max(1) as u64);
        g
    }
}

fn extract_cap_bundles(
    lp: &LpProblem,
    is_int: &[bool],
    orig_num_rows: usize,
    terms: &mut Vec<(usize, f64)>,
    g: &mut McfGraph,
) {
    for r in 0..orig_num_rows {
        if g.bundles.len() >= MAX_BUNDLES {
            break;
        }
        let len = lp.row_starts[r + 1] - lp.row_starts[r];
        if !(2..=MAX_ROW_LEN).contains(&len) {
            continue;
        }
        for (sign, rhs) in [(1.0, lp.row_rhs[r]), (-1.0, -lp.row_lhs[r])] {
            if !rhs.is_finite() || rhs.abs() > 1e9 || g.bundles.len() >= MAX_BUNDLES {
                continue;
            }
            collect_merged_row(lp, r, sign, terms);
            let (mut flows, mut caps, mut ok) = (Vec::new(), Vec::new(), terms.len() >= 2);
            for &(c, v) in terms.iter() {
                if !v.is_finite() || !lp.col_lb[c].is_finite() {
                    ok = false;
                    break;
                }
                if !is_int[c] && v > 1e-9 {
                    flows.push((c, v));
                } else if is_int[c] && v < -1e-9 {
                    caps.push((c, -v));
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok || flows.is_empty() || caps.is_empty() {
                continue;
            }
            let bid = g.bundles.len();
            for &(c, _) in &flows {
                if g.col_to_bundles[c].len() < MAX_BUNDLES_PER_COL {
                    g.col_to_bundles[c].push(bid);
                }
            }
            g.bundles.push(CapBundle { flows, caps, rhs });
        }
    }
}

fn collect_candidate_flow_rows(
    lp: &LpProblem,
    is_int: &[bool],
    orig_num_rows: usize,
    terms: &mut Vec<(usize, f64)>,
) -> Vec<(usize, f64)> {
    let mut cand = Vec::new();
    for r in 0..orig_num_rows {
        let is_eq = lp.row_lhs[r].is_finite()
            && lp.row_rhs[r].is_finite()
            && (lp.row_rhs[r] - lp.row_lhs[r]).abs() <= 1e-9;
        let len = lp.row_starts[r + 1] - lp.row_starts[r];
        if !is_eq || !(2..=MAX_ROW_LEN).contains(&len) {
            continue;
        }
        let demand = f64::midpoint(lp.row_lhs[r], lp.row_rhs[r]);
        if !demand.is_finite() || demand.abs() > 1e9 {
            continue;
        }
        collect_merged_row(lp, r, 1.0, terms);
        let (mut cont_cnt, mut ok) = (0usize, terms.len() >= 2);
        for &(c, v) in terms.iter() {
            if !v.is_finite() || !lp.col_lb[c].is_finite() {
                ok = false;
                break;
            }
            if !is_int[c] {
                if (v.abs() - 1.0).abs() > 1e-9 {
                    ok = false;
                    break;
                }
                cont_cnt += 1;
            }
        }
        if ok && cont_cnt >= 2 {
            cand.push((r, demand));
        }
    }
    cand
}

fn filter_flow_nodes(
    lp: &LpProblem,
    is_int: &[bool],
    vubs: &[Option<VubInfo>],
    cand_rows: &[(usize, f64)],
    terms: &mut Vec<(usize, f64)>,
    g: &mut McfGraph,
) {
    for &(r, demand) in cand_rows {
        if g.nodes.len() >= MAX_FLOW_NODES {
            break;
        }
        collect_merged_row(lp, r, 1.0, terms);
        let has_cap = terms
            .iter()
            .any(|&(c, _)| !is_int[c] && (!g.col_to_bundles[c].is_empty() || vubs[c].is_some()));
        if has_cap {
            g.nodes.push(FlowNode {
                row: r,
                demand,
                comp: 0,
            });
        }
    }
}

fn build_flow_adjacency(
    lp: &LpProblem,
    is_int: &[bool],
    terms: &mut Vec<(usize, f64)>,
    g: &mut McfGraph,
) {
    let mut occ = vec![FlowOcc::None; lp.num_cols];
    for (u, node) in g.nodes.iter().enumerate() {
        collect_merged_row(lp, node.row, 1.0, terms);
        for &(c, v) in terms.iter() {
            if is_int[c] {
                continue;
            }
            let s = if v > 0.0 { 1.0 } else { -1.0 };
            occ[c] = match occ[c] {
                FlowOcc::None => FlowOcc::One(u, s),
                FlowOcc::One(u0, s0) => FlowOcc::Two((u0, s0), (u, s)),
                FlowOcc::Two(..) | FlowOcc::Many => FlowOcc::Many,
            };
        }
    }
    g.adj = vec![Vec::new(); g.nodes.len()];
    for (c, &state) in occ.iter().enumerate() {
        if let FlowOcc::Two((u, su), (v, sv)) = state
            && u != v
        {
            let rel_sign = -su * sv;
            g.adj[u].push(FlowEdge {
                neighbor: v,
                flow_col: c,
                rel_sign,
            });
            g.adj[v].push(FlowEdge {
                neighbor: u,
                flow_col: c,
                rel_sign,
            });
        }
    }
}

fn assign_components(g: &mut McfGraph) {
    let mut visited = vec![false; g.nodes.len()];
    let mut queue = Vec::with_capacity(64);
    let mut comp_id = 0usize;
    for start in 0..g.nodes.len() {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.clear();
        queue.push(start);
        let mut head = 0usize;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            g.nodes[u].comp = comp_id;
            for &e in &g.adj[u] {
                if !visited[e.neighbor] {
                    visited[e.neighbor] = true;
                    queue.push(e.neighbor);
                }
            }
        }
        comp_id += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuts::pool::detect_vubs;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    #[test]
    fn fast_exits_empty_on_non_network_models() {
        let pure_ip = MipProblem::new(
            "pure_ip".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1.0,
                },
            ],
            vec![ConstraintRow {
                name: "eq".into(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            }],
        );
        let lp_ip = LpProblem::from_mip(&pure_ip, None, None);
        let is_int_ip = [true, true];
        let vubs_ip = detect_vubs(&pure_ip, &lp_ip);
        let g_ip = McfGraph::build(&lp_ip, &is_int_ip, &vubs_ip, lp_ip.num_rows);
        assert!(g_ip.is_empty());
        assert!(g_ip.bundles.is_empty());
        assert_eq!(g_ip.col_to_bundles.len(), 0);

        let ineq_mip = MipProblem::new(
            "ineq_mip".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "f0".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 5.0,
                    obj: 0.0,
                },
                Variable {
                    name: "f1".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 5.0,
                    obj: 0.0,
                },
                Variable {
                    name: "y".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 5.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "cap".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 1.0, -5.0],
                },
                ConstraintRow {
                    name: "dem".into(),
                    sense: RowSense::Ge,
                    lhs: 3.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        let lp_ineq = LpProblem::from_mip(&ineq_mip, None, None);
        let is_int_ineq = [false, false, true];
        let vubs_ineq = detect_vubs(&ineq_mip, &lp_ineq);
        let g_ineq = McfGraph::build(&lp_ineq, &is_int_ineq, &vubs_ineq, lp_ineq.num_rows);
        assert!(g_ineq.is_empty());
        assert!(g_ineq.bundles.is_empty());
        assert_eq!(g_ineq.col_to_bundles.len(), 0);
    }
}

//! Iterative Tarjan biconnected-component decomposition and deterministic block-cut gluing.

/// Single biconnected component (block) of an undirected graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    pub verts: Vec<usize>,
    pub local_adj: Vec<Vec<usize>>,
    pub num_edges: usize,
}

struct DfsFrame {
    u: usize,
    next_idx: usize,
    parent: usize,
}

fn finalize_block(block_edges: &[(usize, usize)], global_to_local: &mut [usize]) -> Block {
    let mut verts = Vec::with_capacity(block_edges.len() + 1);
    for &(u, v) in block_edges {
        verts.push(u);
        verts.push(v);
    }
    verts.sort_unstable();
    verts.dedup();

    for (local_id, &global_id) in verts.iter().enumerate() {
        global_to_local[global_id] = local_id;
    }

    let mut local_adj = vec![Vec::new(); verts.len()];
    for &(u, v) in block_edges {
        let lu = global_to_local[u];
        let lv = global_to_local[v];
        local_adj[lu].push(lv);
        local_adj[lv].push(lu);
    }
    for nbrs in &mut local_adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }
    let num_edges = local_adj.iter().map(Vec::len).sum::<usize>() / 2;

    for &global_id in &verts {
        global_to_local[global_id] = usize::MAX;
    }
    Block {
        verts,
        local_adj,
        num_edges,
    }
}

/// Computes all biconnected components of `adj` iteratively (non-recursive) and sorts them
/// deterministically smallest-first by `(verts.len(), num_edges, min_vert)`.
#[must_use]
pub fn biconnected_components(adj: &[Vec<usize>]) -> Vec<Block> {
    let n = adj.len();
    let total_deg: usize = adj.iter().map(Vec::len).sum();
    crate::work::add((n + total_deg).max(1) as u64);

    let mut disc = vec![u32::MAX; n];
    let mut low = vec![0u32; n];
    let mut timer = 0u32;
    let mut edge_stack: Vec<(usize, usize)> = Vec::new();
    let mut block_edges: Vec<(usize, usize)> = Vec::new();
    let mut global_to_local = vec![usize::MAX; n];
    let mut stack: Vec<DfsFrame> = Vec::new();
    let mut blocks: Vec<Block> = Vec::new();

    for root in 0..n {
        if disc[root] != u32::MAX || adj[root].is_empty() {
            continue;
        }
        disc[root] = timer;
        low[root] = timer;
        timer += 1;
        stack.push(DfsFrame {
            u: root,
            next_idx: 0,
            parent: usize::MAX,
        });

        while let Some(top) = stack.last_mut() {
            let u = top.u;
            let parent = top.parent;
            if top.next_idx < adj[u].len() {
                let v = adj[u][top.next_idx];
                top.next_idx += 1;
                if disc[v] == u32::MAX {
                    edge_stack.push((u, v));
                    disc[v] = timer;
                    low[v] = timer;
                    timer += 1;
                    stack.push(DfsFrame {
                        u: v,
                        next_idx: 0,
                        parent: u,
                    });
                } else if v != parent && disc[v] < disc[u] {
                    edge_stack.push((u, v));
                    if disc[v] < low[u] {
                        low[u] = disc[v];
                    }
                }
            } else {
                stack.pop();
                if parent != usize::MAX {
                    if low[u] < low[parent] {
                        low[parent] = low[u];
                    }
                    if low[u] >= disc[parent] {
                        block_edges.clear();
                        while let Some(e) = edge_stack.pop() {
                            block_edges.push(e);
                            if e == (parent, u) {
                                break;
                            }
                        }
                        if !block_edges.is_empty() {
                            blocks.push(finalize_block(&block_edges, &mut global_to_local));
                        }
                    }
                }
            }
        }
    }

    blocks.sort_unstable_by_key(|b| (b.verts.len(), b.num_edges, b.verts[0]));
    blocks
}

/// Deterministically glues proper per-block colorings across articulation vertices by color
/// transposition, returning `(num_colors_used, global_colors)` if every edge is properly colored.
#[must_use]
pub fn glue_block_colorings(
    num_verts: usize,
    adj: &[Vec<usize>],
    blocks: &[Block],
    block_colors: &[Vec<usize>],
) -> Option<(usize, Vec<usize>)> {
    if blocks.len() != block_colors.len() {
        return None;
    }
    let mut vert_blocks = vec![Vec::new(); num_verts];
    for (b_idx, block) in blocks.iter().enumerate() {
        if block_colors[b_idx].len() != block.verts.len() {
            return None;
        }
        for &v in &block.verts {
            vert_blocks[v].push(b_idx);
        }
    }

    let mut global_color = vec![usize::MAX; num_verts];
    let mut block_done = vec![false; blocks.len()];
    let mut queue = std::collections::VecDeque::new();

    for start_b in 0..blocks.len() {
        if block_done[start_b] {
            continue;
        }
        block_done[start_b] = true;
        for (li, &v) in blocks[start_b].verts.iter().enumerate() {
            global_color[v] = block_colors[start_b][li];
            queue.push_back(v);
        }
        while let Some(art_v) = queue.pop_front() {
            let target_c = global_color[art_v];
            for &b_idx in &vert_blocks[art_v] {
                if block_done[b_idx] {
                    continue;
                }
                block_done[b_idx] = true;
                let block = &blocks[b_idx];
                let local_art = block.verts.binary_search(&art_v).ok()?;
                let local_c = block_colors[b_idx][local_art];
                for (li, &v) in block.verts.iter().enumerate() {
                    let raw_c = block_colors[b_idx][li];
                    let mapped_c = if raw_c == local_c {
                        target_c
                    } else if raw_c == target_c {
                        local_c
                    } else {
                        raw_c
                    };
                    if global_color[v] == usize::MAX {
                        global_color[v] = mapped_c;
                        queue.push_back(v);
                    } else if global_color[v] != mapped_c {
                        return None;
                    }
                }
            }
        }
    }

    let mut max_color = 0usize;
    for c in &mut global_color {
        if *c == usize::MAX {
            *c = 0;
        }
        if *c > max_color {
            max_color = *c;
        }
    }
    for (u, nbrs) in adj.iter().enumerate() {
        for &v in nbrs {
            if global_color[u] == global_color[v] {
                return None;
            }
        }
    }
    let num_colors = if num_verts == 0 { 0 } else { max_color + 1 };
    Some((num_colors, global_color))
}

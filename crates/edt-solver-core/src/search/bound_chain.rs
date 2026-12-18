//! Persistent parent-linked bound-change chain for zero-clone Branch-and-Bound nodes.

use crate::search::types::BoundChange;
use std::sync::Arc;

#[derive(Debug)]
struct BoundSegment {
    parent: Option<Arc<Self>>,
    changes: Box<[BoundChange]>,
    has_rc_fix: bool,
}

impl Drop for BoundSegment {
    fn drop(&mut self) {
        let mut cur = self.parent.take();
        while let Some(arc) = cur {
            let Ok(mut seg) = Arc::try_unwrap(arc) else {
                break;
            };
            cur = seg.parent.take();
        }
    }
}

/// Immutable O(1)-cloneable chain of [`BoundChange`] deltas from root to a B&B node.
#[derive(Debug, Clone, Default)]
pub(super) struct BoundChain {
    tail: Option<Arc<BoundSegment>>,
}

impl BoundChain {
    #[inline]
    pub(super) const fn empty() -> Self {
        Self { tail: None }
    }

    pub(super) fn from_vec(changes: Vec<BoundChange>) -> Self {
        Self::empty().extend_with(changes)
    }

    pub(super) fn extend_with(&self, delta: Vec<BoundChange>) -> Self {
        if delta.is_empty() {
            return self.clone();
        }
        let has_rc_fix = self.has_rc_fix() || delta.iter().any(|bc| bc.from_rc_fix);
        Self {
            tail: Some(Arc::new(BoundSegment {
                parent: self.tail.clone(),
                changes: delta.into_boxed_slice(),
                has_rc_fix,
            })),
        }
    }

    pub(super) fn push_one(&self, bc: BoundChange) -> Self {
        let has_rc_fix = self.has_rc_fix() || bc.from_rc_fix;
        Self {
            tail: Some(Arc::new(BoundSegment {
                parent: self.tail.clone(),
                changes: Box::new([bc]),
                has_rc_fix,
            })),
        }
    }

    #[inline]
    pub(super) fn has_rc_fix(&self) -> bool {
        self.tail.as_ref().is_some_and(|seg| seg.has_rc_fix)
    }

    /// Materializes all bound changes in exact root-to-leaf order into `out`.
    pub(super) fn materialize_into(&self, out: &mut Vec<BoundChange>) {
        out.clear();
        let mut segments: Vec<&[BoundChange]> = Vec::new();
        let mut cur = self.tail.as_deref();
        let mut total = 0usize;
        while let Some(seg) = cur {
            segments.push(&seg.changes);
            total += seg.changes.len();
            cur = seg.parent.as_deref();
        }
        out.reserve(total);
        for seg in segments.into_iter().rev() {
            out.extend_from_slice(seg);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bc(col: u32, is_lower: bool, bound: f64, from_rc_fix: bool) -> BoundChange {
        BoundChange {
            bound,
            col,
            is_lower,
            from_rc_fix,
        }
    }

    #[test]
    fn bound_chain_preserves_root_to_leaf_order_and_rc_flag() {
        let root = BoundChain::empty();
        assert!(!root.has_rc_fix());
        let p = root.extend_with(vec![bc(1, true, 1.0, false), bc(2, false, 0.0, true)]);
        assert!(p.has_rc_fix());
        let left = p.push_one(bc(3, false, 4.0, false));
        let right = p.push_one(bc(3, true, 5.0, false));

        let mut buf = Vec::new();
        left.materialize_into(&mut buf);
        assert_eq!(buf.len(), 3);
        assert_eq!(buf[0].col, 1);
        assert_eq!(buf[1].col, 2);
        assert_eq!(buf[2].col, 3);
        assert_eq!(buf[2].bound, 4.0);

        right.materialize_into(&mut buf);
        assert_eq!(buf.len(), 3);
        assert_eq!(buf[2].bound, 5.0);
    }

    #[test]
    fn bound_chain_drops_deep_chain_without_stack_overflow() {
        let mut chain = BoundChain::empty();
        for i in 0..50_000u32 {
            chain = chain.push_one(bc(i, true, 1.0, false));
        }
        drop(chain);
    }

    #[test]
    fn bound_change_is_16_bytes() {
        assert_eq!(std::mem::size_of::<BoundChange>(), 16);
    }
}

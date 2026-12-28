//! Persistent parent-linked bound-change chain for zero-clone Branch-and-Bound nodes.

use crate::search::types::BoundChange;
use std::sync::Arc;

#[derive(Debug)]
struct BoundSegment {
    parent: Option<Arc<Self>>,
    changes: Box<[BoundChange]>,
    total_len: u32,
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
        let total_len = self
            .len()
            .saturating_add(delta.len())
            .min(u32::MAX as usize) as u32;
        Self {
            tail: Some(Arc::new(BoundSegment {
                parent: self.tail.clone(),
                changes: delta.into_boxed_slice(),
                total_len,
                has_rc_fix,
            })),
        }
    }

    pub(super) fn push_one(&self, bc: BoundChange) -> Self {
        let has_rc_fix = self.has_rc_fix() || bc.from_rc_fix;
        let total_len = self.len().saturating_add(1).min(u32::MAX as usize) as u32;
        Self {
            tail: Some(Arc::new(BoundSegment {
                parent: self.tail.clone(),
                changes: Box::new([bc]),
                total_len,
                has_rc_fix,
            })),
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.tail.as_ref().map_or(0, |seg| seg.total_len as usize)
    }

    #[inline]
    pub(super) fn has_rc_fix(&self) -> bool {
        self.tail.as_ref().is_some_and(|seg| seg.has_rc_fix)
    }

    #[inline]
    fn tails_ptr_eq(a: Option<&Arc<BoundSegment>>, b: Option<&Arc<BoundSegment>>) -> bool {
        match (a, b) {
            (None, None) => true,
            (Some(sa), Some(sb)) => Arc::ptr_eq(sa, sb),
            _ => false,
        }
    }

    /// If `prefix` is a pointer-identical ancestor of `self`, writes ONLY the suffix
    /// bound changes added after `prefix` in ancestor-to-leaf order into `out` and
    /// returns `true`. Otherwise leaves `out` cleared and returns `false`.
    pub(super) fn materialize_suffix_since(
        &self,
        prefix: &Self,
        out: &mut Vec<BoundChange>,
    ) -> bool {
        out.clear();
        if Self::tails_ptr_eq(self.tail.as_ref(), prefix.tail.as_ref()) {
            return true;
        }
        let target_len = prefix.len();
        if self.len() < target_len {
            return false;
        }
        if let Some(seg) = self.tail.as_ref()
            && Self::tails_ptr_eq(seg.parent.as_ref(), prefix.tail.as_ref())
        {
            out.extend_from_slice(&seg.changes);
            return true;
        }
        let mut segments: Vec<&[BoundChange]> = Vec::new();
        let mut cur = self.tail.as_ref();
        while let Some(seg) = cur {
            if let Some(pref_seg) = prefix.tail.as_ref()
                && Arc::ptr_eq(seg, pref_seg)
            {
                for s in segments.into_iter().rev() {
                    out.extend_from_slice(s);
                }
                return true;
            }
            if (seg.total_len as usize) <= target_len {
                return false;
            }
            segments.push(&seg.changes);
            cur = seg.parent.as_ref();
        }
        if prefix.tail.is_none() {
            for s in segments.into_iter().rev() {
                out.extend_from_slice(s);
            }
            true
        } else {
            false
        }
    }

    /// Materializes all bound changes in exact root-to-leaf order into `out`.
    pub(super) fn materialize_into(&self, out: &mut Vec<BoundChange>) {
        out.clear();
        let total = self.len();
        if total == 0 {
            return;
        }
        out.reserve(total);
        let mut stack: [&[BoundChange]; 64] = [&[]; 64];
        let mut stack_len = 0usize;
        let mut overflow: Vec<&[BoundChange]> = Vec::new();
        let mut cur = self.tail.as_deref();
        while let Some(seg) = cur {
            if stack_len < stack.len() {
                stack[stack_len] = &seg.changes;
                stack_len += 1;
            } else {
                overflow.push(&seg.changes);
            }
            cur = seg.parent.as_deref();
        }
        for seg in overflow.into_iter().rev() {
            out.extend_from_slice(seg);
        }
        for seg in stack[..stack_len].iter().rev() {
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

    #[test]
    fn materialize_suffix_since_handles_zero_one_multi_and_mismatch() {
        let root = BoundChain::empty();
        let p = root.extend_with(vec![bc(0, true, 1.0, false), bc(1, false, 0.0, false)]);
        let c1 = p.push_one(bc(2, false, 3.0, false));
        let c2 = c1.extend_with(vec![bc(3, false, 0.0, false), bc(4, false, 0.0, false)]);
        let sibling = root.extend_with(vec![bc(0, true, 1.0, false), bc(1, false, 0.0, false)]);

        let mut buf = Vec::new();
        assert_eq!(p.len(), 2);
        assert_eq!(c1.len(), 3);
        assert_eq!(c2.len(), 5);

        assert!(p.materialize_suffix_since(&p, &mut buf));
        assert!(buf.is_empty());

        assert!(c1.materialize_suffix_since(&p, &mut buf));
        assert_eq!(buf.len(), 1);
        assert_eq!(buf[0].col, 2);

        assert!(c2.materialize_suffix_since(&p, &mut buf));
        assert_eq!(buf.len(), 3);
        assert_eq!(buf[0].col, 2);
        assert_eq!(buf[1].col, 3);
        assert_eq!(buf[2].col, 4);

        assert!(c1.materialize_suffix_since(&root, &mut buf));
        assert_eq!(buf.len(), 3);
        assert_eq!(buf[0].col, 0);
        assert_eq!(buf[2].col, 2);

        assert!(!c1.materialize_suffix_since(&sibling, &mut buf));
        assert!(buf.is_empty());
        assert!(!p.materialize_suffix_since(&c1, &mut buf));
        assert!(buf.is_empty());
    }
}

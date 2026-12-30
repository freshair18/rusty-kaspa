// TODO(UMC TESTS): Restore targeted tests for lazy updates, root growth and hole boundaries from 5072630bf.

use super::super::Arrival;
use std::cell::RefCell;
use std::collections::BTreeSet;

use super::*;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

use super::super::TestMemoryUmcTreeStore;
use super::super::UmcTreeStoreReader;

type Store = TestMemoryUmcTreeStore<u64, i64>;

/// Open a builder at a freshly allocated unanchored id.
fn begin_fresh<'a, St: UmcTreeStore<u64, i64>>(store: &'a St, k: KType, extends: Option<u64>) -> UmcTree<'a, u64, i64, St> {
    let output_version = store.force_allocate_version_id().unwrap();
    UmcTree::open(store, k, TreeVersionIds { inherited_version: extends, output_version })
}

/// Query sentinel: never a leaf value, so only the closure decides ancestry.
const QUERY: u64 = u64::MAX;

/// Ancestry closure over leaf values: the leaf is an ancestor of the query
/// iff its value is `<= p` and not one of `holes`. `p = -1` makes nothing
/// an ancestor.
fn ancestry(p: i64, holes: &[u64]) -> impl Fn(AncestryProbe<'_, u64>) -> bool {
    let holes = holes.to_vec();
    move |AncestryProbe { leaf, .. }| (*leaf as i64) <= p && !holes.contains(leaf)
}

/// Builder over a working tree of `n` leaves with values `0..n`.
fn tree_with_leaves<'a>(store: &'a Store, k: KType, n: u64) -> UmcTree<'a, u64, i64, Store> {
    let mut b = begin_fresh(store, k, None);
    for v in 0..n {
        b.append_leaf(v);
    }
    b
}

/// Randomized oracle: hole placements drawn freely inside the legal window
/// (at most K holes, each within 2K-1 of the last ancestor, including the
/// left edge and adjacent pairs) always match a brute-force scan.
#[test]
fn latest_blue_ancestor_matches_brute_force() {
    for k in 0u16..=4 {
        for seed in 0u64..24 {
            let mut rng = SmallRng::seed_from_u64(1000 * u64::from(k) + seed + 1);
            let n = rng.gen_range(0..=40u64);
            let p: i64 = if n == 0 || rng.gen_bool(0.2) { -1 } else { rng.gen_range(0..n) as i64 };
            let window_lo = (p - (2 * i64::from(k) - 1)).max(0);
            let mut holes: Vec<u64> = (window_lo..p).map(|i| i as u64).collect();
            let hole_count = rng.gen_range(0..=k as usize).min(holes.len());
            holes.shuffle(&mut rng);
            holes.truncate(hole_count);
            holes.sort_unstable();

            let store = Store::new();
            let b = tree_with_leaves(&store, k, n);
            let expected = (0..n).filter(|&i| (i as i64) <= p && !holes.contains(&i)).max();
            assert_eq!(
                b.latest_blue_ancestor(&QUERY, &ancestry(p, &holes)),
                expected,
                "k={k} seed={seed} n={n} p={p} holes={holes:?}"
            );
        }
    }
}

/// Shortcut for building one recorded arrival.
fn event(block: u64, blue: bool, work: i64) -> Arrival<u64, i64> {
    Arrival { block, blue, work }
}

/// Brute-force DAG oracle: it stores each block's full strict-ancestor set
/// and recomputes every blue score by summing the signed work of its strict
/// descendants. It shares no logic with the tree: no segment structure, no
/// hole windows, no ancestor search.
/// The oracle keeps its tables behind `RefCell` so a shared ancestry
/// closure can stay alive across later `add` calls.
#[derive(Default)]
struct DagOracle {
    past: RefCell<Vec<Vec<u64>>>,
}

impl DagOracle {
    /// Admit the next block with `parents`: its strict ancestors are each parent
    /// plus each parent's ancestors.
    fn add(&self, parents: &[u64]) {
        let mut ancestors = BTreeSet::new();
        for &parent in parents {
            ancestors.insert(parent);
            ancestors.extend(self.past.borrow()[parent as usize].iter().copied());
        }
        self.past.borrow_mut().push(ancestors.into_iter().collect());
    }

    /// Id the next admitted block will carry.
    fn next_id(&self) -> u64 {
        self.past.borrow().len() as u64
    }

    /// Whether `ancestor` is a strict ancestor of `block`.
    fn is_ancestor(&self, ancestor: u64, block: u64) -> bool {
        self.past.borrow()[block as usize].contains(&ancestor)
    }

    /// Ancestry closure for the builder: maps the leaf and arrival values
    /// through the oracle.
    fn probe(&self) -> impl Fn(AncestryProbe<'_, u64>) -> bool + '_ {
        move |AncestryProbe { leaf, block }| self.is_ancestor(*leaf, *block)
    }

    /// Blue leaves in arrival order, each scored by the signed work of its
    /// strict descendants.
    fn scores(&self, events: &[Arrival<u64, i64>]) -> Vec<LeafScore<u64, i64>> {
        events
            .iter()
            .filter(|e| e.blue)
            .map(|e| LeafScore {
                value: e.block,
                score: events
                    .iter()
                    .filter(|d| self.is_ancestor(e.block, d.block))
                    .map(|d| if d.blue { d.work } else { -d.work })
                    .sum(),
            })
            .collect()
    }

    /// Minimum blue score, or `None` while no blue has arrived.
    fn minimum(&self, events: &[Arrival<u64, i64>]) -> Option<i64> {
        self.scores(events).iter().map(|leaf| leaf.score).min()
    }

    /// K-cluster guard: `block` may turn blue when every blue, itself
    /// included, keeps at most `k` incomparable blues, two blocks being
    /// incomparable when neither is a strict ancestor of the other.
    fn may_add_blue(&self, events: &[Arrival<u64, i64>], block: u64, k: KType) -> bool {
        let blues: Vec<u64> = events.iter().filter(|e| e.blue).map(|e| e.block).chain([block]).collect();
        blues.iter().all(|&a| {
            blues.iter().filter(|&&b| b != a && !self.is_ancestor(a, b) && !self.is_ancestor(b, a)).count() <= usize::from(k)
        })
    }
}

/// Compare the whole working state against the oracle: leaf count, score
/// vector, root minimum, and qualification at several deficits. Reads must
/// not edit or buffer any record.
fn check_builder(b: &UmcTree<'_, u64, i64, Store>, oracle: &DagOracle, events: &[Arrival<u64, i64>]) {
    let expected = oracle.scores(events);
    let minimum = expected.iter().map(|leaf| leaf.score).min();
    assert_eq!(b.blue_count(), expected.len() as u64);
    let buffer_before = b.buffer.clone();
    assert_eq!(b.scores(), expected, "leaf scores diverged from direct sums");
    assert_eq!(b.minimum_score(), minimum);
    for deficit in [0, 1, 7] {
        assert_eq!(b.qualifies(deficit), minimum.is_none_or(|m| m >= -deficit), "deficit {deficit}");
    }
    assert_eq!(b.buffer, buffer_before, "reading pushed or rewrote a record");
}

/// Compare a published state against the oracle: scores, root minimum, blue
/// count, and qualification at several deficits.
fn check_published(store: &Store, k: KType, version: u64, oracle: &DagOracle, events: &[Arrival<u64, i64>]) {
    let expected = oracle.scores(events);
    let minimum = expected.iter().map(|leaf| leaf.score).min();
    assert_eq!(store.scores(k, version).unwrap(), expected, "version {version}");
    assert_eq!(store.minimum_score(k, version).unwrap(), minimum, "version {version}");
    assert_eq!(store.metadata(k, version).unwrap().map(|m| m.blue_count), Some(expected.len() as u64));
    for deficit in [0, 1, 7] {
        assert_eq!(
            store.qualifies(k, version, deficit).unwrap(),
            minimum.is_none_or(|m| m >= -deficit),
            "version {version} deficit {deficit}"
        );
    }
}

/// Apply one weighted arrival, record it, and check the working state
/// against the oracle: the returned qualification must match the oracle
/// minimum at `deficit`.
fn process_weighted(
    b: &mut UmcTree<'_, u64, i64, Store>,
    oracle: &DagOracle,
    events: &mut Vec<Arrival<u64, i64>>,
    e: Arrival<u64, i64>,
    deficit: i64,
    probe: &impl Fn(AncestryProbe<'_, u64>) -> bool,
) -> bool {
    events.push(e);
    b.apply_vote(e, probe);
    let result = b.qualifies(deficit);
    let minimum = oracle.minimum(events);
    assert_eq!(result, minimum.is_none_or(|m| m >= -deficit), "block {} answered {result} at minimum {minimum:?}", e.block);
    check_builder(b, oracle, events);
    result
}

/// Randomized batches and forks across fixed seeds and k values, with every
/// block carrying its own nonzero work: every intermediate working tree and
/// every published history matches direct descendant-work sums in scores,
/// minimum, and qualification.
#[test]
fn randomized_batches_and_forks_match_direct_scores() {
    for &k in &[0u16, 1, 3, 8] {
        for seed in 0u64..6 {
            let mut rng = SmallRng::seed_from_u64(100 * u64::from(k) + seed);
            let oracle = DagOracle::default();
            let store = Store::new();
            let mut histories: HashMap<Option<u64>, Vec<Arrival<u64, i64>>> = HashMap::from([(None, Vec::new())]);
            let mut anchor = None;
            for batch in 0..12 {
                if batch % 3 == 2 {
                    let keys: Vec<Option<u64>> = histories.keys().copied().collect();
                    anchor = keys[rng.gen_range(0..keys.len())];
                }
                let mut events = histories[&anchor].clone();
                let mut b = begin_fresh(&store, k, anchor);
                check_builder(&b, &oracle, &events);
                for _ in 0..rng.gen_range(0..=7) {
                    let block = oracle.next_id();
                    let visible: Vec<u64> = events.iter().map(|e| e.block).collect();
                    let parents: Vec<u64> = if visible.is_empty() {
                        Vec::new()
                    } else if rng.gen_bool(0.35) {
                        visible[visible.len().saturating_sub(6)..].to_vec()
                    } else {
                        let pool = &visible[visible.len().saturating_sub(8)..];
                        let count = rng.gen_range(1..=pool.len().min(3));
                        pool.choose_multiple(&mut rng, count).copied().collect()
                    };
                    oracle.add(&parents);
                    let work = rng.gen_range(1..=9i64);
                    let blue = rng.gen_bool(0.7) && oracle.may_add_blue(&events, block, k);
                    let deficit = rng.gen_range(0..=10i64);
                    process_weighted(&mut b, &oracle, &mut events, event(block, blue, work), deficit, &oracle.probe());
                }
                anchor = Some(b.publish().unwrap());
                histories.insert(anchor, events);
            }
            for (version, events) in &histories {
                if let Some(version) = version {
                    check_published(&store, k, *version, &oracle, events);
                }
            }
        }
    }
}

use std::collections::{HashMap, HashSet};

use super::*;
use kaspa_database::create_temp_db;
use kaspa_database::prelude::{CachePolicy, ConnBuilder, StoreError, VersionNamespaces};

use super::super::super::SegmentTree;
use super::super::super::records::LeafScore;
use super::super::super::records::NodeCoordinate;
use super::super::super::test_support::{AnchorInput, anchor_key, register};
use super::super::test_memory_store::TestMemoryUmcTreeStore;
use kaspa_database::prelude::DbKey;
use kaspa_database::registry::DatabaseStorePrefixes;

use kaspa_hashes::Hash;

use crate::model::stores::conflict_zone_coloring::{ColoringData, ConflictZoneColoringStore, DbConflictZoneColoringStore};

type Store = DbUmcTreeStore<u64, i64>;

fn leaf_scores(pairs: &[(u64, i64)]) -> Vec<LeafScore<u64, i64>> {
    pairs.iter().map(|&(value, score)| LeafScore { value, score }).collect()
}

/// Store over `db` whose version map (the anchor index) caches `anchors`
/// entries; each call builds its own id image over its database.
fn make_store(db: Arc<DB>, anchors: usize) -> Store {
    let map = VersionMap::new(db.clone(), VersionNamespaces::CONFLICT_ZONES, anchors);
    Store::new(db, map)
}

/// Open a builder at a freshly allocated unanchored id.
fn begin_fresh<St: UmcTreeStore<u64, i64>>(store: &St, k: KType, extends: Option<u64>) -> UmcTree<'_, u64, i64, St> {
    let output_version = store.force_allocate_version_id().unwrap();
    UmcTree::open(store, k, TreeVersionIds { inherited_version: extends, output_version })
}

/// Publish one version anchoring at `anchor` and appending the new leaves
/// `first..=last` (inherited ones are already in the anchor).
fn publish_leaves<St: UmcTreeStore<u64, i64>>(store: &St, k: KType, anchor: Option<u64>, first: u64, last: u64) -> u64 {
    let mut b = begin_fresh(store, k, anchor);
    for value in first..=last {
        b.append_leaf(value);
    }
    b.publish().unwrap()
}

#[test]
fn db_reads_match_an_exact_store() {
    let (_lt, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let store = make_store(db, 0);
    let memory = TestMemoryUmcTreeStore::<u64, i64>::new();
    let mut anchor_f = None;
    let mut anchor_m = None;
    let mut versions = Vec::new();
    for step in 0..3u64 {
        anchor_f = Some(publish_leaves(&store, 2, anchor_f, step * 2, step * 2 + 1));
        anchor_m = Some(publish_leaves(&memory, 2, anchor_m, step * 2, step * 2 + 1));
        assert_eq!(anchor_f, anchor_m, "both stores publish at the same id");
        versions.push(anchor_f.unwrap());
    }
    for coordinate in [
        NodeCoordinate { h: 0, j: 0 },
        NodeCoordinate { h: 0, j: 1 },
        NodeCoordinate { h: 0, j: 2 },
        NodeCoordinate { h: 0, j: 3 },
        NodeCoordinate { h: 0, j: 4 },
        NodeCoordinate { h: 1, j: 0 },
        NodeCoordinate { h: 1, j: 1 },
        NodeCoordinate { h: 2, j: 0 },
    ] {
        for &version in &versions {
            let node = NodeRef { version, h: coordinate.h, j: coordinate.j };
            assert_eq!(store.get_node(2, node).unwrap(), memory.get_node(2, node).unwrap(), "version {version} at {coordinate:?}");
        }
    }
    for &version in &versions {
        assert_eq!(store.metadata(2, version).unwrap(), memory.metadata(2, version).unwrap());
        assert_eq!(store.scores(2, version).unwrap(), memory.scores(2, version).unwrap());
    }
}

/// A one-leaf state of value `value`, to publish at `version`.
fn leaf_state(version: u64, value: u64) -> PublishedVersion<u64, i64> {
    let mut records = HashMap::new();
    records.insert(NodeCoordinate { h: 0, j: 0 }, NodeRecord::Leaf { minimum: 0, value });
    PublishedVersion {
        version,
        metadata: VersionMetadata { inherited_version: None, root_version: Some(version), root_height: 0, blue_count: 1 },
        records,
    }
}

/// A joined publish commits the caller's staged writes with the state, and
/// a refused one commits nothing of the batch.
#[test]
fn commit_version_with_batch_is_atomic() {
    let (_lt, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let stores = make_store(db.clone(), 0);
    let staged = DbKey::new(&[0xFE], [7u8; 3]);

    let mut batch = WriteBatch::default();
    batch.put(&staged, [1u8; 2]);
    let version = stores.force_allocate_version_id().unwrap();
    assert_eq!(stores.commit_version_with_batch(0, leaf_state(version, 3), &mut batch).unwrap(), version);
    assert_eq!(db.get(&staged).unwrap().unwrap(), [1u8; 2], "the staged write committed with the state");
    assert_eq!(stores.scores(0, version).unwrap(), leaf_scores(&[(3, 0)]));
    assert!(batch.is_empty(), "the batch was committed, not kept");

    // The same id again: refused, and this time the staged write stays undurable.
    let mut batch = WriteBatch::default();
    batch.put(&staged, [9u8; 2]);
    let error = stores.commit_version_with_batch(0, leaf_state(version, 4), &mut batch).unwrap_err();
    assert!(matches!(error, StoreError::KeyAlreadyExists(_)));
    assert_eq!(db.get(&staged).unwrap().unwrap(), [1u8; 2], "a refused publish commits nothing of the batch");
}

/// Two trees, one store, no cross-talk: separate leaf sequences, metadata
/// and latest versions per k.
#[test]
fn two_ks_one_store() {
    let (_lt, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let stores = make_store(db, 0);
    let v0 = {
        let mut b = begin_fresh(&stores, 0, None);
        b.append_leaf(10);
        b.append_leaf(11);
        b.range_add(0..2, 5);
        b.publish().unwrap()
    };
    let w0 = publish_leaves(&stores, 1, None, 20, 21);
    assert_eq!(stores.scores(0, v0).unwrap(), leaf_scores(&[(10, 5), (11, 5)]));
    assert_eq!(stores.scores(1, w0).unwrap(), leaf_scores(&[(20, 0), (21, 0)]));
    assert!(stores.metadata(0, v0).unwrap().is_some() && stores.metadata(1, w0).unwrap().is_some());
    // k1 extends its own anchor without seeing k0's leaves.
    let w1 = publish_leaves(&stores, 1, Some(w0), 22, 22);
    assert_eq!(stores.scores(1, w1).unwrap(), leaf_scores(&[(20, 0), (21, 0), (22, 0)]));
    assert_eq!(stores.scores(0, v0).unwrap(), leaf_scores(&[(10, 5), (11, 5)]));
}

/// An anchor of a different k is unknown in this k's partition.
#[test]
#[should_panic(expected = "unknown inherited version")]
fn anchor_from_other_k_rejected() {
    let (_lt, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let stores = make_store(db, 0);
    let v0 = publish_leaves(&stores, 0, None, 0, 0);
    let _ = publish_leaves(&stores, 1, Some(v0), 5, 5);
}

/// Unknown versions read as errors, never as empty state: `minimum_score`,
/// `scores` and `qualifies` answer `DataInconsistency` for an unpublished version.
#[test]
fn unknown_version_reads_error() {
    let (_lt, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let stores = make_store(db, 0);
    let v0 = publish_leaves(&stores, 0, None, 1, 1);
    let error = stores.minimum_score(0, v0 + 1).unwrap_err();
    assert!(matches!(error, StoreError::DataInconsistency(ref message) if message.contains("unknown umc version")));
    let error = stores.scores(0, v0 + 1).unwrap_err();
    assert!(matches!(error, StoreError::DataInconsistency(ref message) if message.contains("unknown umc version")));
    let error = stores.qualifies(0, v0 + 1, 0).unwrap_err();
    assert!(matches!(error, StoreError::DataInconsistency(ref message) if message.contains("unknown umc version")));
    // A published version still reads normally next to the error path.
    assert_eq!(stores.scores(0, v0).unwrap(), leaf_scores(&[(1, 0)]));
}

#[test]
fn fork_from_an_older_version_preserves_both_branches() {
    let (_lt, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let stores = make_store(db, 0);
    // v0: six leaves under a height-3 root (eleven records).
    let v0 = publish_leaves(&stores, 0, None, 0, 5);
    // v1: two more leaves plus a root-wide addition.
    let v1 = {
        let mut b = begin_fresh(&stores, 0, Some(v0));
        b.append_leaf(6);
        b.append_leaf(7);
        b.range_add(0..8, 5);
        b.publish().unwrap()
    };
    // v2: root growth to height 4, two more leaves, another root-wide addition.
    let v2 = {
        let mut b = begin_fresh(&stores, 0, Some(v1));
        b.append_leaf(8);
        b.append_leaf(9);
        b.range_add(0..10, 3);
        b.publish().unwrap()
    };
    let v0_scores = leaf_scores(&[(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0)]);
    let v1_scores = leaf_scores(&[(0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (5, 5), (6, 5), (7, 5)]);
    let v2_scores = leaf_scores(&[(0, 8), (1, 8), (2, 8), (3, 8), (4, 8), (5, 8), (6, 8), (7, 8), (8, 3), (9, 3)]);
    assert_eq!(stores.scores(0, v0).unwrap(), v0_scores);
    assert_eq!(stores.scores(0, v1).unwrap(), v1_scores);
    assert_eq!(stores.scores(0, v2).unwrap(), v2_scores);
    assert_eq!(stores.minimum_score(0, v2).unwrap(), Some(3));
    // Records at three heights, each written by its own version: the v2 growth
    // root, the subtree last rewritten by v1's inserts, and a v0 pair. Each
    // answers by its exact version and reads as absent under another.
    assert!(stores.get_node(0, NodeRef { version: v2, h: 4, j: 0 }).unwrap().is_some());
    assert!(stores.get_node(0, NodeRef { version: v1, h: 2, j: 1 }).unwrap().is_some());
    assert!(stores.get_node(0, NodeRef { version: v0, h: 1, j: 1 }).unwrap().is_some());
    assert!(stores.get_node(0, NodeRef { version: v0, h: 4, j: 0 }).unwrap().is_none());
    let v3 = {
        let mut b = begin_fresh(&stores, 0, Some(v1));
        b.append_leaf(10);
        b.range_add(0..9, 1);
        b.publish().unwrap()
    };
    let mut v3_scores = leaf_scores(&[(0, 6), (1, 6), (2, 6), (3, 6), (4, 6), (5, 6), (6, 6), (7, 6)]);
    v3_scores.extend(leaf_scores(&[(10, 1)]));
    assert_eq!(stores.scores(0, v3).unwrap(), v3_scores);
    // The sibling branch v2 is untouched by the v3 publication.
    assert_eq!(stores.scores(0, v2).unwrap(), v2_scores);
}

#[test]
fn inherited_records_match_memory_store() {
    /// Eight leaves plus a root-wide lazy addition, published from scratch.
    fn build_v0<St: UmcTreeStore<u64, i64>>(store: &St, k: KType) -> u64 {
        let mut b = begin_fresh(store, k, None);
        for value in 0..8u64 {
            b.append_leaf(value);
        }
        b.range_add(0..8, 3);
        b.publish().unwrap()
    }
    /// An append through the inherited anchor, a range addition and hole repair.
    fn build_v1<St: UmcTreeStore<u64, i64>>(store: &St, k: KType, anchor: Option<u64>) -> u64 {
        let mut b = begin_fresh(store, k, anchor);
        b.append_leaf(8);
        b.range_add(0..9, 2);
        b.correct_holes(&[0, 3], 1);
        b.publish().unwrap()
    }
    let (_lt, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let stores = make_store(db, 0);
    let oracle = TestMemoryUmcTreeStore::<u64, i64>::new();
    let v0 = build_v0(&stores, 0);
    let o0 = build_v0(&oracle, 0);
    assert_eq!(v0, o0);
    let v1 = build_v1(&stores, 0, Some(v0));
    let o1 = build_v1(&oracle, 0, Some(o0));
    assert_eq!(v1, o1);
    assert_eq!(stores.scores(0, v1).unwrap(), oracle.scores(0, o1).unwrap());
    assert_eq!(stores.minimum_score(0, v1).unwrap(), oracle.minimum_score(0, o1).unwrap());
    assert_eq!(stores.scores(0, v0).unwrap(), oracle.scores(0, o0).unwrap());
    let metadata = stores.metadata(0, v1).unwrap().unwrap();
    let oracle_metadata = oracle.metadata(0, o1).unwrap().unwrap();
    assert_eq!((metadata.blue_count, metadata.root_height), (oracle_metadata.blue_count, oracle_metadata.root_height));
    assert!(stores.metadata(0, v1).unwrap().is_some());
}

#[test]
fn interleaved_publications_isolate_k() {
    let (_lt, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let stores = make_store(db, 0);
    // Publish k1 first.
    let w0 = {
        let mut b = begin_fresh(&stores, 1, None);
        b.append_leaf(20);
        b.append_leaf(21);
        b.range_add(0..2, 4);
        b.publish().unwrap()
    };
    // Publish six versions at k0 before extending k1.
    let mut anchor = None;
    let mut hot_last = None;
    for step in 0..6u64 {
        let version = {
            let mut b = begin_fresh(&stores, 0, anchor);
            b.append_leaf(100 + step);
            b.range_add(0..1 + step, 1);
            b.publish().unwrap()
        };
        anchor = Some(version);
        hot_last = Some(version);
    }
    assert_eq!(stores.scores(1, w0).unwrap(), leaf_scores(&[(20, 4), (21, 4)]));
    assert_eq!(stores.minimum_score(1, w0).unwrap(), Some(4));
    assert!(stores.get_node(1, NodeRef { version: w0, h: 0, j: 0 }).unwrap().is_some(), "k1's leaf reads back");
    // k1 continues from its own anchor; k0 is unaffected.
    let w1 = publish_leaves(&stores, 1, Some(w0), 22, 22);
    assert_eq!(stores.scores(1, w1).unwrap(), leaf_scores(&[(20, 4), (21, 4), (22, 0)]));
    assert_eq!(stores.scores(1, w0).unwrap(), leaf_scores(&[(20, 4), (21, 4)]));
    assert!(stores.metadata(1, w1).unwrap().is_some(), "k1's extended state reads back");
    assert!(hot_last.is_some_and(|v| stores.metadata(0, v).unwrap().is_some()), "k0's newest state reads back");
    assert_eq!(
        stores.scores(0, hot_last.unwrap()).unwrap(),
        leaf_scores(&[(100, 6), (101, 5), (102, 4), (103, 3), (104, 2), (105, 1)])
    );
}

/// Deterministic randomized op sequences (append, range addition, hole
/// repair, anchor-chained publishes, each cycle pre-registering its anchor
/// key and publishing under it) through a database store must match an
/// unbounded memory oracle exactly after every publish, and every key
/// must keep resolving through anchor-cache evictions and database
/// fallbacks alike.
#[test]
fn randomized_ops_match_unbounded_oracle() {
    /// Xorshift64 state; a fixed seed keeps failures reproducible.
    struct Rng(u64);
    impl Rng {
        /// Next raw u64.
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        /// Uniform value in 0..n (n must be positive).
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }
    let (_lt, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let stores = make_store(db, 4);
    let oracle = TestMemoryUmcTreeStore::<u64, i64>::new();
    let mut rng = Rng(0x5EED_CAFE_F00D_1234);
    let mut anchor = None;
    let mut next_value = 0u64;
    let mut registered = Vec::new();
    for cycle in 0..60 {
        let key = anchor_key(AnchorInput { root: 1, pov: cycle, k: 2 });
        let output_version = stores.register_version(key.clone()).unwrap();
        let oracle_output_version = oracle.register_version(key.clone()).unwrap();
        assert_eq!(output_version, oracle_output_version, "both stores registered the same id");
        let (version, oracle_version) = {
            let mut b = stores.open_tree(2, TreeVersionIds { inherited_version: anchor, output_version });
            let mut oracle_builder =
                oracle.open_tree(2, TreeVersionIds { inherited_version: anchor, output_version: oracle_output_version });
            for _op in 0..(1 + rng.below(6)) {
                let leaves = b.blue_count();
                match rng.below(4) {
                    0 | 3 => {
                        b.append_leaf(next_value);
                        oracle_builder.append_leaf(next_value);
                        next_value += 1;
                    }
                    1 if leaves > 0 => {
                        let a = rng.below(leaves + 1);
                        let span = rng.below(leaves + 1 - a);
                        let delta = (rng.below(11) as i64) - 5;
                        b.range_add(a..a + span, delta);
                        oracle_builder.range_add(a..a + span, delta);
                    }
                    2 if leaves > 0 => {
                        let count = rng.below(4);
                        let mut holes: Vec<u64> = (0..count).map(|_| rng.below(leaves)).collect();
                        holes.sort_unstable();
                        holes.dedup();
                        let delta = (rng.below(7) as i64) - 3;
                        b.correct_holes(&holes, delta);
                        oracle_builder.correct_holes(&holes, delta);
                    }
                    _ => {}
                }
            }
            (b.publish().unwrap(), oracle_builder.publish().unwrap())
        };
        assert_eq!(version, oracle_version);
        anchor = Some(version);
        assert_eq!(stores.registered_version_id(&key).unwrap(), Some(version), "store registered version {version}");
        assert_eq!(oracle.registered_version_id(&key).unwrap(), Some(version), "oracle registered version {version}");
        registered.push((key, version));
        assert_eq!(stores.scores(2, version).unwrap(), oracle.scores(2, oracle_version).unwrap(), "scores after version {version}");
        assert_eq!(
            stores.minimum_score(2, version).unwrap(),
            oracle.minimum_score(2, oracle_version).unwrap(),
            "minimum after version {version}"
        );
        let metadata = stores.metadata(2, version).unwrap().unwrap();
        let oracle_metadata = oracle.metadata(2, oracle_version).unwrap().unwrap();
        assert_eq!(
            (metadata.blue_count, metadata.root_height, metadata.root_version),
            (oracle_metadata.blue_count, oracle_metadata.root_height, oracle_metadata.root_version),
            "metadata after version {version}"
        );
    }
    for (cycle, (key, version)) in registered.iter().enumerate() {
        assert_eq!(stores.registered_version_id(key).unwrap(), Some(*version), "store anchor of cycle {cycle}");
        assert_eq!(oracle.registered_version_id(key).unwrap(), Some(*version), "oracle anchor of cycle {cycle}");
    }
}

/// A tiny anchor capacity makes the version map cache evict an entry. Every key
/// still resolves, the evicted one from the DB and back into the cache, a
/// builder opened on a registered state continues it, and registering a key
/// that is not cached is rejected by the stored entry, with nothing written.
#[test]
fn anchor_cache_write_through_then_db_fallback() {
    let (_lt, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let stores = make_store(db, 2);
    let keys = [
        anchor_key(AnchorInput { root: 1, pov: 1, k: 0 }),
        anchor_key(AnchorInput { root: 1, pov: 2, k: 0 }),
        anchor_key(AnchorInput { root: 1, pov: 3, k: 0 }),
    ];
    let mut versions = Vec::new();
    for key in &keys {
        versions.push(register(&stores, 0, key.clone()).unwrap());
    }
    assert_eq!(
        keys.iter().filter(|key| stores.version_map.is_cached(key)).count(),
        2,
        "published anchors enter the cache, which never exceeds its capacity"
    );
    for (key, &version) in keys.iter().zip(&versions) {
        assert_eq!(stores.registered_version_id(key).unwrap(), Some(version));
    }
    let (evicted, &evicted_version) = keys.iter().zip(&versions).find(|(key, _)| !stores.version_map.is_cached(key)).unwrap();
    assert_eq!(stores.registered_version_id(evicted).unwrap(), Some(evicted_version), "served by the DB");
    assert!(stores.version_map.is_cached(evicted), "a read refills the cache");

    let resumed = stores.registered_version_id(&keys[0]).unwrap().unwrap();
    let continued = publish_leaves(&stores, 0, Some(resumed), 10, 10);
    assert_eq!(stores.scores(0, continued).unwrap(), leaf_scores(&[(0, 0), (10, 0)]));

    let (uncached, &uncached_version) = keys.iter().zip(&versions).find(|(key, _)| !stores.version_map.is_cached(key)).unwrap();
    let error = register(&stores, 0, uncached.clone()).unwrap_err();
    assert!(matches!(error, StoreError::KeyAlreadyExists(_)));
    assert_eq!(stores.registered_version_id(uncached).unwrap(), Some(uncached_version));
    assert!(stores.metadata(0, continued).unwrap().is_some(), "a rejected publish exposes no version");
}

/// Anchors published through a store survive its restart: a fresh store
/// over the same database resolves the key and continues the registered
/// state exactly like an in-memory oracle.
#[test]
fn anchors_survive_restart() {
    /// Publish, in partition 2, state `version` extended by one leaf of value `3`
    /// and a range addition of `1` over both leaves; returns the new version.
    fn extend(store: &impl UmcTreeStore<u64, i64>, version: u64) -> u64 {
        let mut b = begin_fresh(store, 2, Some(version));
        b.append_leaf(3);
        b.range_add(0..1, 1);
        b.publish().unwrap()
    }
    let (lt, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let key = anchor_key(AnchorInput { root: 7, pov: 9, k: 2 });
    let oracle = TestMemoryUmcTreeStore::<u64, i64>::new();
    let first = make_store(db.clone(), 1);
    let published = register(&first, 2, key.clone()).unwrap();
    let oracle_published = register(&oracle, 2, key.clone()).unwrap();
    assert_eq!(published, oracle_published);
    drop(first);

    let restarted = make_store(db, 1);
    assert_eq!(restarted.registered_version_id(&key).unwrap(), Some(published));
    let extended = extend(&restarted, published);
    let oracle_extended = extend(&oracle, oracle_published);
    assert_eq!(restarted.scores(2, extended).unwrap(), oracle.scores(2, oracle_extended).unwrap());
    drop(restarted);
    drop(lt);
}

/// A registered-but-never-published id is durable on its own: a fresh
/// store over the same database resolves it, and later reservations
/// continue past it.
#[test]
fn registration_survives_restart_without_publish() {
    let (lt, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let registered = anchor_key(AnchorInput { root: 7, pov: 8, k: 2 });
    let unpublished = anchor_key(AnchorInput { root: 7, pov: 9, k: 2 });
    let id = make_store(db.clone(), 1).register_version(registered.clone()).unwrap();
    let next = make_store(db.clone(), 1).register_version(unpublished.clone()).unwrap();
    assert_eq!(next, id + 1, "reservations continue past the unpublished one");

    let fresh = make_store(db, 0);
    assert_eq!(fresh.registered_version_id(&registered).unwrap(), Some(id));
    assert_eq!(fresh.registered_version_id(&unpublished).unwrap(), Some(next));
    let error = fresh.minimum_score(2, id).unwrap_err();
    assert!(
        matches!(error, StoreError::DataInconsistency(ref message) if message.contains("unknown umc version")),
        "the registered id has no published state: {error:?}"
    );
    drop(fresh);
    drop(lt);
}

#[test]
fn late_publish_of_an_older_id_reads_from_the_database() {
    let (_lt, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let stores = make_store(db, 4);
    let older = anchor_key(AnchorInput { root: 1, pov: 1, k: 0 });
    let middle = anchor_key(AnchorInput { root: 1, pov: 2, k: 0 });
    let newer = anchor_key(AnchorInput { root: 1, pov: 9, k: 0 });
    let old_id = stores.register_version(older.clone()).unwrap();
    let mid_id = stores.register_version(middle).unwrap();
    let new_id = stores.register_version(newer).unwrap();
    assert!(old_id < mid_id && mid_id < new_id);

    let publish_leaf = |output_version: u64, leaf: u64| {
        let mut b = stores.open_tree(0, TreeVersionIds { inherited_version: None, output_version });
        b.append_leaf(leaf);
        b.publish().unwrap()
    };
    assert_eq!(publish_leaf(new_id, 30), new_id);
    assert_eq!(publish_leaf(mid_id, 20), mid_id);
    assert_eq!(publish_leaf(old_id, 10), old_id);

    assert_eq!(stores.registered_version_id(&older).unwrap(), Some(old_id));
    assert_eq!(stores.scores(0, old_id).unwrap(), leaf_scores(&[(10, 0)]));
    assert_eq!(stores.minimum_score(0, old_id).unwrap(), Some(0));
    assert_eq!(stores.scores(0, new_id).unwrap(), leaf_scores(&[(30, 0)]));
}

/// Number of raw database keys starting with `prefix`.
fn count_prefixed(db: &Arc<DB>, prefix: &[u8]) -> usize {
    let mut iter = db.raw_iterator();
    iter.seek(prefix);
    let mut count = 0;
    while iter.valid() {
        let Some(key) = iter.key() else { break };
        if !key.starts_with(prefix) {
            break;
        }
        count += 1;
        iter.next();
    }
    count
}

/// One published state's full read answer: leaf scores, root minimum and
/// qualification at a fixed deficit.
type StateSnapshot = (Vec<LeafScore<u64, i64>>, Option<i64>, bool);

fn read_state(tree: &Store, k: KType, id: u64) -> StateSnapshot {
    (tree.scores(k, id).unwrap(), tree.minimum_score(k, id).unwrap(), tree.qualifies(k, id, 0).unwrap())
}

/// The whole-root prune reclaims every namespace a conflict touched: one
/// batch carries the rooted delete and the tree reclaim, one commit makes
/// them durable, then the caches are forgotten. Afterwards the coloring and registration
/// namespaces hold the survivor root's entries only, the pruned ids keep
/// no markers and no tree keys, the survivor's states answer exactly as
/// before the prune, no cache serves a pruned record again, and a
/// re-registered key takes a fresh id whose state reads back clean.
#[test]
fn pruned_conflict_reclaims_every_namespace() {
    let (_lt, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let version_map = VersionMap::new(db.clone(), VersionNamespaces::CONFLICT_ZONES, 4);
    let coloring = Arc::new(DbConflictZoneColoringStore::new(db.clone(), CachePolicy::Count(16), version_map.clone()));
    let tree = Arc::new(Store::new(db.clone(), version_map));
    let k = 2;
    // Register `key`'s coloring and publish a chained state under the id
    // the registration allocated, exactly as a committed insert does.
    let register_state = |key: ConflictZoneColoringKey, extends: Option<u64>, first: u64, last: u64| -> u64 {
        let version = coloring.allocate_version().unwrap();
        let data = Arc::new(ColoringData::new_with_selected_anchor(key.pov_hash, k));
        coloring.insert(key.clone(), data, version).unwrap();
        let mut b = tree.open_tree(k, TreeVersionIds { inherited_version: extends, output_version: version });
        for value in first..=last {
            b.append_leaf(value);
        }
        b.publish().unwrap()
    };

    // Root a carries three chained states, root b (same k) two. Every
    // publish takes the next id, so the roots have disjoint version IDs.
    let keys_a = [
        anchor_key(AnchorInput { root: 0xAAAA, pov: 1, k }),
        anchor_key(AnchorInput { root: 0xAAAA, pov: 2, k }),
        anchor_key(AnchorInput { root: 0xAAAA, pov: 3, k }),
    ];
    let keys_b = [anchor_key(AnchorInput { root: 0xBBBB, pov: 4, k }), anchor_key(AnchorInput { root: 0xBBBB, pov: 5, k })];
    let s1 = register_state(keys_a[0].clone(), None, 1, 2);
    let s2 = register_state(keys_a[1].clone(), Some(s1), 3, 4);
    let s3 = register_state(keys_a[2].clone(), Some(s2), 5, 6);
    let x1 = register_state(keys_b[0].clone(), None, 10, 11);
    let x2 = register_state(keys_b[1].clone(), Some(x1), 12, 13);

    // Check the registrations, node records and metadata before pruning.
    for id in [s1, s2, s3, x1, x2] {
        assert!(!tree.scores(k, id).unwrap().is_empty());
        assert!(tree.metadata(k, id).unwrap().is_some());
    }
    for key in keys_a.iter().chain(&keys_b) {
        assert!(tree.registered_version_id(key).unwrap().is_some());
    }
    assert!(tree.get_node(k, NodeRef { version: s3, h: 0, j: 4 }).unwrap().is_some(), "a leaf record only root a's latest state has");
    let survivor_before: Vec<StateSnapshot> = [x1, x2].iter().map(|&id| read_state(&tree, k, id)).collect();

    // One batch, one commit, then the caches are forgotten.
    let mut batch = WriteBatch::default();
    let registrations = coloring.delete_rooted_range(&mut batch, Hash::from_u64_word(0xAAAA)).unwrap();
    tree.stage_version_deletes(&mut batch, &registrations).unwrap();
    db.write(batch).unwrap();
    coloring.forget_rooted(&registrations);

    let dead: HashSet<u64> = [s1, s2, s3].into();
    assert_eq!(
        registrations.iter().map(|registration| registration.version).collect::<HashSet<_>>(),
        dead,
        "every root a registration is pruned at its id"
    );

    // The coloring and registration namespaces hold root b's entries only.
    assert_eq!(count_prefixed(&db, &[u8::from(DatabaseStorePrefixes::DagKnight)]), keys_b.len(), "namespace 80");
    assert_eq!(count_prefixed(&db, &[u8::from(DatabaseStorePrefixes::DagKnightConflictZoneVersions)]), keys_b.len(), "namespace 85");

    // The pruned ids keep no markers; root b's keep theirs.
    let marker_of = |id: u64| {
        let mut marker = vec![u8::from(DatabaseStorePrefixes::DagKnightConflictZoneCounter)];
        marker.extend_from_slice(&id.to_be_bytes());
        marker
    };
    for id in [s1, s2, s3] {
        assert_eq!(db.get(marker_of(id)).unwrap(), None, "marker of pruned id {id}");
    }
    for id in [x1, x2] {
        assert!(db.get(marker_of(id)).unwrap().is_some_and(|value| value.is_empty()), "marker of surviving id {id}");
    }

    // No tree key of a pruned id remains: node and metadata keys both carry
    // the version right after the prefix byte, so each namespace decodes
    // to exactly root b's published ids.
    let alive: HashSet<u64> = [x1, x2].into();
    for prefix in [DatabaseStorePrefixes::DagKnightUmcNodes, DatabaseStorePrefixes::DagKnightUmcVersions] {
        let prefix = u8::from(prefix);
        let mut seen = HashSet::new();
        let mut iter = db.raw_iterator();
        iter.seek([prefix]);
        while iter.valid() {
            let Some(key) = iter.key() else { break };
            if !key.starts_with(&[prefix]) {
                break;
            }
            seen.insert(u64::from_be_bytes(key[1..9].try_into().unwrap()));
            iter.next();
        }
        iter.status().unwrap();
        assert_eq!(seen, alive, "namespace {prefix} holds exactly root b's published ids");
    }

    // Root b's states answer exactly as before the prune.
    for (i, &id) in [x1, x2].iter().enumerate() {
        assert_eq!(&read_state(&tree, k, id), &survivor_before[i], "state of surviving id {id}");
    }

    // No pruned key or record is served again.
    for key in &keys_a {
        assert_eq!(tree.registered_version_id(key).unwrap(), None, "a pruned key resolves to nothing");
    }
    for (key, id) in keys_b.iter().zip([x1, x2]) {
        assert_eq!(tree.registered_version_id(key).unwrap(), Some(id), "a surviving key still resolves");
    }
    assert_eq!(tree.get_node(k, NodeRef { version: s3, h: 0, j: 4 }).unwrap(), None, "root a's own coordinate serves nothing");
    assert!(tree.get_node(k, NodeRef { version: x1, h: 0, j: 0 }).unwrap().is_some(), "the survivor's leaf answers");

    // A re-registration takes a fresh id, and a state published there
    // reads back clean.
    let fresh = tree.register_version(keys_a[0].clone()).unwrap();
    assert!(fresh > x2, "the re-registration takes a new id");
    let mut b = tree.open_tree(k, TreeVersionIds { inherited_version: None, output_version: fresh });
    b.append_leaf(21);
    b.append_leaf(22);
    assert_eq!(b.publish().unwrap(), fresh);
    assert_eq!(tree.scores(k, fresh).unwrap(), leaf_scores(&[(21, 0), (22, 0)]));
    assert_eq!(tree.minimum_score(k, fresh).unwrap(), Some(0));
}

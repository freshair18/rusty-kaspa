// TODO(UMC TESTS): Restore cross-k isolation, restart, malformed record and atomic batch tests from 5072630bf.

use std::collections::HashSet;

use super::*;
use kaspa_database::create_temp_db;
use kaspa_database::prelude::{CachePolicy, ConnBuilder, VersionNamespaces};

use super::super::super::SegmentTree;
use super::super::super::records::LeafScore;
use super::super::super::test_support::{AnchorInput, anchor_key};
use super::super::test_memory_store::TestMemoryUmcTreeStore;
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

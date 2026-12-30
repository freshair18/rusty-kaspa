// TODO(UMC TESTS): Restore shared counter, marker and prefix pruning tests from 5072630bf.

use rocksdb::WriteBatch;

use super::{VersionMap, VersionNamespaces};
use crate::prelude::{BatchDbWriter, ConnBuilder, DB};
use crate::{create_temp_db, registry::DatabaseStorePrefixes};

/// Test key type: eight bytes, the big-endian image of a `u64`.
type Key = [u8; 8];

/// Eight-byte key of `n`.
fn key(n: u8) -> Key {
    (n as u64).to_be_bytes()
}

/// Eight-byte key `hi << 56 | lo`: keys of different `hi` differ in their
/// first byte, so a one-byte prefix selects a whole `hi` family.
fn prefixed(hi: u8, lo: u8) -> Key {
    ((u64::from(hi) << 56) | u64::from(lo)).to_be_bytes()
}

/// Commit `batch`.
fn commit(db: &DB, batch: WriteBatch) {
    db.write(batch).unwrap();
}

/// Register `key` the way a store inserts on its own: reserve an id, commit
/// the entry and its marker as one batch, then fill the cache. Returns the id.
fn register(db: &DB, map: &VersionMap<Key>, key: &Key) -> u64 {
    let version = map.reserve().unwrap();
    let mut batch = WriteBatch::default();
    map.stage_registration(&mut BatchDbWriter::new(&mut batch), key, version).unwrap();
    commit(db, batch);
    map.write_through(key, version);
    version
}

/// Raw id-marker key `counter | id (u64 BE)`.
fn marker(id: u64) -> Vec<u8> {
    let mut raw = vec![u8::from(DatabaseStorePrefixes::DagKnightConflictZoneCounter)];
    raw.extend_from_slice(&id.to_be_bytes());
    raw
}

/// `stage_registration` rides the caller's batch for a given id: the entry and
/// its marker become durable with that batch's commit, and nothing is
/// cached by the map.
#[test]
fn stage_registration_rides_the_callers_batch() {
    let (_lt, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let map = VersionMap::new(db.clone(), VersionNamespaces::CONFLICT_ZONES, 4);
    let mut batch = WriteBatch::default();
    map.stage_registration(&mut BatchDbWriter::new(&mut batch), &key(1), 0).unwrap();
    assert_eq!(map.get(&key(1)).unwrap(), None, "nothing is visible before the batch commits");
    assert_eq!(db.get(marker(0)).unwrap(), None);
    assert!(!map.is_cached(&key(1)), "the map caches nothing on its own");

    commit(&db, batch);
    assert_eq!(map.get(&key(1)).unwrap(), Some(0), "a read serves the committed entry");
    assert!(map.is_cached(&key(1)), "the answering read refills the cache");
    assert!(db.get(marker(0)).unwrap().is_some(), "the marker committed with the batch");
}

/// A committed prune survives a restart: a fresh map resolves a survivor,
/// answers `None` for the pruned key, and resumes one past the largest
/// surviving marker.
#[test]
fn stage_prefix_prune_survives_restart() {
    let (_lt, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
    {
        let map = VersionMap::new(db.clone(), VersionNamespaces::CONFLICT_ZONES, 4);
        assert_eq!(register(&db, &map, &prefixed(0x01, 0x01)), 0);
        assert_eq!(register(&db, &map, &prefixed(0x02, 0x01)), 1);
        assert_eq!(register(&db, &map, &prefixed(0x02, 0x02)), 2);
        let mut batch = WriteBatch::default();
        map.stage_prefix_prune(&mut BatchDbWriter::new(&mut batch), &[0x01]).unwrap();
        db.write(batch).unwrap();
    }

    let reopened = VersionMap::new(db.clone(), VersionNamespaces::CONFLICT_ZONES, 4);
    assert_eq!(reopened.get(&prefixed(0x01, 0x01)).unwrap(), None, "a pruned key resolves to nothing");
    assert_eq!(reopened.get(&prefixed(0x02, 0x01)).unwrap(), Some(1), "a survivor still resolves");
    assert_eq!(register(&db, &reopened, &prefixed(0x03, 0x01)), 3, "the next id is one past the largest surviving marker");
}

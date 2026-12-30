//! Conflict zone coloring store: per-block k-coloring data of a
//! conflict zone, keyed by (conflict genesis, k, pov, free search).
//! Inserting a conflict registers the version id its evaluator allocated
//! and passed down, which the UMC tree later publishes under.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::{fmt, sync::Arc};

use kaspa_consensus_core::{BlueWorkType, KType, blockhash::BlockHashes};
use kaspa_database::prelude::{BatchDbWriter, CachePolicy, CachedDbAccess, DB, VersionMap};
use kaspa_database::{
    prelude::{DbKey, StoreError},
    registry::DatabaseStorePrefixes,
};
use kaspa_hashes::Hash;
use kaspa_utils::mem_size::MemSizeEstimator;
use rocksdb::WriteBatch;
use serde::{Deserialize, Serialize};

/// The per-block POV coloring
#[derive(Clone, Serialize, Deserialize, Default, Debug)]
pub struct ColoringData {
    /// The size of this block's blue set `|Blues_k(x)|`, including x itself; the conflict
    /// genesis records 1.
    pub blue_score: u64,
    /// The inclusive color work `W_k(x)`: the total individual work of x's blue set
    /// `Blues_k(x)`, including `w(x)`; the conflict genesis records `w(root)`. Matches the
    /// reference record's `score` — deliberately NOT the strict-past convention of
    /// `GhostdagData.blue_work`.
    pub blue_work: BlueWorkType,
    pub selected_anchor: Hash,
    /// All blue blocks: the core (anchor + diamond packet).
    pub blues: BlockHashes,
    pub reds: BlockHashes,
    /// The historical max work `H(x)`: the largest individual block work in this block's inclusive
    /// past within the conflict context. Maintained per block so the guaranteed packet-work bound
    /// `Δ = q · max H(p)` is a cheap lookup rather than a past scan.
    pub historical_max_work: BlueWorkType,
}

impl ColoringData {
    pub fn new(
        blue_score: u64,
        blue_work: BlueWorkType,
        selected_anchor: Hash,
        blues: BlockHashes,
        reds: BlockHashes,
        historical_max_work: BlueWorkType,
    ) -> Self {
        Self { blue_score, blue_work, selected_anchor, blues, reds, historical_max_work }
    }

    pub fn new_with_selected_anchor(selected_anchor: Hash, k: KType) -> Self {
        let mut blues: Vec<Hash> = Vec::with_capacity((k + 1) as usize);
        blues.push(selected_anchor);

        Self {
            blue_score: Default::default(),
            blue_work: Default::default(),
            selected_anchor,
            blues: BlockHashes::new(blues),
            reds: Default::default(),
            historical_max_work: Default::default(),
        }
    }
}

impl MemSizeEstimator for ColoringData {
    fn estimate_mem_bytes(&self) -> usize {
        let mut bytes = size_of::<Self>();
        bytes += (self.blues.len() + self.reds.len()) * size_of::<Hash>();
        bytes
    }
}

pub struct MemoryConflictZoneColoringStore {
    /// Coloring data of each inserted key.
    coloring_map: RefCell<HashMap<ConflictZoneColoringKey, Arc<ColoringData>>>,
    /// Registered version id of each inserted conflict, mirroring the DB map.
    versions: RefCell<HashMap<ConflictZoneColoringKey, u64>>,
    /// Next version id this store hands out.
    next_version_id: Cell<u64>,
}

impl MemoryConflictZoneColoringStore {
    /// Every record that the store holds.
    #[cfg(test)]
    pub fn probe_entries(&self) -> Vec<(ConflictZoneColoringKey, Arc<ColoringData>)> {
        self.coloring_map.borrow().iter().map(|(k, v)| (k.clone(), v.clone())).collect()
    }
}

pub trait ConflictZoneColoringStoreReader {
    fn get_selected_anchor(&self, key: ConflictZoneColoringKey) -> Result<Hash, StoreError>;
    fn get_data(&self, key: ConflictZoneColoringKey) -> Result<Arc<ColoringData>, StoreError>;
    fn has(&self, key: ConflictZoneColoringKey) -> Result<bool, StoreError>;
}

#[derive(Clone, Debug)]
pub struct ConflictZoneColoringKey {
    pub pov_hash: Hash,
    pub root_hash: Hash,
    pub k: KType,
    pub free_search: bool,
    // Precomputed bytes in order: root_hash || k(u16 BE) || pov_hash || free_search
    bytes: [u8; kaspa_hashes::HASH_SIZE * 2 + 3],
}

impl ConflictZoneColoringKey {
    pub fn new(root_hash: Hash, pov_hash: Hash, k: KType, free_search: bool) -> Self {
        // Layout must match DB-level expectations where `k` is encoded as a u16
        // (two bytes). Allocate enough space: root_hash + k(2) + pov_hash + free_search(1).
        let mut bytes = [0u8; kaspa_hashes::HASH_SIZE * 2 + 3];
        let hash_size = kaspa_hashes::HASH_SIZE;
        bytes[..hash_size].copy_from_slice(root_hash.as_ref());

        // Encode k as big-endian u16 to match other code paths that construct
        // DB keys using two bytes for k.
        let k_be = k.to_be_bytes();
        bytes[hash_size] = k_be[0];
        bytes[hash_size + 1] = k_be[1];

        bytes[(hash_size + 2)..(hash_size + 2 + hash_size)].copy_from_slice(pov_hash.as_ref());
        bytes[(2 * hash_size) + 2] = if free_search { 1 } else { 0 };

        Self { pov_hash, root_hash, k, free_search, bytes }
    }
}

impl fmt::Display for ConflictZoneColoringKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.bytes)
    }
}

impl AsRef<[u8]> for ConflictZoneColoringKey {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl Eq for ConflictZoneColoringKey {}

impl std::hash::Hash for ConflictZoneColoringKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // Hash based on the logical key fields
        self.root_hash.hash(state);
        self.k.hash(state);
        self.pov_hash.hash(state);
        self.free_search.hash(state);
    }
}

impl PartialEq for ConflictZoneColoringKey {
    fn eq(&self, other: &Self) -> bool {
        self.pov_hash == other.pov_hash
            && self.k == other.k
            && self.root_hash == other.root_hash
            && self.free_search == other.free_search
    }
}

/// One registration removed by a rooted prune: the key it was registered
/// under and the version id it held.
#[derive(Clone, Debug)]
pub struct PrunedRegistration {
    /// The removed registration's key.
    pub key: ConflictZoneColoringKey,
    /// Version id the key was registered at.
    pub version: u64,
}

/// Reconstruct the key a raw version-map entry key holds; `None` when the
/// slice is not this key type's layout. A wrong-length slice is unreachable
/// from the map's own writes.
fn parse_registration_key(bytes: &[u8]) -> Option<ConflictZoneColoringKey> {
    if bytes.len() != kaspa_hashes::HASH_SIZE * 2 + 3 {
        return None;
    }
    let root = Hash::from_slice(&bytes[0..kaspa_hashes::HASH_SIZE]);
    let k = u16::from_be_bytes([bytes[kaspa_hashes::HASH_SIZE], bytes[kaspa_hashes::HASH_SIZE + 1]]);
    let pov = Hash::from_slice(&bytes[kaspa_hashes::HASH_SIZE + 2..2 * kaspa_hashes::HASH_SIZE + 2]);
    let free_search = bytes[2 * kaspa_hashes::HASH_SIZE + 2] == 1;
    Some(ConflictZoneColoringKey::new(root, pov, k, free_search))
}

pub trait ConflictZoneColoringStore {
    /// Reserve the next version id for a conflict about to be inserted. The
    /// id becomes durable with the batch that registers it; a reserved id
    /// whose batch never commits is handed out again after a restart.
    fn allocate_version(&self) -> Result<u64, StoreError>;

    /// Add the coloring data of `key`, registered at the caller-supplied
    /// `version` (from `allocate_version`), to `batch`: the coloring entry and
    /// the registration commit together. A key that already has data is
    /// `KeyAlreadyExists`. Nothing is durable until [`Self::commit`] takes the
    /// batch.
    fn insert_into(
        &self,
        batch: &mut WriteBatch,
        key: ConflictZoneColoringKey,
        data: Arc<ColoringData>,
        version: u64,
    ) -> Result<(), StoreError>;

    /// Make a batch durable, with everything `insert_into` added to it.
    fn commit(&self, batch: WriteBatch) -> Result<(), StoreError>;

    /// Insert the coloring data of `key` in a batch of its own: `insert_into`
    /// followed by `commit`.
    fn insert(&self, key: ConflictZoneColoringKey, data: Arc<ColoringData>, version: u64) -> Result<(), StoreError> {
        let mut batch = WriteBatch::default();
        self.insert_into(&mut batch, key, data, version)?;
        self.commit(batch)
    }

    fn delete(&self, key: ConflictZoneColoringKey) -> Result<(), StoreError>;
    /// Delete every coloring entry and version registration rooted at
    /// `hash` into `batch` and return the removed registrations; nothing
    /// becomes durable until the batch commits.
    fn delete_rooted_range(&self, batch: &mut WriteBatch, hash: Hash) -> Result<Vec<PrunedRegistration>, StoreError>;
}

impl MemoryConflictZoneColoringStore {
    pub fn new(coloring_map: RefCell<HashMap<ConflictZoneColoringKey, Arc<ColoringData>>>) -> Self {
        Self { coloring_map, versions: RefCell::new(HashMap::new()), next_version_id: Cell::new(0) }
    }

    /// Version id registered for `key`; `None` when it was never inserted.
    /// Test introspection: production reads registrations through the version
    /// map, never directly.
    #[cfg(test)]
    pub fn registered_version(&self, key: &ConflictZoneColoringKey) -> Option<u64> {
        self.versions.borrow().get(key).copied()
    }
}

impl ConflictZoneColoringStoreReader for MemoryConflictZoneColoringStore {
    fn get_selected_anchor(&self, key: ConflictZoneColoringKey) -> Result<Hash, StoreError> {
        Ok(self.get_data(key)?.selected_anchor)
    }

    fn get_data(&self, key: ConflictZoneColoringKey) -> Result<Arc<ColoringData>, StoreError> {
        if let Some(pov_block_coloring) = self.coloring_map.borrow().get(&key) {
            Ok(pov_block_coloring.clone())
        } else {
            Err(StoreError::KeyNotFound(DbKey::new(DatabaseStorePrefixes::DagKnight.as_ref(), key)))
        }
    }

    fn has(&self, key: ConflictZoneColoringKey) -> Result<bool, StoreError> {
        Ok(self.coloring_map.borrow().contains_key(&key))
    }
}

impl ConflictZoneColoringStore for MemoryConflictZoneColoringStore {
    fn allocate_version(&self) -> Result<u64, StoreError> {
        let version = self.next_version_id.get();
        self.next_version_id.set(version + 1);
        Ok(version)
    }

    fn insert_into(
        &self,
        _batch: &mut WriteBatch,
        key: ConflictZoneColoringKey,
        data: Arc<ColoringData>,
        version: u64,
    ) -> Result<(), StoreError> {
        if self.coloring_map.borrow().contains_key(&key) {
            return Err(StoreError::KeyAlreadyExists(key.to_string()));
        }
        // The store has no database: the insert applies at once, and the
        // batch carries nothing for it.
        self.versions.borrow_mut().insert(key.clone(), version);
        self.coloring_map.borrow_mut().insert(key, data);

        Ok(())
    }

    fn commit(&self, _batch: WriteBatch) -> Result<(), StoreError> {
        Ok(())
    }

    fn delete(&self, key: ConflictZoneColoringKey) -> Result<(), StoreError> {
        self.coloring_map.borrow_mut().remove(&key);

        Ok(())
    }

    fn delete_rooted_range(&self, _batch: &mut WriteBatch, _hash: Hash) -> Result<Vec<PrunedRegistration>, StoreError> {
        unimplemented!()
    }
}

/// A DB + cache implementation of `ConflictZoneColoringStore` trait, with concurrency support.
#[derive(Clone)]
pub struct DbConflictZoneColoringStore {
    db: Arc<DB>,
    access: CachedDbAccess<ConflictZoneColoringKey, Arc<ColoringData>>,
    /// Version ids registered at insert; shares the namespaces with the UMC
    /// tree's anchor map.
    versions: VersionMap<ConflictZoneColoringKey>,
}

impl DbConflictZoneColoringStore {
    pub fn new(db: Arc<DB>, cache_policy: CachePolicy, versions: VersionMap<ConflictZoneColoringKey>) -> Self {
        // The DB prefix (80) and key layout are unchanged; only the value type
        // (and its layout) changed in place.
        let prefix = DatabaseStorePrefixes::DagKnight.as_ref().to_vec();
        Self { db: Arc::clone(&db), access: CachedDbAccess::new(db, cache_policy, prefix), versions }
    }

    /// The version map this store registers inserted conflicts through.
    pub fn versions(&self) -> &VersionMap<ConflictZoneColoringKey> {
        &self.versions
    }

    pub fn delete_batch(&self, batch: &mut WriteBatch, key: ConflictZoneColoringKey) -> Result<(), StoreError> {
        self.access.delete(BatchDbWriter::new(batch), key)
    }

    /// Invalidate pruned colorings and their version registrations. Call
    /// it only after the batch built by `delete_rooted_range` committed, so a
    /// concurrent read cannot refill what it removed.
    pub fn forget_rooted(&self, pruned: &[PrunedRegistration]) {
        if pruned.is_empty() {
            return;
        }
        self.versions.clear_entry_cache();
        self.access.remove_cached_many(pruned.iter().map(|r| r.key.clone()));
    }
}

impl ConflictZoneColoringStoreReader for DbConflictZoneColoringStore {
    fn get_selected_anchor(&self, key: ConflictZoneColoringKey) -> Result<Hash, StoreError> {
        Ok(self.get_data(key)?.selected_anchor)
    }

    fn get_data(&self, key: ConflictZoneColoringKey) -> Result<Arc<ColoringData>, StoreError> {
        self.access.read(key)
    }

    fn has(&self, key: ConflictZoneColoringKey) -> Result<bool, StoreError> {
        self.access.has(key)
    }
}

impl ConflictZoneColoringStore for DbConflictZoneColoringStore {
    fn allocate_version(&self) -> Result<u64, StoreError> {
        self.versions.reserve()
    }

    /// The has-check runs before anything is staged, so a rejected insert adds
    /// nothing to the batch. The read cache takes the entry as soon as it is
    /// staged, as every store does, so a caller whose commit then fails must
    /// stop rather than keep reading the store. The registration enters the
    /// version cache through its first read.
    fn insert_into(
        &self,
        batch: &mut WriteBatch,
        key: ConflictZoneColoringKey,
        data: Arc<ColoringData>,
        version: u64,
    ) -> Result<(), StoreError> {
        if self.access.has(key.clone())? {
            return Err(StoreError::KeyAlreadyExists(key.to_string()));
        }
        self.access.write(BatchDbWriter::new(batch), key.clone(), data)?;
        self.versions.stage_registration(&mut BatchDbWriter::new(batch), &key, version)
    }

    fn commit(&self, batch: WriteBatch) -> Result<(), StoreError> {
        self.db.write(batch)?;
        Ok(())
    }

    fn delete(&self, key: ConflictZoneColoringKey) -> Result<(), StoreError> {
        let mut batch = WriteBatch::default();
        self.access.delete(BatchDbWriter::new(&mut batch), key)?;
        self.db.write(batch)?;
        Ok(())
    }

    fn delete_rooted_range(&self, batch: &mut WriteBatch, hash: Hash) -> Result<Vec<PrunedRegistration>, StoreError> {
        let root_bytes_prefix = {
            let mut bytes = Vec::with_capacity(kaspa_hashes::HASH_SIZE + 1);
            bytes.extend(DatabaseStorePrefixes::DagKnight.as_ref());
            bytes.extend_from_slice(hash.as_ref());
            bytes
        };
        let start_conflict_genesis_bytes = {
            let mut bytes = Vec::with_capacity(kaspa_hashes::HASH_SIZE + 2);
            bytes.extend_from_slice(&root_bytes_prefix);
            bytes.push(0); // k = 0 u16 first byte
            bytes.push(0); // k = 0 u16 second byte
            bytes
        };
        // One past the last key under the root: k = u16::MAX, the largest pov
        // hash and a free_search byte above the largest stored one. The
        // registrations are pruned for every k, so the coloring entries must
        // leave for every k too.
        let end_conflict_genesis_bytes = {
            let mut bytes = Vec::with_capacity(2 * kaspa_hashes::HASH_SIZE + 4);
            bytes.extend_from_slice(&root_bytes_prefix);
            bytes.extend_from_slice(&u16::MAX.to_be_bytes());
            bytes.extend_from_slice(&[0xFF; kaspa_hashes::HASH_SIZE]);
            bytes.push(0x02);
            bytes
        };
        // Perform the range delete
        batch.delete_range(start_conflict_genesis_bytes, end_conflict_genesis_bytes);
        // The registrations under the same root join the batch: their entries
        // and id markers leave with the coloring entries they belong to.
        let pruned_raw = self.versions.stage_prefix_prune(&mut BatchDbWriter::new(batch), hash.as_ref())?;
        pruned_raw
            .into_iter()
            .map(|(raw_key, version)| {
                let key = parse_registration_key(&raw_key).ok_or_else(|| {
                    StoreError::DataInconsistency(format!(
                        "conflict-zone version map entry key does not match the coloring key layout ({} bytes)",
                        raw_key.len()
                    ))
                })?;
                Ok(PrunedRegistration { key, version })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Version map over `db` with the production namespaces.
    fn versions_map(db: &Arc<DB>) -> VersionMap<ConflictZoneColoringKey> {
        use kaspa_database::prelude::VersionNamespaces;
        VersionMap::new(db.clone(), VersionNamespaces::CONFLICT_ZONES, 16)
    }

    #[test]
    fn test_dagknight_key_encodes_free_search_flag() {
        use kaspa_hashes::Hash;

        let root: Hash = 0xAA_u64.into();
        let pov: Hash = 0xBB_u64.into();
        let k: KType = 5;

        let key_committed = ConflictZoneColoringKey::new(root, pov, k, false);
        let key_free = ConflictZoneColoringKey::new(root, pov, k, true);

        // Keys with different free_search values must be distinct
        assert_ne!(key_committed.as_ref(), key_free.as_ref());

        // Verify the free_search flag is encoded as the last byte
        assert_eq!(key_committed.as_ref().last().unwrap(), &0u8);
        assert_eq!(key_free.as_ref().last().unwrap(), &1u8);
    }

    #[test]
    fn test_coloring_key_encodes_k() {
        let root: Hash = 0xAA_u64.into();
        let pov: Hash = 0xBB_u64.into();
        let k1: KType = 0x0001;
        let k2: KType = 0x0101; // 2nd byte is the same as above

        let key1 = ConflictZoneColoringKey::new(root, pov, k1, false);
        let key2 = ConflictZoneColoringKey::new(root, pov, k2, false);

        // The DB key bytes must differ when k differs. This captures the previous
        // bug where `k` was encoded incorrectly and keys collided across k values.
        println!("key1 bytes: {:?}", key1.as_ref());
        println!("key2 bytes: {:?}", key2.as_ref());
        assert_ne!(key1.as_ref(), key2.as_ref(), "ConflictZoneColoringKey DB bytes must encode k uniquely");

        // Also assert that the differing two-byte `k` slot differs (sanity check on layout)
        let hash_size = kaspa_hashes::HASH_SIZE;
        // k is encoded as two bytes after root_hash
        assert_ne!(
            &key1.as_ref()[hash_size..hash_size + 2],
            &key2.as_ref()[hash_size..hash_size + 2],
            "k slot (two bytes) must differ for different k values"
        );
    }

    #[test]
    fn test_db_coloring_store_isolates_by_k() {
        use kaspa_database::prelude::CachePolicy;
        use kaspa_database::prelude::ConnBuilder;
        use std::sync::Arc;

        // Create a temporary RocksDB
        let (_lifetime, db) = kaspa_database::create_temp_db!(ConnBuilder::default().with_files_limit(10));

        let store = DbConflictZoneColoringStore::new(db.clone(), CachePolicy::Count(16), versions_map(&db));

        let root: Hash = 0xAA_u64.into();
        let pov: Hash = 0xBB_u64.into();

        let k1 = 0x0001;
        let k2 = 0x0101; // 2nd byte is the same as above

        // Two distinct ColoringData values with non-zero cumulative fields
        let cd1 = ColoringData {
            blue_score: 10,
            blue_work: Default::default(),
            selected_anchor: Hash::from_u64_word(1),
            blues: Default::default(),
            reds: Default::default(),
            historical_max_work: Default::default(),
        };
        let cd2 = ColoringData {
            blue_score: 20,
            blue_work: Default::default(),
            selected_anchor: Hash::from_u64_word(2),
            blues: Default::default(),
            reds: Default::default(),
            historical_max_work: Default::default(),
        };

        let key1 = ConflictZoneColoringKey::new(root, pov, k1, false);
        let key2 = ConflictZoneColoringKey::new(root, pov, k2, false);

        // Insert both into the DB-backed store, each at its allocated version
        let v1 = store.allocate_version().expect("allocate k1");
        store.insert(key1.clone(), Arc::new(cd1), v1).expect("insert k1");
        let v2 = store.allocate_version().expect("allocate k2");
        store.insert(key2.clone(), Arc::new(cd2), v2).expect("insert k2");

        // Read them back and verify isolation
        let read1 = store.get_data(key1).expect("read k1");
        let read2 = store.get_data(key2).expect("read k2");

        assert_eq!(read1.blue_score, 10);
        assert_eq!(read2.blue_score, 20);
    }

    // TODO(UMC TESTS): Restore registration, cache invalidation and reinsertion cases from 5072630bf.

    /// The rooted range covers every k: a coloring at `k = u16::MAX` leaves
    /// with its root together with its registration, like any other.
    #[test]
    fn delete_rooted_range_reaches_the_largest_k() {
        use kaspa_database::prelude::{CachePolicy, ConnBuilder};

        let (_lifetime, db) = kaspa_database::create_temp_db!(ConnBuilder::default().with_files_limit(10));
        let store = DbConflictZoneColoringStore::new(db.clone(), CachePolicy::Count(16), versions_map(&db));
        let root = Hash::from_u64_word(0xCCCC);
        let key = ConflictZoneColoringKey::new(root, Hash::from_u64_word(1), u16::MAX, false);
        let version = store.allocate_version().unwrap();
        let data = Arc::new(ColoringData::new_with_selected_anchor(key.pov_hash, 2));
        store.insert(key.clone(), data, version).unwrap();

        let mut batch = WriteBatch::default();
        let pruned = store.delete_rooted_range(&mut batch, root).unwrap();
        db.write(batch).unwrap();
        store.forget_rooted(&pruned);

        assert_eq!(pruned.len(), 1, "the registration at the largest k is pruned");
        let fresh = DbConflictZoneColoringStore::new(db, CachePolicy::Count(16), versions_map(&store.db));
        assert!(!fresh.has(key).unwrap(), "its coloring entry left with the root");
    }
}

//! Cached access to committed UMC trees.
//!
//! Node and version metadata reads use the cache first, then the database.
//! A version enters the cache only after its database batch commits.

use std::collections::HashSet;
use std::sync::Arc;

use kaspa_consensus_core::KType;
use kaspa_database::prelude::{DB, StoreResult, VersionMap};
use parking_lot::Mutex;
use rocksdb::WriteBatch;

use super::super::records::{NodeRecord, NodeRef, Score, VersionMetadata};
use super::super::versioned_umc_tree::{TreeVersionIds, UmcTree};
use super::db_store::DbUmcTreeStore;
use super::keys::{NodeKey, VersionKey};
use super::store_api::{PublishedVersion, UmcTreeStore, UmcTreeStoreReader};
use super::tree_encoding::{ScoreWire, ValueWire};
use super::version_cache::VersionCache;
use crate::model::stores::conflict_zone_coloring::{ConflictZoneColoringKey, PrunedRegistration};

/// Entry-count capacities of the facade's caches.
#[derive(Clone, Copy, Debug)]
pub struct TreeCacheCapacities {
    /// Maximum cached node records.
    pub nodes: usize,
    /// Maximum cached version-metadata entries.
    pub metadata: usize,
}

impl TreeCacheCapacities {
    /// The production capacities.
    pub const PRODUCTION: TreeCacheCapacities = TreeCacheCapacities { nodes: 4096, metadata: 1024 };
}

/// Bounded-memory UMC tree store with DB fallback: the production singleton across all k.
pub struct CachedUmcTreeStore<T, S> {
    /// DB level answering every cache miss.
    db: DbUmcTreeStore<T, S>,
    /// Both bounded caches under one lock.
    caches: Mutex<Caches<T, S>>,
}

/// The facade's node-record and version-metadata caches, locked together.
struct Caches<T, S> {
    /// Node-record cache; a miss falls back to a DB point get.
    nodes: VersionCache<NodeKey, NodeRecord<T, S>>,
    /// Version-metadata cache; a miss falls back to a DB point get.
    versions: VersionCache<VersionKey, VersionMetadata>,
}

impl<T: Clone + ValueWire, S: Score + ScoreWire> CachedUmcTreeStore<T, S> {
    /// Facade over `db` whose caches hold at most the entries of `capacities`,
    /// reading registrations from `version_map`.
    pub fn new(db: Arc<DB>, version_map: VersionMap<ConflictZoneColoringKey>, capacities: TreeCacheCapacities) -> Self {
        Self {
            db: DbUmcTreeStore::new(db, version_map),
            caches: Mutex::new(Caches {
                nodes: VersionCache::new(capacities.nodes),
                versions: VersionCache::new(capacities.metadata),
            }),
        }
    }

    /// Open a working tree in partition `k` from scratch or from
    /// `versions.inherited_version`. New records use `versions.output_version`.
    /// Panics if the inherited version is missing from partition `k`.
    pub fn open_tree(&self, k: KType, versions: TreeVersionIds) -> UmcTree<'_, T, S, Self> {
        UmcTree::open(self, k, versions)
    }

    /// Stage deletion of node records and metadata for the pruned registrations. Records are deleted outright, not reference-counted: prune
    /// only states no surviving state extends. Nothing becomes visible until
    /// the caller's batch commits; call [`Self::forget_versions`] afterwards.
    pub fn stage_version_deletes(&self, batch: &mut WriteBatch, pruned: &[PrunedRegistration]) -> StoreResult<()> {
        for registration in pruned {
            self.db.stage_version_delete(batch, registration.key.k, registration.version)?;
        }
        Ok(())
    }

    /// Drop the given versions from both caches and clear the version map's entry
    /// cache. Only valid after the batch that removed them committed: called earlier,
    /// a read could refill a cache with rows the database still serves.
    pub fn forget_versions(&self, versions: impl IntoIterator<Item = u64>) {
        let dead: HashSet<u64> = versions.into_iter().collect();
        if dead.is_empty() {
            return;
        }
        let mut caches = self.caches.lock();
        caches.nodes.remove_versions(|key| dead.contains(&key.version()));
        caches.versions.remove_versions(|key| dead.contains(&key.version()));
        // The map cache is cleared wholesale rather than per key: it is bounded,
        // over-invalidation is safe, and per-key removal would need to
        // reconstruct key objects the prune scan already discarded.
        self.db.version_map.clear_entry_cache();
    }

    /// Cache the node records and metadata after their batch commits.
    fn cache_committed_version(&self, k: KType, published: &PublishedVersion<T, S>) {
        let mut caches = self.caches.lock();
        for (coordinate, record) in &published.records {
            caches.nodes.insert(NodeKey::new(self.db.node_prefix, published.version, k, coordinate.h, coordinate.j), record.clone());
        }
        caches.versions.insert(VersionKey::new(self.db.version_prefix, published.version, k), published.metadata.clone());
    }
}

impl<T: Clone + ValueWire, S: Score + ScoreWire> UmcTreeStoreReader<T, S> for CachedUmcTreeStore<T, S> {
    fn registered_version_id(&self, key: &ConflictZoneColoringKey) -> StoreResult<Option<u64>> {
        self.db.registered_version_id(key)
    }

    fn get_node(&self, k: KType, node: NodeRef) -> StoreResult<Option<NodeRecord<T, S>>> {
        let key = NodeKey::new(self.db.node_prefix, node.version, k, node.h, node.j);
        if let Some(record) = self.caches.lock().nodes.get(&key) {
            return Ok(Some(record.clone()));
        }
        self.db.get_node(k, node)
    }

    fn metadata(&self, k: KType, version: u64) -> StoreResult<Option<VersionMetadata>> {
        let key = VersionKey::new(self.db.version_prefix, version, k);
        if let Some(metadata) = self.caches.lock().versions.get(&key) {
            return Ok(Some(metadata.clone()));
        }
        self.db.metadata(k, version)
    }
}

impl<T: Clone + ValueWire, S: Score + ScoreWire> UmcTreeStore<T, S> for CachedUmcTreeStore<T, S> {
    #[cfg(test)]
    fn register_version(&self, key: ConflictZoneColoringKey) -> StoreResult<u64> {
        self.db.register_version(key)
    }

    #[cfg(test)]
    fn force_allocate_version_id(&self) -> StoreResult<u64> {
        self.db.force_allocate_version_id()
    }

    fn commit_version(&self, k: KType, published: PublishedVersion<T, S>) -> StoreResult<u64> {
        self.commit_version_with_batch(k, published, &mut WriteBatch::default())
    }

    fn commit_version_with_batch(&self, k: KType, published: PublishedVersion<T, S>, batch: &mut WriteBatch) -> StoreResult<u64> {
        // One commit for the state and whatever the caller staged with it: a
        // failed batch exposes none of it, and a read that misses the cache
        // before the cache is filled is answered by the database.
        self.db.stage_version_write(batch, k, &published)?;
        self.db.write(std::mem::take(batch))?;
        self.cache_committed_version(k, &published);
        Ok(published.version)
    }
}

#[cfg(test)]
mod tests;

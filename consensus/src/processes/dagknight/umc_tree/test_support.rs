//! Shared fixtures for registered UMC tree versions and their stores.

use std::sync::Arc;

use kaspa_consensus_core::KType;
use kaspa_database::create_temp_db;
use kaspa_database::prelude::{CachePolicy, ConnBuilder, VersionMap, VersionNamespaces};
use kaspa_database::utils::DbLifetime;
use kaspa_hashes::Hash;

use super::DbUmcTreeStore;
use crate::model::stores::conflict_zone_coloring::{ConflictZoneColoringKey, DbConflictZoneColoringStore};
use crate::processes::dagknight::umc_voting::SignedWork;

/// The zone and the block an anchor key names, as `u64` words.
pub(crate) struct AnchorInput {
    /// Word the zone's root hash is built from.
    pub(crate) root: u64,
    /// Word the point-of-view block hash is built from.
    pub(crate) pov: u64,
    /// Partition of the zone.
    pub(crate) k: KType,
}

/// Committed anchor key of block `pov` in the zone rooted at `root` at `k`.
pub(crate) fn anchor_key(input: AnchorInput) -> ConflictZoneColoringKey {
    ConflictZoneColoringKey::new(Hash::from_u64_word(input.root), Hash::from_u64_word(input.pov), input.k, false)
}

/// A UMC tree store over its own temporary database and version map.
pub(crate) fn test_tree_store() -> (DbLifetime, Arc<DbUmcTreeStore<Hash, SignedWork>>) {
    let (lt, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let versions = VersionMap::new(db.clone(), VersionNamespaces::CONFLICT_ZONES, 16);
    (lt, Arc::new(DbUmcTreeStore::new(db, versions)))
}

/// A UMC tree store and a committed coloring store over one temporary
/// database and one version map: the production sharing of one id image,
/// for rigs that both insert colorings and publish states. The caller drops
/// the returned lifetime after everything built on the stores.
pub(crate) fn test_tree_store_with_coloring() -> (DbLifetime, Arc<DbUmcTreeStore<Hash, SignedWork>>, Arc<DbConflictZoneColoringStore>)
{
    let (lt, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let versions = VersionMap::new(db.clone(), VersionNamespaces::CONFLICT_ZONES, 16);
    let coloring = Arc::new(DbConflictZoneColoringStore::new(db.clone(), CachePolicy::Count(16), versions.clone()));
    (lt, Arc::new(DbUmcTreeStore::new(db, versions)), coloring)
}

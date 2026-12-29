//! The DagKnight stores a consensus node keeps over one database, and the
//! rooted prune that reclaims a conflict zone from all of them.

use std::sync::Arc;

use kaspa_database::prelude::StoreResult;
use kaspa_hashes::Hash;
use rocksdb::WriteBatch;

use super::{umc_tree::CachedUmcTreeStore, umc_voting::SignedWork};
use crate::model::stores::conflict_zone_coloring::{ConflictZoneColoringStore, DbConflictZoneColoringStore, PrunedRegistration};

/// The DagKnight stores over the consensus database: the conflict-zone
/// coloring store and the UMC tree facade, built over one version map.
pub struct DagKnightStores {
    /// The conflict-zone coloring store.
    coloring_store: Arc<DbConflictZoneColoringStore>,
    /// The UMC tree facade.
    umc_tree_store: Arc<CachedUmcTreeStore<Hash, SignedWork>>,
}

impl DagKnightStores {
    /// Pairs the two stores, which must share one version map: the tree publishes
    /// states under the ids the coloring store registers.
    pub fn new(coloring_store: Arc<DbConflictZoneColoringStore>, umc_tree_store: Arc<CachedUmcTreeStore<Hash, SignedWork>>) -> Self {
        Self { coloring_store, umc_tree_store }
    }

    /// The conflict-zone coloring store.
    pub fn coloring_store(&self) -> &Arc<DbConflictZoneColoringStore> {
        &self.coloring_store
    }

    /// The UMC tree facade.
    pub fn umc_tree_store(&self) -> &Arc<CachedUmcTreeStore<Hash, SignedWork>> {
        &self.umc_tree_store
    }

    /// Stage deletion of the zone's colorings, registrations and committed tree versions.
    /// Call [Self::forget] after the batch commits.
    pub fn prune_rooted_into(&self, batch: &mut WriteBatch, root: Hash) -> StoreResult<Vec<PrunedRegistration>> {
        let registrations = self.coloring_store.delete_rooted_range(batch, root)?;
        self.umc_tree_store.stage_version_deletes(batch, &registrations)?;
        Ok(registrations)
    }

    /// Drop the pruned colorings and tree versions from the read caches.
    pub fn forget(&self, pruned: &[PrunedRegistration]) {
        self.coloring_store.forget_rooted(pruned);
        self.umc_tree_store.forget_versions(pruned.iter().map(|registration| registration.version));
    }
}

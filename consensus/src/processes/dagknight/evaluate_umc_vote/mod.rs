//! Evaluate each virtual vote from its selected anchor without publishing a tree version.

use std::sync::Arc;

use kaspa_consensus_core::KType;
use kaspa_core::debug;
use kaspa_hashes::Hash;
use num_traits::Zero;

use crate::{
    model::{
        services::reachability::{MTReachabilityService, ReachabilityService},
        stores::{conflict_zone_coloring::ConflictZoneColoringKey, headers::HeaderStoreReader, reachability::ReachabilityStoreReader},
    },
    processes::{
        dagknight::{
            umc_tree::{AncestryProbe, Arrival, DbUmcTreeStore, SegmentTree, TreeVersionIds, UmcTreeStoreReader, meets_deficit},
            umc_voting::{SignedWork, UmcVoter, UmcVotingContext, VoteResult, foreign_reds, merged_blues},
        },
        difficulty::calc_work,
    },
};

/// The vote's deficit parameter: `isqrt(k)` units of the conflict genesis's block work.
pub fn umc_deficit_work<O: HeaderStoreReader>(k: KType, conflict_genesis: Hash, headers: &Arc<O>) -> SignedWork {
    let bits = headers.get_bits(conflict_genesis).expect("conflict genesis header missing");
    SignedWork::from(calc_work(bits) * u64::from(k.isqrt()))
}

pub struct TreeUmcVoter<O: HeaderStoreReader, R: ReachabilityStoreReader + Clone> {
    /// Headers of the zone's blocks, for their work.
    headers_store: Arc<O>,
    /// Reachability behind the ancestry probes.
    reachability_service: MTReachabilityService<R>,
    /// The store holding the selected anchor's committed tree.
    store: Arc<DbUmcTreeStore<Hash, SignedWork>>,
    /// Work the root minimum may fall short of.
    deficit: SignedWork,
}

impl<O: HeaderStoreReader, R: ReachabilityStoreReader + Clone> TreeUmcVoter<O, R> {
    /// Creates a voter over the given tree store, qualifying the working tree at `deficit`.
    pub fn new(
        headers_store: Arc<O>,
        reachability_service: MTReachabilityService<R>,
        store: Arc<DbUmcTreeStore<Hash, SignedWork>>,
        deficit: SignedWork,
    ) -> Self {
        Self { headers_store, reachability_service, store, deficit }
    }
}

impl<O: HeaderStoreReader, R: ReachabilityStoreReader + Clone> UmcVoter for TreeUmcVoter<O, R> {
    fn vote(&self, ctx: &UmcVotingContext<'_>) -> VoteResult {
        let work = |hash: Hash| SignedWork::from(calc_work(self.headers_store.get_bits(hash).expect("zone block header missing")));
        let events = self.zone_events(ctx, &work);
        let is_ancestor = |probe: AncestryProbe<'_, Hash>| self.reachability_service.is_dag_ancestor_of(*probe.leaf, *probe.block);

        let key = ConflictZoneColoringKey::new(ctx.conflict_genesis, ctx.virtual_cd.selected_anchor, ctx.k, false);
        let anchor = self.store.registered_version_id(&key).expect("anchor lookup failed").expect("missing committed anchor");
        // TODO(UMC PERFORMANCE): Measure how much work consecutive virtual votes repeat.
        // Reconsider reusing a previous vote only when its events are an exact prefix and its state can be pruned.
        // VersionMap reserves u64::MAX as its unloaded sentinel. Only this tree's in-memory records use it.
        let mut tree = self.store.open_tree(ctx.k, TreeVersionIds { inherited_version: Some(anchor), output_version: u64::MAX });
        let voting_blocks = events.len() as u64;
        tree.apply_events(events, &is_ancestor);
        let minimum = tree.minimum_score();
        let accepted = meets_deficit(minimum, self.deficit);
        let root_minimum = minimum.unwrap_or_else(SignedWork::zero);

        debug!(
            "umc tree vote: k={} | deficit={} | accepted={} | root_minimum={} | voting_blocks={}",
            ctx.k, self.deficit, accepted, root_minimum, voting_blocks
        );

        VoteResult { root_minimum, accepted, voting_blocks }
    }
}

impl<O: HeaderStoreReader, R: ReachabilityStoreReader + Clone> TreeUmcVoter<O, R> {
    /// The vote's arrival run, oldest first: the virtual mergeset's blues
    /// beyond the selected anchor and the reds of the sides the subgroup does
    /// not belong to.
    fn zone_events(&self, ctx: &UmcVotingContext<'_>, work: &impl Fn(Hash) -> SignedWork) -> Vec<Arrival<Hash, SignedWork>> {
        let mut events: Vec<Arrival<Hash, SignedWork>> = merged_blues(ctx.virtual_cd, work).collect();
        events.extend(foreign_reds(ctx.virtual_cd, ctx.subgroup[0], ctx.conflict_genesis, &self.reachability_service, work));
        events
    }
}

#[cfg(test)]
#[allow(clippy::arc_with_non_send_sync)]
mod tests;

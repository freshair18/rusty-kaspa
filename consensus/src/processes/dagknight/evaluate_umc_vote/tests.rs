use std::sync::Arc;

use kaspa_consensus_core::{BlueWorkType, KType, blockhash::ORIGIN, header::Header};
use kaspa_hashes::Hash;
use kaspa_math::Uint192;
use num_traits::Zero;
use parking_lot::RwLock;

use super::super::umc_voting::test_fixtures::{Fixture, MemoryColoringReader, make_cd};
use super::super::umc_voting::{SignedWork, UmcVoter, UmcVotingContext};
use super::{TreeUmcVoter, umc_deficit_work};
use crate::model::services::reachability::{MTReachabilityService, ReachabilityService};
use crate::model::stores::{
    conflict_zone_coloring::ConflictZoneColoringKey, headers::MemoryHeaderStore, reachability::MemoryReachabilityStore,
    relations::MemoryRelationsStore,
};
use crate::processes::dagknight::umc_tree::SegmentTree;
use crate::processes::dagknight::umc_tree::{
    AncestryProbe, Arrival, TestMemoryUmcTreeStore, TreeVersionIds, UmcTreeStore, test_support::test_tree_store,
};
use crate::processes::difficulty::calc_work;
use crate::processes::reachability::tests::{DagBlock, DagBuilder};

/// The fixture zone (k = 0, deficit zero) is accepted from the tip's
/// published state: only the virtual mergeset's reds are applied, the tip
/// itself being a leaf of that state already.
#[test]
fn tree_vote_accepts_the_fixture_zone_from_the_tip_state() {
    let fixture = Fixture::new();
    let rig = fixture.tree_rig();
    let voter = TreeUmcVoter::new(
        fixture.headers.clone(),
        fixture.reachability.clone(),
        rig.tree_store.clone(),
        umc_deficit_work(fixture.k, fixture.conflict_genesis, &fixture.headers),
    );
    let result = voter.vote(&fixture.context());

    assert!(result.accepted, "the fixture zone qualifies at the k=0 deficit of zero");
    assert_eq!(result.voting_blocks, 6, "the virtual mergeset only: reds 12..17 vote");
    assert_eq!(result.root_minimum, SignedWork::zero(), "the tip leaf sits at zero and no leaf is below it");
}

/// The vote equals a from-scratch replay of the same events over an exact
/// memory store: the resumed tip state plus the virtual mergeset lands on
/// the tree the full replay lands on, in root minimum and qualification.
#[test]
fn tree_vote_matches_a_from_scratch_replay_of_the_zone_events() {
    let fixture = Fixture::new();
    let rig = fixture.tree_rig();
    let deficit = umc_deficit_work(fixture.k, fixture.conflict_genesis, &fixture.headers);
    let voter = TreeUmcVoter::new(fixture.headers.clone(), fixture.reachability.clone(), rig.tree_store.clone(), deficit);
    let result = voter.vote(&fixture.context());

    let store = TestMemoryUmcTreeStore::<Hash, SignedWork>::new();
    let probe = fixture.ancestry_probe();
    let output_version = store.force_allocate_version_id().unwrap();
    let mut builder = store.open_tree(fixture.k, TreeVersionIds { inherited_version: None, output_version });
    builder.apply_events(fixture.zone_events(), &probe);
    assert!(builder.qualifies(deficit), "the replayed zone qualifies at the deficit");
    let minimum = builder.minimum_score().expect("the replayed zone has leaves");
    assert_eq!(minimum, SignedWork::zero(), "hand-derived: the tip leaf sits at zero and no leaf below it");

    assert_eq!(result.root_minimum, minimum, "the vote's root minimum equals the replay's");
    assert_eq!(result.accepted, builder.qualifies(deficit), "the vote decides like the replay at the same deficit");
}

/// The deficit boundary at k = 4: umc_deficit_work is isqrt(4) units of the
/// genesis work, the zone's root minimum sits exactly at minus that, and
/// one SignedWork unit of allowance either side flips the acceptance. The
/// zone: a genesis leaf, the tip as its child, and three reds off the
/// genesis, so the genesis leaf lands at minus two units of work exactly.
#[test]
fn deficit_boundary_of_umc_deficit_work_flips_acceptance_at_k_four() {
    let g: Hash = 1_u64.into();
    let c: Hash = 2_u64.into();
    let r1: Hash = 3_u64.into();
    let r2: Hash = 4_u64.into();
    let r3: Hash = 5_u64.into();
    let k: KType = 4;

    let mut reachability = MemoryReachabilityStore::new();
    let mut relations = MemoryRelationsStore::new();
    {
        let mut builder = DagBuilder::new(&mut reachability, &mut relations);
        builder.init();
        builder.add_block(DagBlock::new(g, vec![ORIGIN]));
        builder.add_block_with_selected_parent(DagBlock::new(c, vec![g]), g);
        builder.add_block_with_selected_parent(DagBlock::new(r1, vec![g]), g);
        builder.add_block_with_selected_parent(DagBlock::new(r2, vec![g]), g);
        builder.add_block_with_selected_parent(DagBlock::new(r3, vec![g]), g);
    }
    let headers = Arc::new(MemoryHeaderStore::new());
    for (hash, parents, blue_work) in [(g, vec![], 0u64), (c, vec![g], 1), (r1, vec![g], 1), (r2, vec![g], 1), (r3, vec![g], 1)] {
        let mut header = Header::from_precomputed_hash(hash, parents);
        header.bits = 0x207fffff;
        header.blue_work = BlueWorkType::from_u64(blue_work);
        headers.insert(Arc::new(header));
    }
    let mut reader = MemoryColoringReader::default();
    reader.add(g, make_cd(ORIGIN, vec![], vec![], 0));
    reader.add(c, make_cd(g, vec![g], vec![], 1));

    let reachability_service = MTReachabilityService::new(Arc::new(RwLock::new(reachability)));
    let is_ancestor = |probe: AncestryProbe<'_, Hash>| reachability_service.is_dag_ancestor_of(*probe.leaf, *probe.block);

    let unit = SignedWork::from(calc_work(0x207fffff));
    let (_lifetime, tree_store) = test_tree_store();
    let publish = |extends: Option<u64>, block: Hash| {
        let id = tree_store.register_version(ConflictZoneColoringKey::new(g, block, k, false)).unwrap();
        let mut builder = tree_store.open_tree(k, TreeVersionIds { inherited_version: extends, output_version: id });
        builder.apply_vote(Arrival { block, blue: true, work: unit }, &is_ancestor);
        builder.publish().unwrap()
    };
    let id_g = publish(None, g);
    publish(Some(id_g), c);

    let virtual_cd = Arc::new(make_cd(c, vec![c], vec![r1, r2, r3], 2));
    let subgroup = vec![c];
    let ctx = UmcVotingContext { conflict_genesis: g, subgroup: &subgroup, virtual_cd: &virtual_cd, k, coloring_reader: &reader };
    let vote =
        |deficit: SignedWork| TreeUmcVoter::new(headers.clone(), reachability_service.clone(), tree_store.clone(), deficit).vote(&ctx);

    let deficit = umc_deficit_work(k, g, &headers);
    assert_eq!(deficit, SignedWork::from(calc_work(0x207fffff) * 2u64), "isqrt(4) is two units of the genesis work");

    let one_unit = SignedWork::from(Uint192::from_u64(1));
    let probe_result = vote(SignedWork::zero());
    assert!(!probe_result.accepted, "at zero allowance the zone is rejected");
    assert_eq!(
        probe_result.root_minimum,
        SignedWork::zero() - unit - unit,
        "the root minimum is minus two units of work: the genesis leaf carried the tip's work and paid three red votes"
    );

    let at_boundary = vote(deficit);
    assert!(!vote(deficit - one_unit).accepted, "one unit less allowance rejects the minimum at minus the deficit");
    assert!(at_boundary.accepted, "the root minimum sits exactly at minus the deficit");
    assert!(vote(deficit + one_unit).accepted, "one unit more allowance accepts it");
    assert_eq!(at_boundary.voting_blocks, 3, "the three reds vote; the virtual mergeset holds the tip alone");
}

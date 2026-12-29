use std::{collections::HashMap, sync::Arc};

use kaspa_consensus_core::{
    KType,
    blockhash::{BlockHashes, ORIGIN},
};
use kaspa_database::create_temp_db;
use kaspa_database::prelude::{ConnBuilder, VersionMap, VersionNamespaces};
use kaspa_database::utils::DbLifetime;
use kaspa_hashes::Hash;
use parking_lot::RwLock;
use serde::Deserialize;

use super::{SignedWork, UmcVotingContext, foreign_reds, merged_blues};
use crate::{
    model::{
        services::reachability::{MTReachabilityService, ReachabilityService},
        stores::{
            conflict_zone_coloring::{ColoringData, ConflictZoneColoringKey},
            headers::{HeaderStoreReader, MemoryHeaderStore},
            reachability::MemoryReachabilityStore,
            relations::MemoryRelationsStore,
        },
    },
    processes::{
        dagknight::{
            umc_tree::{AncestryProbe, Arrival, CachedUmcTreeStore, TreeCacheCapacities, TreeVersionIds, UmcTreeStore},
            umc_voting::ColoringReader,
        },
        difficulty::calc_work,
        reachability::tests::{DagBlock, DagBuilder},
    },
    test_helpers::insert_header,
};

/// In-memory `ColoringReader` backed by a map of synthetic `ColoringData` per chain block.
#[derive(Default)]
pub struct MemoryColoringReader {
    by_block: HashMap<Hash, Arc<ColoringData>>,
}

impl MemoryColoringReader {
    pub fn add(&mut self, hash: Hash, cd: ColoringData) {
        self.by_block.insert(hash, Arc::new(cd));
    }
}

impl ColoringReader for MemoryColoringReader {
    fn get_coloring_data(&self, hash: Hash) -> Arc<ColoringData> {
        self.by_block.get(&hash).cloned().expect("memory coloring reader: block not in zone")
    }
}

pub fn make_cd(sp: Hash, blues: Vec<Hash>, reds: Vec<Hash>, blue_score: u64) -> ColoringData {
    ColoringData::new(blue_score, Default::default(), sp, BlockHashes::new(blues), BlockHashes::new(reds), Default::default())
}

/// JSON shape of the UMC fixture zone in umc_fixture.json
#[derive(Deserialize)]
struct UmcFixture {
    genesis: u64,
    k: KType,
    subgroup: Vec<u64>,
    blocks: Vec<UmcFixtureBlock>,
    #[serde(rename = "virtual")]
    virtual_cd: VirtualCd,
}

#[derive(Deserialize)]
struct UmcFixtureBlock {
    id: u64,
    parents: Vec<u64>,
    sp: u64,
    blue_work: u64,
    #[serde(default)]
    cd: Option<ZoneCd>,
}

/// A zone block's coloring mergeset; its selected anchor is the block's own `sp`.
#[derive(Deserialize)]
struct ZoneCd {
    blues: Vec<u64>,
    reds: Vec<u64>,
    blue_score: u64,
}

#[derive(Deserialize)]
struct VirtualCd {
    sp: u64,
    blues: Vec<u64>,
    reds: Vec<u64>,
    blue_score: u64,
}

/// UMC voting fixture with a known and hand-calculated result. The zone data (topology,
/// selected anchors, header blue works, and the zone coloring) is loaded from
/// `dag_knight_umc_fixture.json`; it is the whitepaper DAG's final conflict (tips
/// `[11, 17]`, conflict genesis `1`, subgroup `[11]`, `k = 0`), where `8` is the one gray.
pub struct Fixture {
    pub reachability: MTReachabilityService<MemoryReachabilityStore>,
    pub headers: Arc<MemoryHeaderStore>,
    pub reader: MemoryColoringReader,
    pub virtual_cd: Arc<ColoringData>,
    pub subgroup: Vec<Hash>,
    pub conflict_genesis: Hash,
    pub k: KType,
}

impl Default for Fixture {
    fn default() -> Self {
        Self::new()
    }
}

impl Fixture {
    pub fn new() -> Self {
        let path = format!("{}/umc_fixture.json", env!("CARGO_MANIFEST_DIR"));
        let file = std::fs::File::open(&path).expect("Unable to open UMC fixture JSON");
        let data: UmcFixture = serde_json::from_reader(file).expect("Unable to parse UMC fixture JSON");

        let block_work = calc_work(0x207fffff);
        let mut reachability = MemoryReachabilityStore::new();
        let mut relations = MemoryRelationsStore::new();
        let mut builder = DagBuilder::new(&mut reachability, &mut relations);
        builder.init();

        let headers = Arc::new(MemoryHeaderStore::new());
        let mut reader = MemoryColoringReader::default();

        for block in &data.blocks {
            let hash: Hash = block.id.into();
            let parents: Vec<Hash> = block.parents.iter().map(|&p| p.into()).collect();
            let sp: Hash = block.sp.into();

            if block.id == data.genesis {
                builder.add_block(DagBlock::new(hash, vec![ORIGIN]));
            } else {
                builder.add_block_with_selected_parent(DagBlock::new(hash, parents.clone()), sp);
            }

            // Header with uniform bits; cumulative blue work = blue_work * per-block work.
            insert_header(&headers, hash, parents, block_work * block.blue_work);

            // Zone coloring entry (only blocks the voter reads carry one).
            if let Some(cd) = &block.cd {
                let blues: Vec<Hash> = cd.blues.iter().map(|&b| b.into()).collect();
                let reds: Vec<Hash> = cd.reds.iter().map(|&r| r.into()).collect();
                reader.add(hash, make_cd(sp, blues, reds, cd.blue_score));
            }
        }

        let virtual_cd = Arc::new(make_cd(
            data.virtual_cd.sp.into(),
            data.virtual_cd.blues.iter().map(|&b| b.into()).collect(),
            data.virtual_cd.reds.iter().map(|&r| r.into()).collect(),
            data.virtual_cd.blue_score,
        ));

        Self {
            reachability: MTReachabilityService::new(Arc::new(RwLock::new(reachability))),
            headers,
            reader,
            virtual_cd,
            subgroup: data.subgroup.iter().map(|&s| s.into()).collect(),
            conflict_genesis: data.genesis.into(),
            k: data.k,
        }
    }

    pub fn context(&self) -> UmcVotingContext<'_> {
        UmcVotingContext {
            conflict_genesis: self.conflict_genesis,
            subgroup: &self.subgroup,
            virtual_cd: &self.virtual_cd,
            k: self.k,
            coloring_reader: &self.reader,
        }
    }

    /// DAG ancestry through the fixture's reachability: the closure the state builds
    /// and the from-scratch replays hand to the builder.
    pub fn ancestry_probe(&self) -> impl Fn(AncestryProbe<'_, Hash>) -> bool + '_ {
        |probe: AncestryProbe<'_, Hash>| self.reachability.is_dag_ancestor_of(*probe.leaf, *probe.block)
    }

    /// One chain block's coloring arrivals, exactly the events a state build
    /// applies: the block's merged blues beyond its selected anchor, the
    /// block itself, and the reds of the sides the block does not belong to.
    pub fn block_arrivals(&self, block: Hash) -> Vec<Arrival<Hash, SignedWork>> {
        let cd = self.reader.get_coloring_data(block);
        let work = |hash: Hash| SignedWork::from(calc_work(self.headers.get_bits(hash).unwrap()));
        let mut events: Vec<Arrival<Hash, SignedWork>> = merged_blues(&cd, &work).collect();
        events.push(Arrival { block, blue: true, work: work(block) });
        events.extend(foreign_reds(&cd, block, self.conflict_genesis, &self.reachability, &work));
        events
    }

    /// The virtual mergeset's arrivals: the merged blues beyond the selected
    /// parent and the reds of the sides the subgroup does not belong to.
    pub fn virtual_arrivals(&self) -> Vec<Arrival<Hash, SignedWork>> {
        let work = |hash: Hash| SignedWork::from(calc_work(self.headers.get_bits(hash).unwrap()));
        let mut events: Vec<Arrival<Hash, SignedWork>> = merged_blues(self.virtual_cd.as_ref(), &work).collect();
        events.extend(foreign_reds(self.virtual_cd.as_ref(), self.subgroup[0], self.conflict_genesis, &self.reachability, &work));
        events
    }

    /// The selected-parent chain from the conflict genesis to the virtual selected
    /// parent, genesis included, bottom-up: the order the states build in.
    pub fn chain(&self) -> Vec<Hash> {
        let mut chain = Vec::new();
        let mut current = self.virtual_cd.selected_anchor;
        while current != self.conflict_genesis {
            chain.push(current);
            current = self.reader.get_coloring_data(current).selected_anchor;
        }
        chain.push(self.conflict_genesis);
        chain.reverse();
        chain
    }

    /// Every arrival the zone applies, in arrival order: the chain blocks' events
    /// bottom-up, then the virtual mergeset's. A from-scratch builder fed these
    /// lands on the tree a vote resumes to.
    pub fn zone_events(&self) -> Vec<Arrival<Hash, SignedWork>> {
        let mut events = Vec::new();
        for block in self.chain() {
            events.extend(self.block_arrivals(block));
        }
        events.extend(self.virtual_arrivals());
        events
    }

    /// A DB-backed UMC tree facade carrying the fixture zone's states: each chain
    /// block's state is published at the id its anchor key registers, extending its
    /// selected anchor's state with its coloring arrivals, exactly the state image
    /// a vote resumes from.
    pub fn tree_rig(&self) -> TreeRig {
        let (lifetime, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
        let versions = VersionMap::new(db.clone(), VersionNamespaces::CONFLICT_ZONES, 16);
        let tree_store = Arc::new(CachedUmcTreeStore::new(db, versions, TreeCacheCapacities::PRODUCTION));
        let chain = self.chain();
        let mut state_ids: HashMap<Hash, u64> = HashMap::new();
        for &block in &chain {
            let id = tree_store.register_version(ConflictZoneColoringKey::new(self.conflict_genesis, block, self.k, false)).unwrap();
            let extends = state_ids.get(&self.reader.get_coloring_data(block).selected_anchor).copied();
            let mut builder = tree_store.open_tree(self.k, TreeVersionIds { inherited_version: extends, output_version: id });
            for arrival in self.block_arrivals(block) {
                builder.apply_vote(arrival, &self.ancestry_probe());
            }
            builder.publish().unwrap();
            state_ids.insert(block, id);
        }
        TreeRig { tree_store, _lifetime: lifetime }
    }
}

pub struct TreeRig {
    /// The facade the votes run over.
    pub tree_store: Arc<CachedUmcTreeStore<Hash, SignedWork>>,
    /// Keeps the database alive; declared last so it drops after the stores.
    _lifetime: DbLifetime,
}

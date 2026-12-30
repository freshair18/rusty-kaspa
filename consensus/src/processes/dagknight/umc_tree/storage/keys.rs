//! Byte layout of UMC tree keys in RocksDB.
//!
//! All multi-byte fields are big-endian, so bytewise order equals numeric order.
//! Keys are version-major, so the records of one version occupy one key range.

use zerocopy::byteorder::big_endian::{U16, U64};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

use kaspa_consensus_core::KType;

/// Node record key: `prefix(1) | version(8 BE) | k(2 BE) | h(2 BE) | j(8 BE)` = 21 bytes.
///
/// Version-major: the records of version `v` are exactly the keys from
/// `NodeKey::new(prefix, v, 0, 0, 0)` up to `NodeKey::new(prefix, v + 1, 0, 0, 0)`,
/// so a version's records leave as one range delete. Within a version, records
/// sort by k, then level, then position.
#[derive(FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
#[repr(C)]
pub struct NodeKey {
    /// Namespace prefix byte.
    prefix: u8,
    /// Version whose publish wrote the record.
    version: U64,
    /// K-partition of the tree.
    k: U16,
    /// Level above the leaves.
    h: U16,
    /// Position within the level.
    j: U64,
}

impl NodeKey {
    /// Exact key of the record `(k, h, j)` of `version`.
    #[inline]
    pub const fn new(prefix: u8, version: u64, k: KType, h: u16, j: u64) -> Self {
        Self { prefix, version: U64::new(version), k: U16::new(k), h: U16::new(h), j: U64::new(j) }
    }

    /// Logical version encoded in the key.
    #[inline]
    pub const fn version(&self) -> u64 {
        self.version.get()
    }
}

impl AsRef<[u8]> for NodeKey {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

/// Version-metadata key: `prefix(1) | version(8 BE) | k(2 BE)` = 11 bytes.
#[derive(FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
#[repr(C)]
pub struct VersionKey {
    /// Namespace prefix byte.
    prefix: u8,
    /// Version the metadata belongs to.
    version: U64,
    /// K-partition of the published state.
    k: U16,
}

impl VersionKey {
    /// Exact key of `version`'s metadata.
    #[inline]
    pub const fn new(prefix: u8, version: u64, k: KType) -> Self {
        Self { prefix, version: U64::new(version), k: U16::new(k) }
    }

    /// Logical version encoded in the key.
    #[inline]
    pub const fn version(&self) -> u64 {
        self.version.get()
    }
}

impl AsRef<[u8]> for VersionKey {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

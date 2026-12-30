//! On-disk encodings for UMC tree nodes, version metadata, and scores.

use num_traits::Zero;
use zerocopy::byteorder::big_endian::{I64, U16, U64};
use zerocopy::{FromBytes, FromZeros, Immutable, IntoBytes, KnownLayout, TryFromBytes, Unaligned};

use kaspa_hashes::Hash;
use kaspa_math::Uint192;

use crate::processes::dagknight::umc_voting::SignedWork;

use super::super::records::{NodeRecord, Score, VersionMetadata};

/// Fixed-layout storage encoding of a score: `Wire` is the padding-free,
/// byte-aligned zerocopy form persisted inside the record wire structs.
pub trait ScoreWire: Score {
    /// Stored form. Must be padding-free and byte-aligned: zerocopy's `IntoBytes`
    /// forbids padding.
    type Wire: FromBytes + IntoBytes + KnownLayout + Immutable + Unaligned;

    /// Encode into the wire form.
    fn to_wire(&self) -> Self::Wire;

    /// Decode from the wire form.
    fn from_wire(wire: &Self::Wire) -> Self;
}

/// Score wire of the test instantiation: big-endian `i64`.
impl ScoreWire for i64 {
    type Wire = I64;

    fn to_wire(&self) -> I64 {
        I64::new(*self)
    }

    fn from_wire(wire: &I64) -> Self {
        wire.get()
    }
}

/// 25-byte padding-free storage form of `SignedWork` (`SignedInteger<Uint192>`):
/// magnitude limbs least-significant first, each little-endian, then a sign byte.
#[derive(FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned, Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SignedWorkWire {
    /// Magnitude: three `Uint192` limbs, each little-endian in-memory limb order.
    abs: [u8; 24],
    /// 1 when negative, 0 otherwise; negative zero is representable and compares
    /// equal to positive zero after decoding.
    negative: u8,
}

impl ScoreWire for SignedWork {
    type Wire = SignedWorkWire;

    fn to_wire(&self) -> SignedWorkWire {
        let mut abs = [0u8; 24];
        for (i, limb) in self.abs().0.iter().enumerate() {
            abs[i * 8..(i + 1) * 8].copy_from_slice(&limb.to_le_bytes());
        }
        SignedWorkWire { abs, negative: self.negative() as u8 }
    }

    fn from_wire(wire: &SignedWorkWire) -> Self {
        let mut limbs = [0u64; 3];
        let (chunks, _) = wire.abs.as_chunks::<8>();
        for (limb, chunk) in limbs.iter_mut().zip(chunks) {
            *limb = u64::from_le_bytes(*chunk);
        }
        let magnitude = SignedWork::from(Uint192(limbs));
        if wire.negative == 1 { SignedWork::zero() - magnitude } else { magnitude }
    }
}

/// Fixed-layout storage encoding of a leaf value: `Wire` is the padding-free,
/// byte-aligned zerocopy form persisted inside the record wire structs. A raw
/// `IntoBytes` bound is not enough (an aligned field would pad the surrounding
/// layout), so values cross the storage boundary through a codec like scores.
pub trait ValueWire: Clone {
    /// Stored form. Must be padding-free and byte-aligned like [`ScoreWire::Wire`].
    type Wire: FromBytes + IntoBytes + KnownLayout + Immutable + Unaligned;

    /// Encode into the wire form.
    fn to_wire(&self) -> Self::Wire;

    /// Decode from the wire form.
    fn from_wire(wire: &Self::Wire) -> Self;
}

/// Value wire of the test instantiation: big-endian `u64`, consistent with the keys.
impl ValueWire for u64 {
    type Wire = U64;

    fn to_wire(&self) -> U64 {
        U64::new(*self)
    }

    fn from_wire(wire: &U64) -> Self {
        wire.get()
    }
}

/// Value wire of the production instantiation: `Hash` is already a padding-free
/// zerocopy type behind the crate's `zerocopy` feature, so the codec is the identity.
impl ValueWire for Hash {
    type Wire = Hash;

    fn to_wire(&self) -> Hash {
        *self
    }

    fn from_wire(wire: &Hash) -> Self {
        *wire
    }
}

/// Kind discriminant of a node record value: the first byte of every node
/// encoding. `TryFromBytes` validates the discriminant, so a corrupt or foreign
/// tag is rejected at decode.
#[derive(TryFromBytes, IntoBytes, KnownLayout, Immutable, Unaligned, Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum NodeKind {
    /// Leaf record: one score and one value.
    Leaf = 0,
    /// Internal record: children, lazy addition, boundary.
    Internal = 1,
}

impl NodeKind {
    /// Tag byte of [`NodeKind::Leaf`].
    const LEAF_TAG: u8 = NodeKind::Leaf as u8;

    /// Tag byte of [`NodeKind::Internal`].
    const INTERNAL_TAG: u8 = NodeKind::Internal as u8;
}

/// Presence bits of the optional fields of an internal record value. A clear bit
/// means the field is absent: absent child means missing subtree, absent minimum
/// means +infinity. The payload bytes of absent fields are written zeroed and
/// ignored by readers, so no sentinel values are burned.
mod record_flags {
    /// Internal minimum present.
    pub(super) const MINIMUM: u8 = 1 << 0;
    /// Boundary value present.
    pub(super) const BOUNDARY: u8 = 1 << 1;
    /// Left child version present.
    pub(super) const LEFT: u8 = 1 << 2;
    /// Right child version present.
    pub(super) const RIGHT: u8 = 1 << 3;
}

/// Presence bits of the optional fields of a version-metadata value.
mod metadata_flags {
    /// Anchor version present.
    pub(super) const INHERITED_VERSION: u8 = 1 << 0;
    /// Root version present.
    pub(super) const ROOT: u8 = 1 << 1;
}

/// Leaf record value: `kind(1) | minimum(|W|) | value(|V|)`, all fields
/// byte-aligned, so the `#[repr(C)]` layout is fixed and padding-free: 17 bytes
/// at the test instantiation (`u64`/`i64`), 58 at production (`Hash`/`SignedWork`).
#[derive(TryFromBytes, IntoBytes, KnownLayout, Immutable, Unaligned, Clone, Copy, Debug)]
#[repr(C)]
pub(crate) struct LeafWire<W, V> {
    /// Kind discriminant; always [`NodeKind::Leaf`].
    kind: NodeKind,
    /// Minimum (and only) score of the leaf.
    minimum: W,
    /// Leaf value.
    value: V,
}

/// Internal record value: `kind(1) | flags(1) | minimum(|W|) | pending_addition(|W|)
/// | boundary(|V|) | left_version(8 BE) | right_version(8 BE)`, all fields
/// byte-aligned: 42 bytes at the test instantiation, 100 at production. Optional
/// fields ride the [`record_flags`] presence bitmap; absent payloads are written
/// zeroed and ignored on read.
#[derive(TryFromBytes, IntoBytes, KnownLayout, Immutable, Unaligned, Clone, Copy, Debug)]
#[repr(C)]
pub(crate) struct InternalWire<W, V> {
    /// Kind discriminant; always [`NodeKind::Internal`].
    kind: NodeKind,
    /// Presence bits of the optional fields ([`record_flags`]).
    flags: u8,
    /// Subtree minimum; ignored unless `MINIMUM` is set (clear = +infinity).
    minimum: W,
    /// Lazy addition owed to the whole subtree.
    pending_addition: W,
    /// Value at the last position of the left half; ignored unless `BOUNDARY` is set.
    boundary: V,
    /// Version of the left child at `(h-1, 2j)`; ignored unless `LEFT` is set.
    left_version: U64,
    /// Version of the right child at `(h-1, 2j+1)`; ignored unless `RIGHT` is set.
    right_version: U64,
}

/// Version-metadata value: `flags(1) | inherited_version(8 BE) | root_version(8 BE)
/// | root_height(2 BE) | blue_count(8 BE)` = 27 bytes at every instantiation.
/// Optional fields ride the [`metadata_flags`] presence bitmap.
#[derive(TryFromBytes, IntoBytes, KnownLayout, Immutable, Unaligned, Clone, Copy, Debug)]
#[repr(C)]
pub(crate) struct VersionMetadataWire {
    /// Presence bits of the optional fields ([`metadata_flags`]).
    flags: u8,
    /// Version this state extends; ignored unless `INHERITED_VERSION` is set.
    inherited_version: U64,
    /// Version of the root record; ignored unless `ROOT` is set.
    root_version: U64,
    /// Height of the root.
    root_height: U16,
    /// Number of leaves, inherited ones included.
    blue_count: U64,
}

/// Owned wire encoding of one node record: the fixed-layout leaf or internal
/// form, handing the writer its exact byte slice without allocation.
pub(crate) enum NodeWire<W, V> {
    /// Wire form of a leaf record.
    Leaf(LeafWire<W, V>),
    /// Wire form of an internal record.
    Internal(InternalWire<W, V>),
}

impl<W: IntoBytes + Immutable + Unaligned, V: IntoBytes + Immutable + Unaligned> NodeWire<W, V> {
    /// Wire bytes of the encoded record; writers persist exactly these.
    pub(crate) fn as_bytes(&self) -> &[u8] {
        match self {
            NodeWire::Leaf(wire) => wire.as_bytes(),
            NodeWire::Internal(wire) => wire.as_bytes(),
        }
    }
}

/// Wire form of an optional field: present values encode their payload, absent
/// ones write zeroes (readers ignore the payload when the flag bit is clear).
fn opt_wire<X, W: FromZeros>(field: &Option<X>, encode: impl FnOnce(&X) -> W) -> W {
    field.as_ref().map(encode).unwrap_or_else(W::new_zeroed)
}

/// Encode a node record into its fixed-layout wire form.
pub(crate) fn encode_node<T: ValueWire, S: ScoreWire>(record: &NodeRecord<T, S>) -> NodeWire<S::Wire, T::Wire> {
    match record {
        NodeRecord::Leaf { minimum, value } => {
            NodeWire::Leaf(LeafWire { kind: NodeKind::Leaf, minimum: minimum.to_wire(), value: T::to_wire(value) })
        }
        NodeRecord::Internal { minimum, pending_addition, boundary, left_version, right_version } => {
            let mut flags = 0;
            if minimum.is_some() {
                flags |= record_flags::MINIMUM;
            }
            if boundary.is_some() {
                flags |= record_flags::BOUNDARY;
            }
            if left_version.is_some() {
                flags |= record_flags::LEFT;
            }
            if right_version.is_some() {
                flags |= record_flags::RIGHT;
            }
            NodeWire::Internal(InternalWire {
                kind: NodeKind::Internal,
                flags,
                minimum: opt_wire(minimum, S::to_wire),
                pending_addition: pending_addition.to_wire(),
                boundary: opt_wire(boundary, T::to_wire),
                left_version: U64::new(left_version.unwrap_or(0)),
                right_version: U64::new(right_version.unwrap_or(0)),
            })
        }
    }
}

/// Decode a node record from its wire bytes: prefix-parse the known revision and
/// ignore any trailing bytes (append-only trailing-field evolution, so a newer
/// build may grow the record). Errors describe the layout fault; callers add the
/// key coordinates.
pub(crate) fn decode_node<T: ValueWire, S: ScoreWire>(bytes: &[u8]) -> Result<NodeRecord<T, S>, String> {
    let Some(&tag) = bytes.first() else { return Err("empty node record".to_string()) };
    match tag {
        NodeKind::LEAF_TAG => {
            let (wire, _tail) = LeafWire::<S::Wire, T::Wire>::try_read_from_prefix(bytes).map_err(|e| format!("leaf record: {e}"))?;
            Ok(NodeRecord::Leaf { minimum: S::from_wire(&wire.minimum), value: T::from_wire(&wire.value) })
        }
        NodeKind::INTERNAL_TAG => {
            let (wire, _tail) =
                InternalWire::<S::Wire, T::Wire>::try_read_from_prefix(bytes).map_err(|e| format!("internal record: {e}"))?;
            Ok(NodeRecord::Internal {
                minimum: (wire.flags & record_flags::MINIMUM != 0).then(|| S::from_wire(&wire.minimum)),
                pending_addition: S::from_wire(&wire.pending_addition),
                boundary: (wire.flags & record_flags::BOUNDARY != 0).then(|| T::from_wire(&wire.boundary)),
                left_version: (wire.flags & record_flags::LEFT != 0).then(|| wire.left_version.get()),
                right_version: (wire.flags & record_flags::RIGHT != 0).then(|| wire.right_version.get()),
            })
        }
        other => Err(format!("invalid node kind byte {other}")),
    }
}

/// Encode published-state metadata into its fixed-layout wire form.
pub(crate) fn encode_metadata(metadata: &VersionMetadata) -> VersionMetadataWire {
    let mut flags = 0;
    if metadata.inherited_version.is_some() {
        flags |= metadata_flags::INHERITED_VERSION;
    }
    if metadata.root_version.is_some() {
        flags |= metadata_flags::ROOT;
    }
    VersionMetadataWire {
        flags,
        inherited_version: U64::new(metadata.inherited_version.unwrap_or(0)),
        root_version: U64::new(metadata.root_version.unwrap_or(0)),
        root_height: U16::new(metadata.root_height),
        blue_count: U64::new(metadata.blue_count),
    }
}

/// Decode published-state metadata from its wire bytes, prefix-parsing the known
/// revision like [`decode_node`]. Errors describe the layout fault; callers add
/// the key coordinates.
pub(crate) fn decode_metadata(bytes: &[u8]) -> Result<VersionMetadata, String> {
    let (wire, _tail) = VersionMetadataWire::try_read_from_prefix(bytes).map_err(|e| format!("version metadata: {e}"))?;
    Ok(VersionMetadata {
        inherited_version: (wire.flags & metadata_flags::INHERITED_VERSION != 0).then(|| wire.inherited_version.get()),
        root_version: (wire.flags & metadata_flags::ROOT != 0).then(|| wire.root_version.get()),
        root_height: wire.root_height.get(),
        blue_count: wire.blue_count.get(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // TODO(UMC TESTS): Restore key layout, signed work and invalid encoding cases from 5072630bf.

    /// The production instantiation (`T = Hash`, `S = SignedWork`) round-trips
    /// leaf and internal records at the pinned 58/100-byte sizes.
    #[test]
    fn production_instantiation_roundtrip() {
        let hash = Hash::from_bytes([0xA5; 32]);
        let leaf = NodeRecord::Leaf { minimum: SignedWork::from(Uint192::from_u64(42)), value: hash };
        let encoded = encode_node(&leaf);
        assert_eq!(encoded.as_bytes().len(), 58);
        assert_eq!(decode_node::<Hash, SignedWork>(encoded.as_bytes()).unwrap(), leaf);
        let internal = NodeRecord::Internal {
            minimum: Some(SignedWork::zero() - SignedWork::from(Uint192::from_u64(3))),
            pending_addition: SignedWork::from(Uint192([1, 2, 3])),
            boundary: Some(hash),
            left_version: Some(9),
            right_version: None,
        };
        let encoded = encode_node(&internal);
        assert_eq!(encoded.as_bytes().len(), 100);
        assert_eq!(decode_node::<Hash, SignedWork>(encoded.as_bytes()).unwrap(), internal);
    }
}

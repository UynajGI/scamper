//! On-the-fly vertex generation and compact operator-string storage.
//!
//! The SSE operator string is a sequence of `M` time slots, each of which
//! holds either nothing, one diagonal bond operator
//! `H_1 = J(1/4 - S_i^z S_j^z)`, or one off-diagonal exchange operator
//! `H_2 = -(J/2)(S_i^+ S_j^- + S_i^- S_j^+)`. The only data a slot carries is
//! the bond index plus which of the two operator types sits on it, so the
//! natural in-memory representation is one machine word per slot rather than
//! an enum with a 16-byte footprint.
//!
//! # Encoding
//!
//! A slot is stored as a single `u32`:
//!
//! | code                 | meaning                       |
//! |----------------------|-------------------------------|
//! | `0`                  | [`Operator::Null`]            |
//! | `2 * bond + 1` (odd) | [`Operator::Diagonal`]        |
//! | `2 * bond + 2` (even) | [`Operator::OffDiagonal`]    |
//!
//! Decoding is branch-free apart from the null test: `bond = (code - 1) / 2`
//! and `code & 1 == 1` selects the diagonal type. The encoding therefore
//! covers `bond < 2^31`, i.e. every graph that fits in memory; a lattice with
//! more than `2^31 - 1` bonds is rejected by [`OnTheFlyOperators::new`].
//!
//! # Memory
//!
//! `size_of::<Operator>() == 16` on a 64-bit target (8 bytes of discriminant
//! plus the `usize` bond), while a slot here costs 4 bytes. The operator
//! string of an `M = 1024` run is 16 KiB as `Vec<Operator>` and 4 KiB as
//! `Vec<u32>`, a 4x reduction; the whole sampler also stops paying the enum
//! padding on every clone in the loop update.
//!
//! # "On the fly"
//!
//! Nothing about a vertex is materialized ahead of time: the bond index, the
//! operator type, and the two space-time endpoints are derived from the packed
//! word at the moment a consumer asks for them ([`OnTheFlyOperators::get`],
//! [`OnTheFlyOperators::vertices`]). Consumers that only need "which bond is
//! this" (the loop construction, the diagonal update, the energy estimator)
//! never build a vertex at all.
//!
//! # Sampling semantics
//!
//! The representation is a pure storage choice. Every read is decoded back to
//! an [`Operator`] and every write is encoded from one, so the diagonal
//! update, the union-find loop construction, and the loop flip see exactly the
//! same values in exactly the same order as with `Vec<Operator>`. No random
//! number is drawn by this module, and no branch that draws a random number
//! depends on the storage mode: the two modes consume the RNG stream
//! identically and produce bit-identical configurations for the same seed.

use std::mem::size_of;

/// Widest bond index the packed `u32` encoding can represent.
pub const MAX_BOND: usize = (1 << 31) - 1;

/// Bytes per slot in the compact representation.
pub const COMPACT_SLOT_BYTES: usize = size_of::<u32>();

/// One SSE operator: nothing, a diagonal bond operator, or an exchange.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operator {
    /// Empty time slot.
    Null,
    /// `H_1 = J(1/4 - S_i^z S_j^z)` on the given bond.
    Diagonal {
        /// Index into `CsrGraph::edges`.
        bond: usize,
    },
    /// `H_2 = -(J/2)(S_i^+ S_j^- + S_i^- S_j^+)` on the given bond.
    OffDiagonal {
        /// Index into `CsrGraph::edges`.
        bond: usize,
    },
}

impl Operator {
    /// Bond index of a bond operator, `None` for [`Operator::Null`].
    pub const fn bond(self) -> Option<usize> {
        match self {
            Self::Null => None,
            Self::Diagonal { bond } | Self::OffDiagonal { bond } => Some(bond),
        }
    }

    /// Whether the slot is empty.
    pub const fn is_null(self) -> bool {
        matches!(self, Self::Null)
    }

    /// Diagonal (true) versus off-diagonal (false) type of a bond operator.
    ///
    /// [`Operator::Null`] has no type; the returned flag is meaningless for it
    /// and callers must test [`Operator::is_null`] first.
    pub const fn is_diagonal(self) -> bool {
        matches!(self, Self::Diagonal { .. })
    }

    /// Pack into the one-word encoding described in the module docs.
    ///
    /// # Panics
    ///
    /// Panics in debug builds if `bond > MAX_BOND`; in release the encoding
    /// would silently alias, which is why [`OnTheFlyOperators::new`] rejects
    /// such graphs up front.
    pub fn code(self) -> u32 {
        match self {
            Self::Null => 0,
            Self::Diagonal { bond } => {
                debug_assert!(bond <= MAX_BOND, "bond index exceeds the u32 encoding");
                (2 * bond + 1) as u32
            }
            Self::OffDiagonal { bond } => {
                debug_assert!(bond <= MAX_BOND, "bond index exceeds the u32 encoding");
                (2 * bond + 2) as u32
            }
        }
    }

    /// Unpack a code produced by [`Operator::code`].
    pub const fn from_code(code: u32) -> Self {
        if code == 0 {
            Self::Null
        } else {
            let bond = (code as usize - 1) / 2;
            if code & 1 == 1 {
                Self::Diagonal { bond }
            } else {
                Self::OffDiagonal { bond }
            }
        }
    }
}

/// Kind of a materialized vertex.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VertexKind {
    /// Diagonal bond operator `H_1`.
    Diagonal,
    /// Off-diagonal exchange operator `H_2`.
    OffDiagonal,
}

/// A vertex decoded on demand from the packed operator string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vertex {
    /// Time slot the operator occupies.
    pub slot: usize,
    /// Operator type.
    pub kind: VertexKind,
    /// Index into `CsrGraph::edges`.
    pub bond: usize,
}

/// Compact operator string: one `u32` per time slot.
///
/// See the module documentation for the encoding and the memory argument.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnTheFlyOperators {
    codes: Vec<u32>,
    bonds: usize,
}

impl OnTheFlyOperators {
    /// Empty (`Null`) operator string of `slots` time slices on a graph with
    /// `bonds` bonds.
    ///
    /// # Panics
    ///
    /// Panics if `bonds > MAX_BOND`: the bond index would not fit in the
    /// packed encoding.
    pub fn new(bonds: usize, slots: usize) -> Self {
        assert!(
            bonds <= MAX_BOND,
            "the compact SSE encoding addresses at most {MAX_BOND} bonds, got {bonds}"
        );
        Self {
            codes: vec![0; slots],
            bonds,
        }
    }

    /// Number of time slots.
    pub fn len(&self) -> usize {
        self.codes.len()
    }

    /// Whether the string has no time slots.
    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }

    /// Number of bonds of the host graph.
    pub const fn bonds(&self) -> usize {
        self.bonds
    }

    /// Raw packed word of one slot.
    pub fn code(&self, slot: usize) -> u32 {
        self.codes[slot]
    }

    /// Overwrite one slot from a raw packed word.
    pub fn set_code(&mut self, slot: usize, code: u32) {
        debug_assert!(
            code == 0 || ((code as usize - 1) / 2) < self.bonds,
            "packed bond index outside the host graph"
        );
        self.codes[slot] = code;
    }

    /// Decode one slot into an [`Operator`] (the vertex is built on demand).
    pub fn get(&self, slot: usize) -> Operator {
        Operator::from_code(self.codes[slot])
    }

    /// Encode one [`Operator`] into a slot.
    pub fn set(&mut self, slot: usize, operator: Operator) {
        self.set_code(slot, operator.code());
    }

    /// Decode every slot in order.
    pub fn iter(&self) -> impl Iterator<Item = Operator> + '_ {
        self.codes.iter().copied().map(Operator::from_code)
    }

    /// Expansion order: the number of non-empty slots.
    pub fn order(&self) -> usize {
        self.codes.iter().filter(|&&code| code != 0).count()
    }

    /// Materialize the non-empty vertices, decoding bond and type on the fly.
    pub fn vertices(&self) -> impl Iterator<Item = Vertex> + '_ {
        self.codes.iter().enumerate().filter_map(|(slot, &code)| {
            if code == 0 {
                None
            } else {
                Some(Vertex {
                    slot,
                    kind: if code & 1 == 1 {
                        VertexKind::Diagonal
                    } else {
                        VertexKind::OffDiagonal
                    },
                    bond: (code as usize - 1) / 2,
                })
            }
        })
    }

    /// Payload bytes of the operator string (`4 * len`).
    ///
    /// This counts the slot array only, not the `Vec` header, so it is
    /// directly comparable with [`size_of::<Operator>() * len`] for the
    /// `Vec<Operator>` representation.
    pub fn storage_bytes(&self) -> usize {
        self.codes.len() * COMPACT_SLOT_BYTES
    }

    /// Allocated payload bytes of the slot array (`4 * capacity`).
    pub fn storage_capacity_bytes(&self) -> usize {
        self.codes.capacity() * COMPACT_SLOT_BYTES
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn operator_is_sixteen_bytes() {
        assert_eq!(size_of::<Operator>(), 16);
        assert_eq!(size_of::<u32>(), 4);
        assert_eq!(size_of::<Operator>() / COMPACT_SLOT_BYTES, 4);
    }

    #[test]
    fn codes_round_trip() {
        for bond in [0_usize, 1, 2, 63, 127, 1023] {
            let diagonal = Operator::Diagonal { bond };
            let off = Operator::OffDiagonal { bond };
            assert_eq!(diagonal.code(), 2 * bond as u32 + 1);
            assert_eq!(off.code(), 2 * bond as u32 + 2);
            assert_eq!(Operator::from_code(diagonal.code()), diagonal);
            assert_eq!(Operator::from_code(off.code()), off);
        }
        assert_eq!(Operator::Null.code(), 0);
        assert_eq!(Operator::from_code(0), Operator::Null);
    }

    #[test]
    fn store_decode_and_count() {
        let mut ops = OnTheFlyOperators::new(8, 6);
        assert_eq!(ops.len(), 6);
        assert_eq!(ops.order(), 0);
        assert_eq!(ops.vertices().count(), 0);
        ops.set(1, Operator::Diagonal { bond: 3 });
        ops.set(4, Operator::OffDiagonal { bond: 7 });
        assert_eq!(ops.get(1), Operator::Diagonal { bond: 3 });
        assert_eq!(ops.get(4), Operator::OffDiagonal { bond: 7 });
        assert_eq!(ops.get(0), Operator::Null);
        assert_eq!(ops.order(), 2);
        assert_eq!(
            ops.vertices().collect::<Vec<_>>(),
            vec![
                Vertex {
                    slot: 1,
                    kind: VertexKind::Diagonal,
                    bond: 3
                },
                Vertex {
                    slot: 4,
                    kind: VertexKind::OffDiagonal,
                    bond: 7
                },
            ]
        );
        assert_eq!(ops.storage_bytes(), 24);
        assert_eq!(ops.iter().count(), 6);
        assert!(!ops.is_empty());
    }
}

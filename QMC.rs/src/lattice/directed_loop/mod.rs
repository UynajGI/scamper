//! Loop and worldline-cluster samplers for bipartite quantum magnets.
//!
//! This module hosts the continuous-time **loop** family of lattice QMC
//! algorithms. A loop algorithm works in the worldline (permutation) expansion
//! of the partition function and updates it with two ingredient moves:
//!
//! * a **cluster (loop) move** that relabels the local states along a closed
//!   path of the configuration, which is weight-neutral because the expansion
//!   weight does not depend on those labels;
//! * **Metropolis insert/delete moves** for the expansion order, i.e. the
//!   vertices of the worldline configuration.
//!
//! The loop move is what makes the algorithm a loop algorithm rather than a
//! plain worldline Metropolis sampler: it moves arbitrarily many worldline
//! segments at once, which is where the reduced autocorrelation time comes
//! from, and it is the same construction that the directed-loop and
//! operator-loop algorithms use (Evertz 2003, `docs/ref/md/monte-carlo/
//! Evertz - 2003 - The loop algorithm.md`, Sec. 2.7-2.8 and Sec. 3.4;
//! Alet, Wessel & Troyer 2005, `docs/ref/md/monte-carlo/Alet Wessel Troyer -
//! 2005 - Generalized directed loop method for quantum monte carlo
//! simulations (2).md`, Sec. III).
//!
//! The concrete production sampler in this module is
//! [`su_n::SuNLoopSampler`], the SU(N) Heisenberg antiferromagnet
//! `H = J sum_b P_b` in the colour representation.
//!
//! # Relation to the other lattice solvers
//!
//! * [`crate::lattice::worm::WormHeisenbergSampler`] samples the same spin-1/2
//!   model with a different (Trotter-free, operator-list) representation and a
//!   worm in the open sector; the N = 2 limit of [`su_n::SuNLoopSampler`] is
//!   validated against it.
//! * [`crate::lattice::sse_heisenberg`] is the deterministic-loop SSE sampler,
//!   i.e. the same physics on a discrete (Trotterised) time lattice.
//! * The SU(N) loop here has no Trotter error and no truncation: the operator
//!   list length fluctuates.

pub mod mc;
pub mod su_n;

pub use mc::SuNLoop;
pub use su_n::SuNLoopSampler;

//! # QMC.rs — reusable quantum Monte Carlo algorithms
//!
//! QMC.rs is the quantum-physics layer built on Carlo.rs. Carlo.rs owns run
//! scheduling, random seeds, accumulation, error analysis, checkpoint
//! orchestration, and parallel execution. QMC.rs owns representations, sparse
//! operator catalogs, update kernels, and estimators.
//!
//! ## Families
//!
//! - [`lattice`] — continuous-time interaction-expansion directed-loop QMC on
//!   arbitrary CSR adjacency graphs, with arbitrary quantum spin `S`, a
//!   Trotterized transverse-field Ising path-integral solver with Wolff
//!   cluster updates, and a canonical Bose–Hubbard path-integral solver
//!   with an exact small-system kernel.
//! - [`impurity`] — retarded-interaction wormhole QMC, a continuous-time
//!   cluster solver for longitudinal spin-boson impurities, an occupation
//!   worldline solver for cavity-QED models, a CT-INT solver for the
//!   single-impurity Anderson model, and a CT-AUX solver for the same model.
//! - [`variational`] — continuum VMC/DMC and path-integral ground state
//!   (PIGS) behind the [`variational::WaveFunction`] trait. Layer plan:
//!   `research/vmc/DESIGN.md`.
//! - [`capabilities`] — shared numerical capabilities admitted by the rule of
//!   two (currently dense determinant linear algebra).
//! - [`fermion`] — determinant/auxiliary-field family: finite-temperature
//!   Hubbard DQMC, lattice CT-INT, and lattice CT-AUX.
//! - [`steady`] — non-equilibrium/steady-state family: quantum-jump
//!   trajectories for a driven, damped two-level system.
//! - [`analysis`] — post-processing: Maximum Entropy analytic continuation.
//!
//! Families are independent product lines. They share the Carlo.rs hosting
//! contract ([`carlo_rs::MonteCarlo`], [`carlo_rs::FromParams`],
//! [`carlo_rs::Scheduler`]) plus the topology type [`graph::CsrGraph`] and the
//! small kernel contract in [`algorithm`]. They do not share state
//! representations, update kernels, or measurement types.
//!
//! ## Getting started
//!
//! ```
//! use carlo_rs::RayonBackend;
//! use qmc_rs::prelude::*;
//!
//! let mut params = Params::new();
//! params.set("beta", 2.0);
//! params.set("model", "heisenberg");
//! params.set("topology", "square");
//! params.set("L", 4);
//! params.set("two_s", 1);
//! params.set("J", 1.0);
//!
//! let config = RunConfig {
//!     thermalization_sweeps: 10,
//!     measurement_sweeps: 20,
//!     binsize: 5,
//!     base_seed: 7,
//!     ..Default::default()
//! };
//! let results = Scheduler::new(RayonBackend::new(1), config)
//!     .run_one::<LatticeQmc>(&params);
//! assert!(results.get("EnergyPerSite").is_some());
//! ```
//!
//! [`carlo_rs::RayonBackend`] is re-exported from Carlo.rs; add
//! `use carlo_rs::RayonBackend;` in runnable code.

mod adapters;
pub mod algorithm;
pub mod analysis;
pub mod capabilities;
pub mod controlled_limits;
pub mod diagrammatic;
pub mod extension;
pub mod fermion;
pub mod graph;
pub mod impurity;
pub mod lattice;
pub mod prelude;
pub mod quantum;
pub mod sampling_analysis;
pub mod spectral_analysis;
pub mod steady;
pub mod thermal;
pub mod variational;

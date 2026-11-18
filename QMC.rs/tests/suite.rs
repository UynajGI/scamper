//! QMC.rs integration test suite.
//!
//! Each module lives in a subdirectory and is wired via explicit `#[path]`
//! attributes so the directory tree mirrors the test taxonomy without
//! requiring `mod.rs` files.

// ── Shared seed management for multi-seed z-score tests ──────────────────

#[path = "zscore_seeds.rs"]
mod zscore_seeds;

#[path = "diagrammatic/cdet.rs"]
mod diagrammatic_cdet;
#[path = "diagrammatic/ep_ctint.rs"]
mod diagrammatic_ep_ctint;
#[path = "diagrammatic/quasi_mc.rs"]
mod diagrammatic_quasi_mc;
#[path = "diagrammatic/second_order.rs"]
mod diagrammatic_second_order;

// ── Analysis — Maximum Entropy continuation ──────────────────────────────

#[path = "analysis/continuation.rs"]
mod analysis_continuation;

// ── Lattice — continuous-time lattice QMC ────────────────────────────────

#[path = "lattice/boson_pimc.rs"]
mod lattice_boson_pimc;
#[path = "lattice/lattice_continuous.rs"]
mod lattice_continuous;
#[path = "lattice/custom_model.rs"]
mod lattice_custom_model;
#[path = "lattice/lattice_ed.rs"]
mod lattice_ed;
#[path = "lattice/lattice_ergodicity.rs"]
mod lattice_ergodicity;
#[path = "lattice/gutzwiller.rs"]
mod lattice_gutzwiller;
#[path = "lattice/lattice_limits.rs"]
mod lattice_limits;
#[path = "lattice/loop_su_n.rs"]
mod lattice_loop_su_n;
#[path = "lattice/nqs.rs"]
mod lattice_nqs;
#[path = "lattice/pimc.rs"]
mod lattice_pimc;
#[path = "lattice/scaling.rs"]
mod lattice_scaling;
#[path = "lattice/lattice_scattering_generic_s.rs"]
mod lattice_scattering_generic_s;
#[path = "lattice/lattice_spin1.rs"]
mod lattice_spin1;
#[path = "lattice/sse.rs"]
mod lattice_sse;
#[path = "lattice/sse_heisenberg.rs"]
mod lattice_sse_heisenberg;
#[path = "lattice/sse_on_the_fly.rs"]
mod lattice_sse_on_the_fly;
#[path = "lattice/sse_parallel_loop.rs"]
mod lattice_sse_parallel_loop;
#[path = "lattice/tfim_ct.rs"]
mod lattice_tfim_ct;
#[path = "lattice/worm.rs"]
mod lattice_worm;
#[path = "lattice/lattice_zscore.rs"]
mod lattice_zscore;
#[path = "lattice/worm_heisenberg.rs"]
mod worm_heisenberg;

// ── Impurity — spin-boson wormhole QMC ───────────────────────────────────

#[path = "impurity/cluster_ergodicity.rs"]
mod cluster_ergodicity;
#[path = "impurity/cluster_ergodicity_ed.rs"]
mod cluster_ergodicity_ed;
#[path = "impurity/cluster_multimode.rs"]
mod cluster_multimode;
#[path = "impurity/cross_solver.rs"]
mod cross_solver;
#[path = "impurity/cross_solver_cluster.rs"]
mod cross_solver_cluster;
#[path = "impurity/cross_solver_numerical.rs"]
mod cross_solver_numerical;
#[path = "impurity/dmft.rs"]
mod dmft;
#[path = "impurity/ctaux.rs"]
mod impurity_ctaux;
#[path = "impurity/cthyb.rs"]
mod impurity_cthyb;
#[path = "impurity/ctint.rs"]
mod impurity_ctint;

#[path = "impurity/kanamori_low_temperature.rs"]
mod impurity_kanamori_low_temperature;

#[path = "impurity/dressed_second_order.rs"]
mod impurity_dressed_second_order;
#[path = "impurity/ergodicity.rs"]
mod impurity_ergodicity;
#[path = "impurity/inchworm.rs"]
mod impurity_inchworm;
#[path = "impurity/sign_stabilization.rs"]
mod impurity_sign_stabilization;
#[path = "impurity/occupation.rs"]
mod occupation;
#[path = "impurity/occupation_detailed_balance.rs"]
mod occupation_detailed_balance;
#[path = "impurity/occupation_ergodicity.rs"]
mod occupation_ergodicity;
#[path = "impurity/physics.rs"]
mod physics;
#[path = "impurity/rabi_long.rs"]
mod rabi_long;
#[path = "impurity/rabi_qpt.rs"]
mod rabi_qpt;
#[path = "impurity/thread_count.rs"]
mod thread_count;
#[path = "impurity/wormhole.rs"]
mod wormhole;
#[path = "impurity/wormhole_interacting_ed.rs"]
mod wormhole_interacting_ed;

// ── Fermion — determinant / auxiliary-field QMC ──────────────────────────

#[path = "fermion/afqmc.rs"]
mod fermion_afqmc;
#[path = "fermion/ctaux.rs"]
mod fermion_ctaux;
#[path = "fermion/ctint.rs"]
mod fermion_ctint;
#[path = "fermion/dqmc.rs"]
mod fermion_dqmc;

// ── Steady — non-equilibrium quantum-jump Monte Carlo (F6) ───────────────

#[path = "steady/two_level.rs"]
mod steady_two_level;

#[path = "steady/keldysh.rs"]
mod steady_keldysh;
#[path = "steady/trajectory.rs"]
mod steady_trajectory;

// Release-only: the literature audit solves full contours and needs an
// optimised build; debug runs of this file are compiled out.
#[path = "steady/keldysh_literature.rs"]
mod steady_keldysh_literature;

// ── Variational — continuum VMC (L0) ─────────────────────────────────────

#[path = "variational/correlated.rs"]
mod variational_correlated;
#[path = "variational/dmc.rs"]
mod variational_dmc;
#[path = "variational/excited.rs"]
mod variational_excited;
#[path = "variational/fixed_node.rs"]
mod variational_fixed_node;
#[path = "variational/gfmc.rs"]
mod variational_gfmc;
#[path = "variational/machine_precision.rs"]
mod variational_machine_precision;
#[path = "variational/optimizer.rs"]
mod variational_optimizer;
#[path = "variational/pigs.rs"]
mod variational_pigs;
#[path = "variational/software.rs"]
mod variational_software;
#[path = "variational/statistical.rs"]
mod variational_statistical;
#[path = "variational/valence_bond.rs"]
mod variational_valence_bond;

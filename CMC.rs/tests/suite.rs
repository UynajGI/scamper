//! CMC.rs integration test suite.
//!
//! Each module lives in a subdirectory and is wired via explicit `#[path]`
//! attributes so the directory tree mirrors the test taxonomy without
//! requiring `mod.rs` files.

// ── Algebra — deterministic math correctness ─────────────────────────────

#[path = "algebra/model_smoke.rs"]
mod model_smoke;
#[path = "algebra/sampling_core.rs"]
mod sampling_core;
#[path = "algebra/statistical_correctness.rs"]
mod statistical_correctness;

// ── Balance — Markov chain detailed-balance checks ───────────────────────

#[path = "balance/detailed_balance.rs"]
mod detailed_balance;

// ── Exact — exact enumeration / analytical reference solutions ───────────

#[path = "exact/classic_models.rs"]
mod classic_models;
#[path = "exact/onsager.rs"]
mod onsager;

// ── Integration — algorithm-level Monte Carlo tests ──────────────────────

#[path = "integration/checkpoint.rs"]
mod checkpoint;
#[path = "integration/dynamics_stage6.rs"]
mod dynamics_stage6;
#[path = "integration/generalized_stage4.rs"]
mod generalized_stage4;
#[path = "integration/particle_core.rs"]
mod particle_core;
#[path = "integration/particle_metropolis.rs"]
mod particle_metropolis;
#[path = "integration/particle_stage3.rs"]
mod particle_stage3;
#[path = "integration/usage.rs"]
mod usage;
#[path = "integration/worm_stage5.rs"]
mod worm_stage5;

// ── Physics — deterministic exact validation (was physics_validation.rs) ─

#[path = "physics/achlioptas_process.rs"]
mod achlioptas_process;
#[path = "physics/anisotropic.rs"]
mod anisotropic;
#[path = "physics/bkl_gillespie_equilibrium.rs"]
mod bkl_gillespie_equilibrium;
#[path = "physics/boolean_percolation.rs"]
mod boolean_percolation;
#[path = "physics/bootstrap_percolation.rs"]
mod bootstrap_percolation;
#[path = "physics/checkpoint_grid.rs"]
mod checkpoint_grid;
#[path = "physics/common.rs"]
mod common;
#[path = "physics/connectivity.rs"]
mod connectivity;
#[path = "physics/continuous_cross_solver.rs"]
mod continuous_cross_solver;
#[path = "physics/continuous_spins.rs"]
mod continuous_spins;
#[path = "physics/continuum_pairs.rs"]
mod continuum_pairs;
#[path = "physics/continuum_winding.rs"]
mod continuum_winding;
#[path = "physics/directed_analysis.rs"]
mod directed_analysis;
#[path = "physics/directed_process.rs"]
mod directed_process;
#[path = "physics/dynamics_exact.rs"]
mod dynamics_exact;
#[path = "physics/edwards_sokal.rs"]
mod edwards_sokal;
#[path = "physics/energy_moments.rs"]
mod energy_moments;
#[path = "physics/ergodicity.rs"]
mod ergodicity;
#[path = "physics/ergodicity_extended.rs"]
mod ergodicity_extended;
#[path = "physics/event_chain_eos.rs"]
mod event_chain_eos;
#[path = "physics/external_bonds.rs"]
mod external_bonds;
#[path = "physics/first_passage.rs"]
mod first_passage;
#[path = "physics/first_passage_observables.rs"]
mod first_passage_observables;
#[path = "physics/first_passage_shape.rs"]
mod first_passage_shape;
#[path = "physics/fss_brackets.rs"]
mod fss_brackets;
#[path = "physics/generalized_exact.rs"]
mod generalized_exact;
#[path = "physics/gibbs.rs"]
mod gibbs;
#[path = "physics/heat_bath_exact.rs"]
mod heat_bath_exact;
#[path = "physics/hybrid_compositions.rs"]
mod hybrid_compositions;
#[cfg(feature = "hypergraph")]
#[path = "physics/hypergraph.rs"]
mod hypergraph;
#[path = "physics/incremental_process.rs"]
mod incremental_process;
#[path = "physics/input_validation.rs"]
mod input_validation;
#[path = "physics/invasion_percolation.rs"]
mod invasion_percolation;
#[path = "physics/kawasaki_exact.rs"]
mod kawasaki_exact;
#[path = "physics/kcore_percolation.rs"]
mod kcore_percolation;
#[path = "physics/lattice_exact.rs"]
mod lattice_exact;
#[path = "physics/long_convergence.rs"]
mod long_convergence;
#[path = "physics/long_range.rs"]
mod long_range;
#[path = "physics/long_range_diameter.rs"]
mod long_range_diameter;
#[path = "physics/long_range_distances.rs"]
mod long_range_distances;
#[path = "physics/molecule_equilibrium.rs"]
mod molecule_equilibrium;
#[path = "physics/molecule_external_field.rs"]
mod molecule_external_field;
#[path = "physics/multicanonical_exact.rs"]
mod multicanonical_exact;
#[path = "physics/multilayer.rs"]
mod multilayer;
#[path = "physics/multispin_cross_solver.rs"]
mod multispin_cross_solver;
#[path = "physics/observables_exact.rs"]
mod observables_exact;
#[path = "physics/over_relaxation.rs"]
mod over_relaxation;
#[path = "physics/p2_remaining.rs"]
mod p2_remaining;
#[path = "physics/p2_validation.rs"]
mod p2_validation;
#[path = "physics/particle_zscore.rs"]
mod particle_zscore;
#[path = "physics/particles_exact.rs"]
mod particles_exact;
#[path = "physics/percolation.rs"]
mod percolation;
#[path = "physics/percolation_attack.rs"]
mod percolation_attack;
#[path = "physics/percolation_components.rs"]
mod percolation_components;
#[path = "physics/percolation_correlated.rs"]
mod percolation_correlated;
#[path = "physics/percolation_custom_observable.rs"]
mod percolation_custom_observable;
#[path = "physics/percolation_heterogeneous.rs"]
mod percolation_heterogeneous;
#[path = "physics/percolation_heterogeneous_zscore.rs"]
mod percolation_heterogeneous_zscore;
#[path = "physics/percolation_law_extension.rs"]
mod percolation_law_extension;
#[path = "physics/percolation_law_zscore.rs"]
mod percolation_law_zscore;
#[path = "physics/percolation_multiplex_bracket.rs"]
mod percolation_multiplex_bracket;
#[path = "physics/percolation_network.rs"]
mod percolation_network;
#[path = "physics/percolation_network_input.rs"]
mod percolation_network_input;
#[cfg(feature = "io")]
#[path = "physics/percolation_network_io.rs"]
mod percolation_network_io;
#[path = "physics/percolation_policy_extension.rs"]
mod percolation_policy_extension;
#[path = "physics/percolation_potts_phase.rs"]
mod percolation_potts_phase;
#[path = "physics/percolation_process_policy_extension.rs"]
mod percolation_process_policy_extension;
#[path = "physics/percolation_scan.rs"]
mod percolation_scan;
#[path = "physics/percolation_scan_heterogeneous.rs"]
mod percolation_scan_heterogeneous;
#[path = "physics/percolation_spec.rs"]
mod percolation_spec;
#[path = "physics/percolation_sweeny.rs"]
mod percolation_sweeny;
#[cfg(feature = "temporal")]
#[path = "physics/percolation_temporal.rs"]
mod percolation_temporal;
#[path = "physics/percolation_winding.rs"]
mod percolation_winding;
#[path = "physics/percolation_zscore.rs"]
mod percolation_zscore;
#[path = "physics/potts_exact.rs"]
mod potts_exact;
#[path = "physics/random_cluster_q1.rs"]
mod random_cluster_q1;
#[path = "physics/spin_glass.rs"]
mod spin_glass;
#[path = "physics/statistical_regression.rs"]
mod statistical_regression;
#[path = "physics/sw_continuous.rs"]
mod sw_continuous;
#[cfg(feature = "temporal")]
#[path = "physics/temporal_schedule.rs"]
mod temporal_schedule;
#[path = "physics/topology_directed.rs"]
mod topology_directed;
#[path = "physics/topology_view.rs"]
mod topology_view;
#[path = "physics/transition.rs"]
mod transition;
#[path = "physics/transition_balance.rs"]
mod transition_balance;
#[path = "physics/usage_exact.rs"]
mod usage_exact;
#[path = "physics/wang_landau_binned.rs"]
mod wang_landau_binned;
#[path = "physics/wang_landau_convergence.rs"]
mod wang_landau_convergence;
#[path = "physics/worm_exact.rs"]
mod worm_exact;
#[path = "physics/worm_multi_component.rs"]
mod worm_multi_component;
#[path = "physics/zscore_extended.rs"]
mod zscore_extended;
#[path = "physics/zscore_validation.rs"]
mod zscore_validation;

//! Worm validation against exact enumeration of the space-time Ising model.

use carlo_rs::{Params, RayonBackend, RunConfig, Scheduler};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::{PimcTfimModel, WormTfim, WormTfimSampler};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Exact `<sigma_tail sigma_v>` of the classical space-time Ising model.
fn exact_classical_correlation(
    model: &PimcTfimModel,
    tail_slice: usize,
    tail_site: usize,
) -> Vec<f64> {
    let slices = model.slices();
    let sites = model.site_count();
    let vertices = slices * sites;
    assert!(
        vertices <= 20,
        "exhaustive enumeration needs a small lattice"
    );
    let tail = tail_slice * sites + tail_site;
    let space = model.space_coupling();
    let time = model.time_coupling();
    let mut partition = 0.0;
    let mut correlations = vec![0.0; vertices];
    for bits in 0..(1u32 << vertices) {
        let spin = |vertex: usize| -> f64 {
            if (bits >> vertex) & 1 == 1 {
                1.0
            } else {
                -1.0
            }
        };
        let mut spatial = 0.0;
        for slice in 0..slices {
            for edge in model.graph().edges() {
                spatial += spin(slice * sites + edge.source) * spin(slice * sites + edge.target);
            }
        }
        let mut temporal = 0.0;
        for slice in 0..slices {
            for site in 0..sites {
                temporal +=
                    spin(slice * sites + site) * spin(((slice + 1) % slices) * sites + site);
            }
        }
        let weight = (space * spatial + time * temporal).exp();
        partition += weight;
        let tail_spin = spin(tail);
        for (vertex, correlation) in correlations.iter_mut().enumerate() {
            *correlation += weight * tail_spin * spin(vertex);
        }
    }
    for correlation in &mut correlations {
        *correlation /= partition;
    }
    correlations
}

fn assert_worm_matches_exact(graph: CsrGraph, slices: usize, seed: u64) {
    let model = PimcTfimModel::new(graph, 1.0, 1.0, 2.0, slices).expect("model");
    let exact = exact_classical_correlation(&model, 0, 0);
    let (slices, sites) = (model.slices(), model.site_count());
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = WormTfimSampler::new(model, 0, 0).expect("sampler");
    for _ in 0..200 {
        sampler.sweep(&mut rng);
    }
    sampler.reset_measurements();
    for _ in 0..5_000 {
        sampler.sweep(&mut rng);
    }
    for slice in 0..slices {
        for site in 0..sites {
            let measured = sampler.green(slice, site);
            let expected = exact[slice * sites + site];
            assert!(
                (measured - expected).abs() < 0.06,
                "G({slice}, {site}) {measured} vs exact {expected}"
            );
        }
    }
    assert!(
        sampler.closed_fraction() > 0.0,
        "the closed reference sector must be visited"
    );
    assert!(sampler.acceptance() > 0.0);
}

#[test]
fn worm_green_matches_exact_space_time_ising() {
    // Uniform-degree lattice and an open chain with lower-degree endpoints
    // (exercises the degree-ratio acceptance).
    assert_worm_matches_exact(CsrGraph::chain(2, false).expect("graph"), 8, 19);
    assert_worm_matches_exact(CsrGraph::chain(4, false).expect("graph"), 4, 23);
}

#[test]
fn adapter_average_green_matches_exact() {
    let model = PimcTfimModel::new(CsrGraph::chain(2, false).expect("graph"), 1.0, 1.0, 2.0, 4)
        .expect("model");
    let exact = exact_classical_correlation(&model, 0, 0);
    let exact_average = exact.iter().sum::<f64>() / exact.len() as f64;
    let mut params = Params::new();
    params.set("beta", 2.0);
    params.set("J", 1.0);
    params.set("h", 1.0);
    params.set("slices", 4);
    params.set("topology", "chain");
    params.set("L", 2);
    params.set("pbc", false);
    let config = RunConfig {
        thermalization_sweeps: 100,
        measurement_sweeps: 400,
        binsize: 20,
        base_seed: 7,
        ..Default::default()
    };
    let results = Scheduler::new(RayonBackend::new(1), config).run_one::<WormTfim>(&params);
    let average = results
        .get("WormTfimAverageGreen")
        .expect("average green")
        .mean;
    let closed = results
        .get("WormTfimClosedFraction")
        .expect("closed fraction")
        .mean;
    assert!(
        (average - exact_average).abs() < 0.06,
        "average G {average} vs exact {exact_average}"
    );
    assert!((0.0..=1.0).contains(&closed), "closed fraction {closed}");
}

#[test]
fn worm_rejects_an_out_of_range_tail() {
    let model = PimcTfimModel::new(CsrGraph::chain(2, false).expect("graph"), 1.0, 1.0, 2.0, 4)
        .expect("model");
    assert!(WormTfimSampler::new(model.clone(), 4, 0).is_err());
    assert!(WormTfimSampler::new(model, 0, 2).is_err());
}

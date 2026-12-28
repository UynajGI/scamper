//! Ordered mutual-component cascades on a shared vertex domain.

use cmc_rs::percolation::multilayer::{MultilayerError, MultilayerNetwork};
use cmc_rs::{Bond, BondType, CsrLattice, MultiplexCascadeMC, MultiplexNetwork};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

type Edge = (usize, usize);

fn layer(n: usize, edges: &[Edge]) -> CsrLattice {
    CsrLattice::from_edges(
        n,
        edges
            .iter()
            .map(|&(u, v)| Bond::new(u, v, BondType::Generic, 1.0))
            .collect(),
    )
}

fn mask(n: usize, bits: usize) -> Vec<bool> {
    (0..n).map(|i| bits & (1 << i) != 0).collect()
}

#[test]
fn two_layers_match_each_legacy_contraction_and_fixed_point() {
    // A breaks a tie in favor of {0,1}. With all sites alive, A then B
    // leaves {0}, whereas B then A keeps {2,3} and the next B leaves {2}.
    let a = [(2, 3), (0, 1)];
    let b = [(1, 3), (1, 2)];
    for (first, second) in [(a, b), (b, a)] {
        let network = MultilayerNetwork::new(vec![layer(4, &first), layer(4, &second)]).unwrap();
        let old = MultiplexNetwork::new(layer(4, &first), layer(4, &second)).unwrap();
        // Applying the same giant selection twice is idempotent.
        let single = [first, second]
            .map(|edges| MultiplexNetwork::new(layer(4, &edges), layer(4, &edges)).unwrap());
        for bits in 0..16 {
            let initial = mask(4, bits);
            let expected = old.mutual_component_from(&initial).unwrap();
            let mut previous = initial.clone();
            let mut steps = 0;
            let actual = network
                .observe_from(&initial, |view| {
                    assert_eq!((view.round, view.layer), (steps / 2, steps % 2));
                    let sample = view.input;
                    assert_eq!(sample.layer(), Some((steps / 2, steps % 2)));
                    assert_eq!(sample.total_vertices(), 4);
                    assert_eq!(
                        sample.summary().active_vertex_count,
                        previous.iter().filter(|&&v| v).count()
                    );
                    assert_eq!(
                        sample.summary().largest_component_size,
                        view.active_vertices
                    );
                    for (i, label) in sample.labels().unwrap().iter().enumerate() {
                        assert_eq!(label.is_some(), previous[i]);
                        assert_eq!(
                            label.is_some() && *label == sample.summary().largest_component,
                            view.active[i]
                        );
                    }
                    let next = single[steps % 2].mutual_component_from(&previous).unwrap();
                    assert_eq!(view.active, next.active());
                    assert_eq!(view.active_vertices, next.active_vertices());
                    previous.copy_from_slice(next.active());
                    steps += 1;
                })
                .unwrap();
            assert_eq!(steps, expected.iterations());
            assert_eq!(actual.iterations(), steps);
            assert_eq!(actual.active(), expected.active());
            assert_eq!(actual.fraction(), expected.fraction());
        }
    }
}

#[test]
fn primary_failure_replays_legacy_rng_including_extremes() {
    let layers = || {
        [
            layer(5, &[(0, 1), (0, 2), (0, 3), (0, 4)]),
            layer(5, &[(1, 2), (2, 3), (3, 4)]),
        ]
    };
    let network = MultilayerNetwork::new(layers().into()).unwrap();
    for p in [0.0, 0.61, 1.0] {
        let [a, b] = layers();
        let mut old = MultiplexCascadeMC::new(MultiplexNetwork::new(a, b).unwrap(), p).unwrap();
        let mut legacy = Xoshiro256PlusPlus::seed_from_u64(218);
        let mut rng = legacy.clone();
        let mut reference = legacy.clone();
        for _ in 0..32 {
            old.realize(&mut legacy);
            let result = network.realize(p, &mut rng).unwrap();
            let initial: Vec<_> = (0..5).map(|_| reference.random::<f64>() < p).collect();
            assert_eq!(result, network.mutual_component_from(&initial).unwrap());
            assert_eq!(result.initial_vertices(), old.initial_vertices());
            assert_eq!(result.active_vertices(), old.mutual_vertices());
            assert_eq!(result.iterations(), old.iterations());
            let next = rng.random::<u64>();
            assert_eq!(next, legacy.random::<u64>());
            assert_eq!(next, reference.random::<u64>());
        }
    }
}

// Independent flood fill on raw undirected edges. Ascending seeds and strict
// improvement keep the component with the lowest vertex on a tie.
fn giant(edges: &[Edge], alive: &[bool]) -> Vec<bool> {
    let mut unseen = alive.to_vec();
    let mut best = Vec::new();
    for seed in 0..alive.len() {
        if !unseen[seed] {
            continue;
        }
        unseen[seed] = false;
        let mut component = vec![seed];
        let mut cursor = 0;
        while cursor < component.len() {
            let current = component[cursor];
            cursor += 1;
            for &(u, v) in edges {
                let neighbor = if u == current {
                    v
                } else if v == current {
                    u
                } else {
                    continue;
                };
                if unseen[neighbor] {
                    unseen[neighbor] = false;
                    component.push(neighbor);
                }
            }
        }
        if component.len() > best.len() {
            best = component;
        }
    }
    (0..alive.len()).map(|i| best.contains(&i)).collect()
}

// Only the small-graph oracle enumerates subsets. A candidate is connected
// precisely when BFS on its induced graph returns the entire candidate.
fn exhaustive_best(layers: &[&[Edge]], n: usize, initial: usize) -> Vec<bool> {
    let mut best = 0usize;
    for bits in 1usize..(1 << n) {
        if bits & !initial != 0 || bits.count_ones() < best.count_ones() {
            continue;
        }
        let candidate = mask(n, bits);
        if (bits.count_ones() > best.count_ones() || bits.trailing_zeros() < best.trailing_zeros())
            && layers
                .iter()
                .all(|edges| giant(edges, &candidate) == candidate)
        {
            best = bits;
        }
    }
    mask(n, best)
}

#[test]
fn all_ordered_four_vertex_graph_pairs_and_primary_masks() {
    let possible = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    let graphs: Vec<Vec<Edge>> = (0..64)
        .map(|bits| {
            possible
                .iter()
                .enumerate()
                .filter_map(|(i, &edge)| (bits & (1 << i) != 0).then_some(edge))
                .collect()
        })
        .collect();
    let mut cases = 0;
    for a in &graphs {
        for b in &graphs {
            let layers: [&[Edge]; 2] = [a, b];
            let network = MultilayerNetwork::new(layers.map(|e| layer(4, e)).into()).unwrap();
            let old = MultiplexNetwork::new(layer(4, a), layer(4, b)).unwrap();
            for bits in 0..16 {
                let initial = mask(4, bits);
                let mut survivors = initial.clone();
                let mut trace = Vec::new();
                loop {
                    let before = survivors.clone();
                    for edges in layers {
                        survivors = giant(edges, &survivors);
                        trace.push(survivors.clone());
                    }
                    if survivors == before {
                        break;
                    }
                }
                let mut steps = 0;
                let cascade = network
                    .observe_from(&initial, |view| {
                        assert_eq!((view.round, view.layer), (steps / 2, steps % 2));
                        assert_eq!(view.input.layer(), Some((steps / 2, steps % 2)));
                        assert_eq!(
                            view.active,
                            trace[steps].as_slice(),
                            "{layers:?} mask={bits}"
                        );
                        steps += 1;
                    })
                    .unwrap();
                assert_eq!(steps, trace.len());
                assert_eq!(cascade.iterations(), trace.len());
                assert_eq!(cascade.active(), survivors);
                let legacy = old.mutual_component_from(&initial).unwrap();
                assert_eq!(legacy.active(), survivors);
                assert_eq!(legacy.iterations(), trace.len());

                let best = network.largest_mutually_connected_from(&initial).unwrap();
                let expected = exhaustive_best(&layers, 4, bits);
                assert_eq!(best.active(), expected, "{layers:?} mask={bits}");
                assert_eq!(best.initial_vertices(), bits.count_ones() as usize);
                assert_eq!(
                    best.active_vertices(),
                    expected.iter().filter(|&&v| v).count()
                );
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 65_536);
}

#[test]
fn ordered_cascade_can_discard_the_global_maximum() {
    let a: &[Edge] = &[(0, 1), (1, 2), (3, 4)];
    let b: &[Edge] = &[(3, 4)];
    for (first, second, expected) in [(a, b, 1), (b, a, 0b11000)] {
        let network = MultilayerNetwork::new(vec![layer(5, first), layer(5, second)]).unwrap();
        let old = MultiplexNetwork::new(layer(5, first), layer(5, second)).unwrap();
        assert_eq!(old.mutual_component().unwrap().active(), mask(5, expected));
        assert_eq!(
            network.mutual_component().unwrap().active(),
            mask(5, expected)
        );
        assert_eq!(
            network.largest_mutually_connected().unwrap().active(),
            mask(5, 0b11000)
        );
    }
}

#[test]
fn third_layer_can_trigger_a_new_first_layer_contraction() {
    let edges: [&[Edge]; 3] = [
        &[(0, 1), (0, 2), (0, 3), (0, 4)],
        &[(0, 1), (1, 2), (2, 3), (3, 4)],
        &[(1, 2), (2, 3), (3, 4)],
    ];
    let network = MultilayerNetwork::new(edges.map(|e| layer(5, e)).into()).unwrap();
    let full = network.mutual_component().unwrap();
    assert_eq!(full.active(), &[false, true, false, false, false]);
    assert_eq!(full.iterations(), 9);
    for bits in 0..32 {
        let initial = mask(5, bits);
        assert_eq!(
            network
                .largest_mutually_connected_from(&initial)
                .unwrap()
                .active(),
            exhaustive_best(&edges, 5, bits)
        );
        let mut expected = initial.clone();
        let mut trace = Vec::new();
        loop {
            let before = expected.clone();
            for e in edges {
                expected = giant(e, &expected);
                trace.push(expected.clone());
            }
            if expected == before {
                break;
            }
        }
        let mut steps = 0;
        let result = network
            .observe_from(&initial, |view| {
                assert_eq!((view.round, view.layer), (steps / 3, steps % 3));
                assert_eq!(view.active, trace[steps].as_slice());
                steps += 1;
            })
            .unwrap();
        assert_eq!(steps, trace.len());
        assert_eq!(result.iterations(), steps);
        assert_eq!(result.active(), expected.as_slice());
    }
}

#[test]
fn disabled_vertices_still_draw_once_across_many_layers() {
    let network = MultilayerNetwork::new(
        (0..7)
            .map(|_| layer(4, &[(0, 1), (1, 2), (2, 3)]))
            .collect(),
    )
    .unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(4);
    let mut expected = rng.clone();
    let result = network
        .realize_from(&[false, true, true, false], 1.0, &mut rng, |_| {})
        .unwrap();
    assert_eq!(result.active(), &[false, true, true, false]);
    assert_eq!(result.iterations(), 7);
    for _ in 0..4 {
        let _ = expected.random::<f64>();
    }
    assert_eq!(rng.random::<u64>(), expected.random::<u64>());
}

#[test]
fn rejects_invalid_sizes_before_reading_edges_and_reports_corrupt_layers() {
    use cmc_rs::{multiplex_from_edges, MultiplexError};
    let unread = || {
        std::iter::from_fn(|| -> Option<Edge> {
            panic!("invalid size must precede edge collection")
        })
    };
    assert_eq!(
        multiplex_from_edges(0, unread(), unread()).unwrap_err(),
        MultiplexError::EmptyNetwork
    );
    let bad = || [(0, 1), (2, 0)].into_iter().chain(unread());
    for (result, layer) in [
        (multiplex_from_edges(2, bad(), unread()), "A"),
        (multiplex_from_edges(2, [], bad()), "B"),
    ] {
        assert_eq!(
            result.unwrap_err(),
            MultiplexError::Endpoint {
                layer,
                source: 2,
                target: 0,
                vertices: 2
            }
        );
    }
    let offset_limit = isize::MAX as usize / std::mem::size_of::<usize>();
    #[cfg(target_pointer_width = "64")]
    {
        let check_limit = || {
            assert!(matches!(
                multiplex_from_edges(offset_limit - 1, [], []),
                Err(MultiplexError::InvalidLayer { layer: 0, .. })
            ));
        };
        // The probe adds the near-isize::MAX request to live bytes before allocation fails.
        #[cfg(feature = "allocation-probe")]
        allocation_counter::opt_out(check_limit);
        #[cfg(not(feature = "allocation-probe"))]
        check_limit();
    }
    for vertices in [offset_limit, isize::MAX as usize, usize::MAX] {
        assert_eq!(
            multiplex_from_edges(vertices, unread(), unread()).unwrap_err(),
            MultiplexError::InvalidVertexCount { vertices }
        );
    }
    let valid = layer(3, &[(0, 1)]);
    for index in 0..3 {
        let mut graphs = vec![valid.clone(); 3];
        graphs[index].offsets[1] = usize::MAX;
        if index < 2 {
            assert!(
                matches!(MultiplexNetwork::new(graphs[0].clone(), graphs[1].clone()),
                Err(MultiplexError::InvalidLayer { layer, .. }) if layer == index)
            );
        }
        assert!(matches!(MultilayerNetwork::new(graphs),
            Err(MultilayerError::InvalidLayer { layer, .. }) if layer == index));
    }
}

#[test]
fn rejects_layer_counts_and_domains_before_sampling() {
    for actual in 0..2 {
        assert!(
            matches!(MultilayerNetwork::new((0..actual).map(|_|layer(3,&[])).collect()),Err(MultilayerError::LayerCount {actual: count}) if count == actual)
        );
    }
    assert!(matches!(
        MultilayerNetwork::new(vec![layer(3, &[]), layer(3, &[]), layer(4, &[])]),
        Err(MultilayerError::VertexCount {
            layer: 2,
            expected: 3,
            actual: 4
        })
    ));
    let network = MultilayerNetwork::new(vec![layer(3, &[]), layer(3, &[])]).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut untouched = rng.clone();
    for n in [2, 4] {
        let initial = vec![true; n];
        assert!(
            matches!(network.mutual_component_from(&initial),Err(MultilayerError::ActivityDomain {expected:3,actual}) if actual == n)
        );
        assert!(
            matches!(network.largest_mutually_connected_from(&initial), Err(MultilayerError::ActivityDomain { expected: 3, actual }) if actual == n)
        );
        assert!(network
            .realize_from(&initial, 0.5, &mut rng, |_| panic!())
            .is_err());
    }
    assert!(matches!(
        network.realize(f64::NAN, &mut rng),
        Err(MultilayerError::Probability(_))
    ));
    assert_eq!(rng.random::<u64>(), untouched.random::<u64>());
}

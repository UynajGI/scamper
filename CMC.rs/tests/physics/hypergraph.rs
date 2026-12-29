use cmc_rs::{Hypergraph, HypergraphError, HypergraphSummary, SimplicialComplex, SimplicialError};

#[test]
fn malformed_hyperedge_stops_the_input_stream() {
    let tail = std::iter::from_fn(|| -> Option<Vec<usize>> { panic!("read after invalid edge") });
    let edges = [vec![0], vec![1, 1]].into_iter().chain(tail);
    assert_eq!(
        Hypergraph::new(2, edges).unwrap_err(),
        HypergraphError::MemberOrder { edge: 1 }
    );
}

#[test]
fn absent_layers_near_usize_max_need_no_dimension_sized_storage() {
    let n = usize::MAX;
    let complex = SimplicialComplex::new(n, [vec![0, n - 1]], n - 2, n - 1).unwrap();
    assert!(complex.faces().is_empty() && complex.cofaces().is_empty());
    assert_eq!(complex.analyze(&[], &[]).unwrap().raw_second_moment, 0);
    assert!(matches!(
        SimplicialComplex::new(n, [], n - 1, n),
        Err(SimplicialError::Dimensions { .. })
    ));
}

#[test]
fn simplicial_masks_match_independent_downward_closure() {
    for (facets, lower, upper) in [
        (vec![vec![1, 2, 3], vec![0, 1, 2], vec![0, 4]], 1, 2),
        (vec![vec![0, 1, 2, 3]], 1, 3),
        (vec![vec![0, 1, 2, 3]], 2, 3),
        (vec![vec![0, 1, 2, 3]], 0, 2),
        (vec![vec![0, 1, 2], vec![0, 1, 3]], 0, 1),
    ] {
        let complex = SimplicialComplex::new(5, facets.clone(), lower, upper).unwrap();
        // Only the tiny oracle takes the power set. Include isolated vertex 4.
        let layer = |dimension: usize| {
            let mut sets = Vec::new();
            for bits in 1usize..32 {
                let set: Vec<usize> = (0..5).filter(|i| bits & (1 << i) != 0).collect();
                if set.len() == dimension + 1
                    && (dimension == 0 || facets.iter().any(|f| set.iter().all(|v| f.contains(v))))
                {
                    sets.push(set);
                }
            }
            sets.sort();
            sets
        };
        let faces = layer(lower);
        let cofaces = layer(upper);
        assert_eq!(complex.faces(), faces);
        assert_eq!(complex.cofaces(), cofaces);
        let reference = Hypergraph::new(
            faces.len(),
            cofaces.iter().map(|c| {
                faces
                    .iter()
                    .enumerate()
                    .filter(|(_, f)| f.iter().all(|v| c.contains(v)))
                    .map(|(i, _)| i)
                    .collect()
            }),
        )
        .unwrap();
        let bits = faces.len() + cofaces.len();
        for mask in 0..(1usize << bits) {
            let flags: Vec<_> = (0..bits).map(|i| mask & (1 << i) != 0).collect();
            let (active, occupied) = flags.split_at(faces.len());
            let expected = incidence_reference(&reference, active, occupied);
            let actual = complex.analyze(active, occupied).unwrap();
            assert_eq!(actual.active_face_count, expected.active_vertex_count);
            assert_eq!(actual.active_coface_count, expected.active_edge_count);
            assert_eq!(actual.component_count, expected.component_count);
            assert_eq!(actual.largest_component, expected.largest_component);
            assert_eq!(
                actual.largest_component_size,
                expected.largest_component_size
            );
            assert_eq!(actual.raw_second_moment, expected.raw_second_moment);
            assert_eq!(actual.labels, expected.labels);
        }
    }
}

#[test]
fn farey_triangle_percolation_matches_root_edge_branching() {
    let mut boundary = vec![(0, 1)];
    let mut facets = Vec::new();
    for generation in 1..=3 {
        let mut next = Vec::new();
        for (a, b) in boundary {
            let v = facets.len() + 2;
            facets.push(vec![a, b, v]);
            next.extend([(a, v), (b, v)]);
        }
        boundary = next;
        let complex = SimplicialComplex::new(facets.len() + 2, facets.clone(), 1, 2).unwrap();
        let faces = complex.faces();
        let active = vec![true; faces.len()];
        assert_eq!(faces[0], [0, 1]);
        assert_eq!(faces.len(), (2 << generation) - 1);
        assert_eq!(complex.cofaces().len(), (1 << generation) - 1);
        for p in [0.0_f64, 0.25, 0.5, 0.75, 1.0] {
            let mut mass = 0.0;
            let mut shell = 0.0;
            for bits in 0..(1usize << facets.len()) {
                let mask: Vec<_> = (0..facets.len()).map(|i| bits & (1 << i) != 0).collect();
                let weight: f64 = mask.iter().map(|&on| if on { p } else { 1. - p }).product();
                let labels = complex.analyze(&active, &mask).unwrap().labels;
                mass += weight * labels.iter().filter(|&&l| l == Some(0)).count() as f64;
                for &(a, b) in &boundary {
                    let i = faces.iter().position(|f| f == &[a, b]).unwrap();
                    if labels[i] == Some(0) {
                        shell += weight;
                    }
                }
            }
            // Each outward path needs every ancestor triangle, including the root.
            let expected: f64 = (0..=generation).map(|g| (2. * p).powi(g)).sum();
            assert_eq!(mass, expected);
            assert_eq!(shell, (2. * p).powi(generation));
        }
    }
}

#[test]
fn binary_facets_reduce_to_bond_percolation() {
    let edges = [vec![0, 1], vec![1, 2], vec![3, 4]];
    let graph = Hypergraph::new(6, edges.clone()).unwrap();
    let complex = SimplicialComplex::new(6, edges.into_iter().rev(), 0, 1).unwrap();
    for mask in 0..8 {
        let bonds: Vec<_> = (0..3).map(|i| mask & (1 << i) != 0).collect();
        assert_eq!(
            complex.analyze(&[true; 6], &bonds).unwrap().labels,
            graph.analyze(&[true; 6], &bonds).unwrap().labels
        );
    }
}

#[test]
fn triangles_need_a_shared_active_edge_for_edge_connectivity() {
    let triangles = [vec![0, 1, 2], vec![2, 3, 4]];
    let vertices = SimplicialComplex::new(5, triangles.clone(), 0, 2).unwrap();
    assert_eq!(
        vertices
            .analyze(&[true; 5], &[true; 2])
            .unwrap()
            .component_count,
        1
    );
    let edges = SimplicialComplex::new(5, triangles, 1, 2).unwrap();
    let split = edges.analyze(&[true; 6], &[true; 2]).unwrap();
    assert_eq!(
        split.labels,
        [Some(0), Some(0), Some(0), Some(3), Some(3), Some(3)]
    );
    assert_eq!(split.largest_component, Some(0));
    let joined = SimplicialComplex::new(4, [vec![0, 1, 2], vec![0, 1, 3]], 1, 2).unwrap();
    assert_eq!(
        joined
            .analyze(&[true; 5], &[true; 2])
            .unwrap()
            .largest_component_size,
        5
    );
    assert_eq!(
        joined
            .analyze(&[false, true, true, true, true], &[true; 2])
            .unwrap()
            .component_count,
        2
    );
}

#[test]
fn simplicial_rejections_and_large_dimensions_are_bounded() {
    use SimplicialError::*;
    assert_eq!(SimplicialComplex::new(0, [], 0, 1), Err(NoVertices));
    for (lower, upper) in [
        (1, 1),
        (2, 1),
        (0, usize::MAX),
        (usize::MAX, usize::MAX),
        (0, 4),
    ] {
        assert!(matches!(
            SimplicialComplex::new(4, [], lower, upper),
            Err(Dimensions { .. })
        ));
    }
    for facet in [vec![], vec![1, 1], vec![2, 1], vec![4]] {
        assert!(matches!(
            SimplicialComplex::new(4, [facet], 0, 1),
            Err(InvalidFacet { index: 0 })
        ));
    }
    for facets in [
        [vec![0, 1], vec![0, 1]],
        [vec![0], vec![0, 1]],
        [vec![0, 1, 2], vec![0, 2]],
    ] {
        assert!(matches!(
            SimplicialComplex::new(4, facets, 0, 1),
            Err(NonMaximal { .. })
        ));
    }
    assert_eq!(
        SimplicialComplex::new(usize::MAX, [], 0, 1),
        Err(ResourceLimit)
    );
    assert_eq!(
        SimplicialComplex::new(100, [(0..100).collect()], 49, 50),
        Err(ResourceLimit)
    );
    // Both layers fit individually, but 1770 cofaces each contain 1653 edges.
    assert_eq!(
        SimplicialComplex::new(60, [(0..60).collect()], 1, 57),
        Err(ResourceLimit)
    );
    let isolated = SimplicialComplex::new(4, [vec![0, 1], vec![1, 2]], 1, 2).unwrap();
    assert_eq!(
        isolated.analyze(&[true; 2], &[]).unwrap().labels,
        [Some(0), Some(1)]
    );
    let large = SimplicialComplex::new(100, [(0..100).collect()], 98, 99).unwrap();
    // Every codimension-one face omits exactly one vertex. Lexicographic
    // order omits the largest vertex first, independent of word width.
    assert_eq!(large.faces().len(), 100);
    for (i, face) in large.faces().iter().enumerate() {
        assert!(face.iter().copied().eq((0..100).filter(|&v| v != 99 - i)));
    }
    let active: Vec<_> = (0..100).map(|i| matches!(i, 1 | 64 | 99)).collect();
    for occupied in [false, true] {
        let summary = large.analyze(&active, &[occupied]).unwrap();
        assert_eq!(summary.component_count, if occupied { 1 } else { 3 });
        assert_eq!(summary.raw_second_moment, if occupied { 9 } else { 3 });
        assert_eq!(summary.largest_component, Some(1));
        for (i, &label) in summary.labels.iter().enumerate() {
            assert_eq!(label, active[i].then_some(if occupied { 1 } else { i }));
        }
    }
    assert_eq!(
        large
            .analyze(&[true; 100], &[true])
            .unwrap()
            .largest_component_size,
        100
    );
    let empty = SimplicialComplex::new(4, [vec![1]], 1, 2).unwrap();
    assert_eq!(empty.analyze(&[], &[]).unwrap().largest_component, None);
    assert!(matches!(
        empty.analyze(&[true], &[]),
        Err(Activity { entity: "face", .. })
    ));
    assert!(matches!(
        empty.analyze(&[], &[true]),
        Err(Activity {
            entity: "coface",
            ..
        })
    ));
}

fn random_triples(n: usize, p: f64, seed: u64) -> Vec<Vec<usize>> {
    use rand::{RngExt, SeedableRng};
    use rand_xoshiro::Xoshiro256PlusPlus;

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let log_miss = (-p).ln_1p();
    let mut skip = || ((-rng.random::<f64>()).ln_1p() / log_miss).floor() as usize;
    let pairs = |k: usize| k * (k - 1) / 2;
    let mut rank = skip();
    let mut edges = Vec::new();
    for k in 2..n {
        while rank < pairs(k) {
            let j = (8 * rank + 1).isqrt().div_ceil(2);
            edges.push(vec![rank - pairs(j), j, k]);
            rank += 1 + skip();
        }
        rank -= pairs(k);
    }
    edges
}

#[test]
#[ignore = "pair-connected triple finite-size bracket"]
fn pair_connected_triples_bracket_the_giant_threshold() {
    // k=3, j=2. Each new triangle offers two further pairs. Absent pairs
    // are isolated in the full pair domain used for the normalization.
    for n in [192_usize, 384] {
        let pairs = n * (n - 1) / 2;
        for (side, ratio) in [0.7, 1.3].into_iter().enumerate() {
            let p = ratio / (2 * n) as f64;
            let mut largest = 0;
            let mut triangles = 0;
            for i in 0..24 {
                let seed = 18_000_000 + 100 * n + 24 * side + i;
                let triples = random_triples(n, p, seed as u64);
                triangles += triples.len();
                let complex = SimplicialComplex::new(n, triples, 1, 2).unwrap();
                let result = complex
                    .analyze(
                        &vec![true; complex.faces().len()],
                        &vec![true; complex.cofaces().len()],
                    )
                    .unwrap();
                largest += result.largest_component_size.max(1);
            }
            let expected = 24. * (pairs * (n - 2) / 3) as f64 * p;
            let mean = largest as f64 / (24 * pairs) as f64;
            eprintln!(
                "pair-connected n={n} ratio={ratio} triangles={triangles} mean_largest={mean:.6}"
            );
            assert!((triangles as f64 - expected).abs() < 5. * (expected * (1. - p)).sqrt());
            if ratio < 1. {
                assert!(mean < 0.03);
            } else {
                assert!(mean > 0.08);
            }
        }
    }
}

#[test]
fn three_uniform_vertex_components_bracket_the_giant_threshold() {
    // Cooley, Kang & Koch, arXiv:1501.07835, k=3, j=1. Skip absent triples
    // in colexicographic order to retain independent Bernoulli occupation.
    for n in [4096_usize, 16384] {
        let p0 = 1.0 / (n * (n - 1)) as f64;
        for (side, ratio) in [0.7, 1.3].into_iter().enumerate() {
            let mut size = 0;
            let mut count = 0;
            for i in 0..32 {
                let seed = (n * 100 + 32 * side + i) as u64;
                let edges = random_triples(n, ratio * p0, seed);
                count += edges.len();
                let graph = Hypergraph::new(n, edges).unwrap();
                size += graph
                    .analyze(&vec![true; n], &vec![true; graph.edges().len()])
                    .unwrap()
                    .largest_component_size;
            }
            let mean = size as f64 / (32 * n) as f64;
            let expected = 32.0 * ratio * (n - 2) as f64 / 6.0;
            eprintln!("n={n} p/p0={ratio} mean_largest={mean:.6} edges={count}");
            assert!((count as f64 - expected).abs() < 5.0 * expected.sqrt());
            if ratio < 1.0 {
                assert!(mean < 0.05);
            } else {
                assert!(mean > 0.10);
            }
        }
    }
}

fn incidence_reference(
    graph: &Hypergraph,
    active: &[bool],
    occupied: &[bool],
) -> HypergraphSummary {
    let n = graph.vertices();
    let mut adjacency = vec![Vec::new(); n + occupied.len()];
    for (index, members) in graph.edges().iter().enumerate() {
        if occupied[index] {
            for &v in members.iter().filter(|&&v| active[v]) {
                adjacency[v].push(n + index);
                adjacency[n + index].push(v);
            }
        }
    }
    let mut summary = HypergraphSummary {
        active_vertex_count: active.iter().filter(|&&x| x).count(),
        active_edge_count: occupied.iter().filter(|&&x| x).count(),
        component_count: 0,
        largest_component_size: 0,
        largest_component: None,
        raw_second_moment: 0,
        labels: vec![None; n],
    };
    let mut seen = vec![false; adjacency.len()];
    for root in 0..n {
        if seen[root] || !active[root] {
            continue;
        }
        let mut stack = vec![root];
        let mut size = 0;
        while let Some(v) = stack.pop() {
            if std::mem::replace(&mut seen[v], true) {
                continue;
            }
            if v < n {
                summary.labels[v] = Some(root);
                size += 1;
            }
            stack.extend(&adjacency[v]);
        }
        summary.component_count += 1;
        summary.raw_second_moment += (size as u128).pow(2);
        if size > summary.largest_component_size {
            summary.largest_component_size = size;
            summary.largest_component = Some(root);
        }
    }
    summary
}

#[test]
fn all_summary_fields_match_bipartite_traversal() {
    let mut cases = 0;
    for graph in [
        Hypergraph::new(6, [vec![0, 1, 2], vec![2, 3], vec![4, 5], vec![0, 5]]).unwrap(),
        Hypergraph::new(3, [vec![0], vec![1, 2], vec![1, 2], vec![0, 1]]).unwrap(),
        Hypergraph::new(3, []).unwrap(),
    ] {
        let bits = graph.vertices() + graph.edges().len();
        for mask in 0..(1_usize << bits) {
            let flags: Vec<_> = (0..bits).map(|i| mask & (1 << i) != 0).collect();
            let (vertices, edges) = flags.split_at(graph.vertices());
            assert_eq!(
                graph.analyze(vertices, edges).unwrap(),
                incidence_reference(&graph, vertices, edges)
            );
            cases += 1;
        }
    }
    assert_eq!(cases, 1160);
}

#[test]
fn invalid_members_and_masks_report_the_correct_domain() {
    assert!(matches!(
        Hypergraph::new(3, [vec![2, 1]]),
        Err(HypergraphError::MemberOrder { edge: 0 })
    ));
    assert!(matches!(
        Hypergraph::new(3, [vec![1], vec![3]]),
        Err(HypergraphError::Member {
            edge: 1,
            member: 3,
            vertices: 3
        })
    ));
    let graph = Hypergraph::new(2, [vec![0, 1]]).unwrap();
    for (n, m, domain) in [
        (3, 1, "vertex"),
        (3, 2, "vertex"),
        (2, 0, "hyperedge"),
        (2, 2, "hyperedge"),
    ] {
        assert!(
            matches!(graph.analyze(&vec![true;n],&vec![true;m]),Err(HypergraphError::Activity {entity,..}) if entity==domain)
        );
    }
}

#[cfg(feature = "allocation-probe")]
#[test]
fn allocations_do_not_grow_with_hyperedge_count() {
    let counts = [1, 4096].map(|n| {
        let graph = Hypergraph::new(64, (0..n).map(|_| vec![0, 1, 2])).unwrap();
        let edges = vec![true; n];
        allocation_counter::measure(|| {
            std::hint::black_box(graph.analyze(&[true; 64], &edges).unwrap());
        })
        .count_total
    });
    assert_eq!(counts[0], counts[1]);
}

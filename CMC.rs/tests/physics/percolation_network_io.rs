use cmc_rs::{
    EdgeListSpec, GraphView, NetworkDocument, NetworkEdge, NetworkInputError, NetworkIoError,
};

const TEXT: &str = "# cmc-edge-list v1\n# nodes 3\n# layer main\n2 0 0.25\n";
const JSON: &str = r#"{"format":"cmc.network","version":1,"nodes":3,"layers":["main"],"edges":[]}"#;
const EDGE: &str = r#"{"source":2,"target":0,"weight":0.25,"layers":[0]}"#;

fn with_edge(edge: &str) -> String {
    JSON.replace("[]", &format!("[{edge}]"))
}

#[test]
fn mutated_edges_are_checked_before_serialization_and_append() {
    let mut doc = NetworkDocument::from_edge_list_v1(TEXT).unwrap();
    for (weight, layers) in [
        (f64::NAN, vec![0]),
        (f64::INFINITY, vec![0]),
        (-1.0, vec![0]),
        (1.0, vec![]),
        (1.0, vec![0, 0]),
        (1.0, vec![1, 0]),
    ] {
        let mut edge = doc.edges()[0].clone();
        edge.weight = weight;
        edge.layers = layers;
        assert!(serde_json::to_string(&edge).is_err());
        assert!(doc.push_edge(edge).is_err());
        assert_eq!(doc.edges().len(), 1);
    }
}

#[test]
fn invalid_node_count_precedes_layer_iteration() {
    let layers = std::iter::from_fn(|| -> Option<String> { panic!("unexpected layer read") });
    assert_eq!(
        NetworkDocument::new(usize::MAX, layers).unwrap_err(),
        NetworkIoError::NodeCount { nodes: usize::MAX }
    );
}

#[test]
fn invalid_layer_names_stop_the_input_stream() {
    let unread =
        || std::iter::from_fn(|| -> Option<&'static str> { panic!("read past invalid name") });
    assert_eq!(
        NetworkDocument::new(1, ["a", ""].into_iter().chain(unread())).unwrap_err(),
        NetworkIoError::EmptyLayerName { layer: 1 }
    );
    assert_eq!(
        NetworkDocument::new(1, ["a", "a"].into_iter().chain(unread())).unwrap_err(),
        NetworkIoError::DuplicateLayerName { name: "a".into() }
    );
}

#[test]
fn extreme_weights_preserve_bits_through_both_formats_and_projection() {
    let mut doc = NetworkDocument::new(2, ["a", "b"]).unwrap();
    let weights = [-0.0, f64::from_bits(1), f64::MIN_POSITIVE, f64::MAX];
    for weight in weights {
        doc.push_edge(NetworkEdge::new(1, 0, weight, [0, 1]).unwrap())
            .unwrap();
    }
    for parsed in [
        NetworkDocument::from_json(&doc.to_json().unwrap()).unwrap(),
        NetworkDocument::from_edge_list_v1(&doc.to_edge_list_v1().unwrap()).unwrap(),
    ] {
        let graph = parsed.to_csr_layer(1, EdgeListSpec::multigraph(2)).unwrap();
        assert_eq!(
            graph
                .edges
                .iter()
                .map(|e| e.weight.to_bits())
                .collect::<Vec<_>>(),
            weights.map(f64::to_bits)
        );
    }
}

#[test]
fn single_layer_round_trips_preserve_order_weights_and_isolates() {
    let doc = NetworkDocument::from_edge_list_v1(TEXT).unwrap();
    assert_eq!(doc.to_edge_list_v1().unwrap(), TEXT);
    assert_eq!(NetworkDocument::from_json(&with_edge(EDGE)).unwrap(), doc);
    assert_eq!(
        serde_json::from_str::<NetworkDocument>(&doc.to_json().unwrap()).unwrap(),
        doc
    );
    let graph = doc.to_csr_layer(0, EdgeListSpec::simple(3)).unwrap();
    assert_eq!(
        serde_json::from_str::<NetworkEdge>(EDGE).unwrap(),
        doc.edges()[0]
    );
    assert_eq!(graph.vertex_count(), 3);
    assert_eq!(graph.edges.len(), 1);
    assert_eq!(graph.edges[0].weight, 0.25);
    assert!(matches!(
        doc.to_csr_layer(0, EdgeListSpec::simple(2)),
        Err(NetworkIoError::NodeCountMismatch { .. })
    ));
}

#[test]
fn multiplex_text_matches_json_and_preserves_empty_layers_and_isolates() {
    let text = "# cmc-edge-list v1\n# nodes 5\n# layer 道路\n# layer empty\n# layer rail\n3 0 0.25 0,2\n1 2 0.0 2\n";
    let json = r#"{"format":"cmc.network","version":1,"nodes":5,"layers":["道路","empty","rail"],"edges":[
        {"source":3,"target":0,"weight":0.25,"layers":[0,2]},
        {"source":1,"target":2,"weight":0.0,"layers":[2]}]}"#;
    let doc = NetworkDocument::from_edge_list_v1(text).unwrap();
    let reference = NetworkDocument::from_json(json).unwrap();
    assert_eq!(doc, reference);
    assert_eq!(reference.to_edge_list_v1().unwrap(), text);
    assert_eq!(
        NetworkDocument::from_json(&doc.to_json().unwrap()).unwrap(),
        doc
    );
    for (layer, count) in [1, 0, 2].into_iter().enumerate() {
        let graph = doc.to_csr_layer(layer, EdgeListSpec::simple(5)).unwrap();
        assert_eq!(graph.vertex_count(), 5);
        assert_eq!(graph.edges.len(), count);
        assert_eq!(
            graph.edges,
            reference
                .to_csr_layer(layer, EdgeListSpec::simple(5))
                .unwrap()
                .edges
        );
    }
    let empty = NetworkDocument::new(5, ["a", "b", "c"]).unwrap();
    assert_eq!(
        NetworkDocument::from_edge_list_v1(&empty.to_edge_list_v1().unwrap()).unwrap(),
        empty
    );
    let explicit = TEXT.replace("0.25", "0.25 0");
    assert_eq!(
        NetworkDocument::from_edge_list_v1(&explicit)
            .unwrap()
            .to_edge_list_v1()
            .unwrap(),
        TEXT
    );
}

#[test]
fn multiplex_rows_report_physical_lines_even_with_late_layer_declarations() {
    let prefix = "# cmc-edge-list v1\n# nodes 3\n# layer a\n2 0 0.25 0,1\n# comment\n\n";
    let parse =
        |row: &str| NetworkDocument::from_edge_list_v1(&format!("{prefix}{row}\n# layer b\n"));
    for row in [
        "1 2 1",
        "1 2 1 0 1",
        "1 2 1 ,1",
        "1 2 1 0,",
        "1 2 1 0,,1",
        "1 2 1 -1",
        "1 2 1 a",
        "1 2 1 0.5",
    ] {
        assert!(
            matches!(
                parse(row),
                Err(NetworkIoError::EdgeListLine { line: 7, .. })
            ),
            "{row}"
        );
    }
    for row in ["1 2 1 1,0", "1 2 1 0,0"] {
        assert_eq!(
            parse(row).unwrap_err(),
            NetworkIoError::EdgeLayerOrder { edge: 7 }
        );
    }
    assert_eq!(
        parse("1 2 1 0,2").unwrap_err(),
        NetworkIoError::EdgeLayer {
            edge: 7,
            layer: 2,
            layers: 2
        }
    );
    assert!(matches!(
        parse("1 2 NaN 1"),
        Err(NetworkIoError::EdgeWeight { edge: 7, .. })
    ));
    assert!(matches!(
        parse("1 3 1 1"),
        Err(NetworkIoError::EdgeEndpoint { edge: 7, .. })
    ));
    let doc = parse("0 2 1 1").unwrap();
    assert!(doc.to_csr_layer(0, EdgeListSpec::simple(3)).is_ok());
    assert!(matches!(
        doc.to_csr_layer(1, EdgeListSpec::simple(3)),
        Err(NetworkIoError::Csr(NetworkInputError::DuplicateEdge {
            line: 7,
            ..
        }))
    ));
    assert!(matches!(
        parse("# layer a"),
        Err(NetworkIoError::DuplicateDirective {
            line: 7,
            name: "layer"
        })
    ));
}

#[test]
fn whitespace_is_legal_only_in_json_names() {
    for name in [
        "two words",
        " lead",
        "trail ",
        "a\tb",
        "a\nb",
        "a\rb",
        "\u{2003}",
        "a\u{a0}b",
    ] {
        let doc = NetworkDocument::new(3, [name]).unwrap();
        assert_eq!(
            NetworkDocument::from_json(&doc.to_json().unwrap()).unwrap(),
            doc
        );
        assert!(doc.to_edge_list_v1().is_err(), "{name:?}");
        assert!(
            NetworkDocument::from_edge_list_v1(&TEXT.replace("main", name)).is_err(),
            "{name:?}"
        );
    }
    let mut doc = NetworkDocument::new(3, ["道路", "fast lane"]).unwrap();
    doc.push_edge(NetworkEdge::new(0, 1, 2.5, [0, 1]).unwrap())
        .unwrap();
    assert_eq!(
        NetworkDocument::from_json(&doc.to_json().unwrap()).unwrap(),
        doc
    );
    assert!(matches!(
        doc.to_edge_list_v1(),
        Err(NetworkIoError::EdgeListLine { line: 4, .. })
    ));
    for name in ["fast lane", " lead", "trail ", "a\tb", "a\u{a0}b", ""] {
        let text = format!("# cmc-edge-list v1\n# nodes 3\n# layer 道路\n# layer {name}\n");
        assert!(
            matches!(
                NetworkDocument::from_edge_list_v1(&text),
                Err(NetworkIoError::EdgeListLine { line: 4, .. })
            ),
            "{name:?}"
        );
    }
}

#[test]
fn projection_uses_physical_text_lines_and_zero_based_document_indices() {
    let spec = EdgeListSpec::simple(3);
    let mut doc = NetworkDocument::new(3, ["main"]).unwrap();
    doc.push_edge(NetworkEdge::new(1, 1, 1.0, vec![0]).unwrap())
        .unwrap();
    for source in [
        doc.clone(),
        NetworkDocument::from_json(&doc.to_json().unwrap()).unwrap(),
    ] {
        assert!(matches!(
            source.to_csr_layer(0, spec),
            Err(NetworkIoError::Csr(NetworkInputError::SelfLoop {
                line: 0,
                vertex: 1
            }))
        ));
    }
    let text = NetworkDocument::from_edge_list_v1(&format!("{TEXT}\n# comment\n0 2 1\n")).unwrap();
    let mut appended = NetworkDocument::from_edge_list_v1(TEXT).unwrap();
    appended
        .push_edge(NetworkEdge::new(0, 2, 1.0, vec![0]).unwrap())
        .unwrap();
    let json = NetworkDocument::from_json(&text.to_json().unwrap()).unwrap();
    for (source, expected) in [(text, 7), (json, 1), (appended, 1)] {
        assert!(
            matches!(source.to_csr_layer(0, spec), Err(NetworkIoError::Csr(NetworkInputError::DuplicateEdge {line, ..})) if line == expected)
        );
    }
}

#[test]
fn projection_preserves_both_locations_after_appending_and_filtering() {
    let text = "# cmc-edge-list v1\n# nodes 3\n# layer a\n# layer b\n1 1 1 0\n";
    let mut doc = NetworkDocument::from_edge_list_v1(text).unwrap();
    doc.push_edge(NetworkEdge::new(2, 2, 1.0, [1]).unwrap())
        .unwrap();
    for (layer, line, vertex) in [(0, 5, 1), (1, 1, 2)] {
        assert_eq!(
            doc.to_csr_layer(layer, EdgeListSpec::simple(3))
                .unwrap_err(),
            NetworkIoError::Csr(NetworkInputError::SelfLoop { line, vertex })
        );
    }
}

#[test]
fn node_limit_accounts_for_the_final_csr_offset() {
    let slots = isize::MAX as usize / std::mem::size_of::<usize>();
    // Only validate the boundary, never attempt a huge allocation.
    assert!(NetworkDocument::new(slots - 1, ["main"]).is_ok());
    for nodes in [0, slots, slots + 1, usize::MAX] {
        let json = JSON.replace('3', &nodes.to_string());
        let text = TEXT.replace('3', &nodes.to_string());
        for result in [
            NetworkDocument::new(nodes, ["main"]),
            NetworkDocument::from_json(&json),
            NetworkDocument::from_edge_list_v1(&text),
        ] {
            assert_eq!(result.unwrap_err(), NetworkIoError::NodeCount { nodes });
        }
        assert!(serde_json::from_str::<NetworkDocument>(&json).is_err());
    }
}

#[test]
fn both_json_entry_points_require_named_objects_and_unique_known_fields() {
    for input in [
        r#"["cmc.network",1,3,["main"],[]]"#.to_owned(),
        JSON.replace("\"nodes\":3", "\"nodes\":3,\"nodes\":3"),
        JSON.replace('{', "{\"extra\":true,"),
    ] {
        assert!(matches!(
            NetworkDocument::from_json(&input),
            Err(NetworkIoError::Json(_))
        ));
        assert!(serde_json::from_str::<NetworkDocument>(&input).is_err());
    }
    for edge in [
        "[2,0,0.25,[0]]".to_owned(),
        EDGE.replace('{', "{\"source\":2,"),
        EDGE.replace('{', "{\"extra\":true,"),
    ] {
        assert!(serde_json::from_str::<NetworkEdge>(&edge).is_err());
        let input = with_edge(&edge);
        assert!(matches!(
            NetworkDocument::from_json(&input),
            Err(NetworkIoError::Json(_))
        ));
        assert!(serde_json::from_str::<NetworkDocument>(&input).is_err());
    }
}

#[test]
fn deserialize_enforces_invariants_without_erasing_typed_json_errors() {
    for input in [
        JSON.replace("cmc.network", "other"),
        JSON.replace('1', "2"),
        JSON.replace("main", ""),
        JSON.replace("main", "main\",\"main"),
        with_edge(&EDGE.replace('2', "4")),
        with_edge(&EDGE.replace("[0]", "[1]")),
    ] {
        assert!(serde_json::from_str::<NetworkDocument>(&input).is_err());
        assert!(!matches!(
            NetworkDocument::from_json(&input).unwrap_err(),
            NetworkIoError::Json(_)
        ));
    }
    for edge in [
        EDGE.replace("0.25", "-1"),
        EDGE.replace("[0]", "[]"),
        EDGE.replace("[0]", "[0,0]"),
    ] {
        assert!(serde_json::from_str::<NetworkEdge>(&edge).is_err());
        let input = with_edge(&edge);
        assert!(serde_json::from_str::<NetworkDocument>(&input).is_err());
        assert!(matches!(
            NetworkDocument::from_json(&input),
            Err(NetworkIoError::EdgeWeight { edge: 0, .. }
                | NetworkIoError::EmptyEdgeLayers { edge: 0 }
                | NetworkIoError::EdgeLayerOrder { edge: 0 })
        ));
    }
}

#[test]
fn physical_lines_survive_comments_blank_lines_and_late_directives() {
    let prefix =
        "# cmc-edge-list v1\r\n\r\n2 0 0.25\r\n# nodes 3\r\n# layer main\r\n# comment\r\n\r\n";
    let parse = |row: &str| NetworkDocument::from_edge_list_v1(&format!("{prefix}{row}\n"));
    assert_eq!(
        parse("").unwrap(),
        NetworkDocument::from_edge_list_v1(TEXT).unwrap()
    );
    assert!(matches!(
        parse("1 3 1"),
        Err(NetworkIoError::EdgeEndpoint { edge: 8, .. })
    ));
    for row in ["1 2 -1", "1 2 NaN", "1 2 inf"] {
        assert!(matches!(
            parse(row),
            Err(NetworkIoError::EdgeWeight { edge: 8, .. })
        ));
    }
    let project = |row| parse(row).unwrap().to_csr_layer(0, EdgeListSpec::simple(3));
    assert!(matches!(
        project("0 2 1"),
        Err(NetworkIoError::Csr(NetworkInputError::DuplicateEdge {
            line: 8,
            ..
        }))
    ));
    assert!(matches!(
        project("1 1 1"),
        Err(NetworkIoError::Csr(NetworkInputError::SelfLoop {
            line: 8,
            ..
        }))
    ));
}

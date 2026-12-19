use std::thread;

use mempalace_core::KnowledgeGraph;
use serde_json::json;
use spock_trace::{Spec, Trace};
use tempfile::tempdir;

const SPEC_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../spec/knowledge_graph_temporal.spock"
);

#[test]
fn all_knowledge_graph_temporal_spock_models_pass_check() {
    for model in ["knowledge_graph_temporal", "knowledge_graph_reachability"] {
        Spec::new(SPEC_PATH, Some(model)).assert_model_ok();
    }
    // `spock_trace::check_model` checks `Outcome::Ok` directly without applying `expect = ...`,
    // so assert that each negative bug-injection model fails with its expected property.
    for (model, expected_violation) in [
        (
            "bug_toctou_duplicate_active_triple",
            "State::at_most_one_active_triple",
        ),
        ("bug_replace_orphans_entity", "State::referential_integrity"),
    ] {
        let err = Spec::new(SPEC_PATH, Some(model))
            .check_model()
            .expect_err("negative bug model must fail model checking");
        assert!(
            err.to_string().contains(expected_violation),
            "model {model} should violate {expected_violation}, got:\n{err}"
        );
    }
}

#[test]
fn real_knowledge_graph_upsert_versioning_and_as_of_conform() {
    let tmp = tempdir().expect("tempdir");
    let graph = KnowledgeGraph::new(tmp.path().join("kg.sqlite3")).expect("open kg");

    let trace = Trace::new();
    trace.init(json!({
        "entities": [],
        "slots": [[0, null], [1, null]],
        "writers": [["w1", "Idle"], ["w2", "Idle"]],
        "tx_holder": null,
        "query_sound": true,
        "invalidated_once": false,
        "queried_as_of": false,
        "last_step": "Init"
    }));

    // 1. Insert entity "Alice".
    graph
        .add_entity("Alice", "person", Some(r#"{"role":"engineer"}"#))
        .expect("add alice");
    trace.step(
        "add_entity",
        json!(["w1", "alice"]),
        json!({
            "entities": ["alice"],
            "last_step": "AddEntity"
        }),
    );

    // 2. Add triple Alice -> knows -> Bob valid from t=0 (2024-01-01).
    let id_v1 = graph
        .add_triple(
            "Alice",
            "knows",
            "Bob",
            Some("2024-01-01"),
            None,
            1.0,
            None,
            None,
        )
        .expect("add triple v1");
    trace.step(
        "add_triple",
        json!(["w1", "alice", "bob", 0]),
        json!({
            "entities": ["alice", "bob"],
            "slots": [
                [0, { "s": "alice", "o": "bob", "valid_from": 0, "valid_to": null }],
                [1, null]
            ],
            "last_step": "AddTriple"
        }),
    );

    // 3. Upsert existing entity "Alice": ON CONFLICT DO UPDATE keeps entity & FK-linked triple intact.
    graph
        .add_entity("Alice", "staff_engineer", Some(r#"{"team":"core"}"#))
        .expect("update alice");
    let rels = graph
        .query_entity("Alice", None, "outgoing")
        .expect("query alice after upsert");
    assert_eq!(rels.len(), 1);
    assert_eq!(rels[0].object, "Bob");
    trace.step(
        "add_entity",
        json!(["w1", "alice"]),
        json!({
            "entities": ["alice", "bob"],
            "last_step": "AddEntity"
        }),
    );

    // 4. Invalidate v1 at t=1 (2024-06-01).
    graph
        .invalidate("Alice", "knows", "Bob", Some("2024-06-01"))
        .expect("invalidate v1");
    trace.step(
        "invalidate",
        json!(["w1", "alice", "bob", 1]),
        json!({
            "slots": [
                [0, { "s": "alice", "o": "bob", "valid_from": 0, "valid_to": 1 }],
                [1, null]
            ],
            "invalidated_once": true,
            "last_step": "Invalidate"
        }),
    );

    // 5. Verify inclusive temporal boundaries at t=0, t=1, and exclusion at t=2 (2024-06-02).
    assert_eq!(
        graph
            .query_entity("Alice", Some("2024-01-01"), "outgoing")
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        graph
            .query_entity("Alice", Some("2024-06-01"), "outgoing")
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        graph
            .query_entity("Alice", Some("2024-06-02"), "outgoing")
            .unwrap()
            .len(),
        0
    );
    trace.step(
        "query_as_of",
        json!([1]),
        json!({
            "query_sound": true,
            "queried_as_of": true,
            "last_step": "QueryAsOf"
        }),
    );

    // 6. Re-add Alice -> knows -> Bob at t=2 (2024-06-02) as a new active version.
    let id_v2 = graph
        .add_triple(
            "Alice",
            "knows",
            "Bob",
            Some("2024-06-02"),
            None,
            1.0,
            None,
            None,
        )
        .expect("add triple v2");
    assert_ne!(id_v1, id_v2);
    let stats = graph.stats().expect("stats");
    assert_eq!(stats.triples, 2);
    assert_eq!(stats.current_facts, 1);
    assert_eq!(stats.expired_facts, 1);

    trace.step(
        "add_triple",
        json!(["w2", "alice", "bob", 2]),
        json!({
            "slots": [
                [0, { "s": "alice", "o": "bob", "valid_from": 0, "valid_to": 1 }],
                [1, { "s": "alice", "o": "bob", "valid_from": 2, "valid_to": null }]
            ],
            "last_step": "AddTriple"
        }),
    );

    Spec::new(SPEC_PATH, Some("knowledge_graph_temporal"))
        .check(&trace)
        .expect("real knowledge graph lifecycle must conform");
}

#[test]
fn real_concurrent_add_triple_deduplicates_active_facts() {
    let tmp = tempdir().expect("tempdir");
    let db_path = tmp.path().join("kg_concurrent.sqlite3");
    let graph = KnowledgeGraph::new(&db_path).expect("open kg");

    let handles: Vec<_> = (0..8)
        .map(|i| {
            let g = if i % 2 == 0 {
                graph.clone()
            } else {
                KnowledgeGraph::new(&db_path).expect("reopen kg")
            };
            thread::spawn(move || {
                g.add_triple(
                    "Alice",
                    "knows",
                    "Bob",
                    Some("2024-01-01"),
                    None,
                    1.0,
                    None,
                    None,
                )
                .expect("concurrent add_triple")
            })
        })
        .collect();

    let ids: Vec<_> = handles
        .into_iter()
        .map(|h| h.join().expect("join"))
        .collect();
    assert!(ids.iter().all(|id| id == &ids[0]));

    let stats = graph.stats().expect("stats");
    assert_eq!(stats.triples, 1);
    assert_eq!(stats.current_facts, 1);
    assert_eq!(stats.expired_facts, 0);

    // Record the serialized BEGIN IMMEDIATE two-phase insert matching SQLite's behavior.
    let trace = Trace::new();
    trace.init(json!({
        "entities": [],
        "slots": [[0, null], [1, null]],
        "writers": [["w1", "Idle"], ["w2", "Idle"]],
        "tx_holder": null,
        "query_sound": true,
        "invalidated_once": false,
        "queried_as_of": false,
        "last_step": "Init"
    }));
    trace.step(
        "begin_add_triple",
        json!(["w1", "alice", "bob", 0]),
        json!({
            "entities": ["alice", "bob"],
            "writers": [
                ["w1", { "CheckedNoActive": { "s": "alice", "o": "bob", "valid_from": 0 } }],
                ["w2", "Idle"]
            ],
            "tx_holder": "w1",
            "last_step": "BeginAddTriple"
        }),
    );
    trace.step(
        "end_add_triple",
        json!(["w1"]),
        json!({
            "slots": [
                [0, { "s": "alice", "o": "bob", "valid_from": 0, "valid_to": null }],
                [1, null]
            ],
            "writers": [["w1", "Idle"], ["w2", "Idle"]],
            "tx_holder": null,
            "last_step": "EndAddTriple"
        }),
    );

    Spec::new(SPEC_PATH, Some("knowledge_graph_temporal"))
        .check(&trace)
        .expect("serialized two-phase add_triple must conform");
}

#[test]
fn spock_rejects_regressed_knowledge_graph_traces() {
    let spec = Spec::new(SPEC_PATH, Some("knowledge_graph_temporal"));

    // 1. TOCTOU duplicate active triple: two writers check-then-insert without tx_holder lock.
    let toctou = Trace::new();
    toctou.init(json!({
        "entities": [],
        "slots": [[0, null], [1, null]],
        "writers": [["w1", "Idle"], ["w2", "Idle"]],
        "tx_holder": null,
        "query_sound": true,
        "invalidated_once": false,
        "queried_as_of": false,
        "last_step": "Init"
    }));
    toctou.step(
        "begin_add_triple",
        json!(["w1", "alice", "bob", 0]),
        json!({
            "entities": ["alice", "bob"],
            "writers": [
                ["w1", { "CheckedNoActive": { "s": "alice", "o": "bob", "valid_from": 0 } }],
                ["w2", "Idle"]
            ],
            "tx_holder": null,
            "last_step": "BeginAddTriple"
        }),
    );
    toctou.step(
        "begin_add_triple",
        json!(["w2", "alice", "bob", 0]),
        json!({
            "writers": [
                ["w1", { "CheckedNoActive": { "s": "alice", "o": "bob", "valid_from": 0 } }],
                ["w2", { "CheckedNoActive": { "s": "alice", "o": "bob", "valid_from": 0 } }]
            ],
            "tx_holder": null,
            "last_step": "BeginAddTriple"
        }),
    );
    toctou.step(
        "end_add_triple",
        json!(["w1"]),
        json!({
            "slots": [
                [0, { "s": "alice", "o": "bob", "valid_from": 0, "valid_to": null }],
                [1, null]
            ],
            "writers": [
                ["w1", "Idle"],
                ["w2", { "CheckedNoActive": { "s": "alice", "o": "bob", "valid_from": 0 } }]
            ],
            "last_step": "EndAddTriple"
        }),
    );
    toctou.step(
        "end_add_triple",
        json!(["w2"]),
        json!({
            "slots": [
                [0, { "s": "alice", "o": "bob", "valid_from": 0, "valid_to": null }],
                [1, { "s": "alice", "o": "bob", "valid_from": 0, "valid_to": null }]
            ],
            "writers": [["w1", "Idle"], ["w2", "Idle"]],
            "last_step": "EndAddTriple"
        }),
    );
    assert!(
        spec.check(&toctou).is_err(),
        "spec must reject TOCTOU duplicate active triple"
    );

    // 2. INSERT OR REPLACE deletes entity row and orphans existing triple.
    let orphan = Trace::new();
    orphan.init(json!({
        "entities": [],
        "slots": [[0, null], [1, null]],
        "writers": [["w1", "Idle"], ["w2", "Idle"]],
        "tx_holder": null,
        "query_sound": true,
        "invalidated_once": false,
        "queried_as_of": false,
        "last_step": "Init"
    }));
    orphan.step(
        "add_triple",
        json!(["w1", "alice", "bob", 0]),
        json!({
            "entities": ["alice", "bob"],
            "slots": [
                [0, { "s": "alice", "o": "bob", "valid_from": 0, "valid_to": null }],
                [1, null]
            ],
            "last_step": "AddTriple"
        }),
    );
    orphan.step(
        "add_entity",
        json!(["w1", "alice"]),
        json!({
            "entities": ["bob"],
            "last_step": "AddEntity"
        }),
    );
    assert!(
        spec.check(&orphan).is_err(),
        "spec must reject INSERT OR REPLACE orphaning an entity referenced by a triple"
    );
}

use std::path::{Path, PathBuf};

use mempalace_core::{ContentKind, Drawer, DrawerMetadata, MemoryStore, SearchQuery};
use mempalace_store::SqliteMemoryStore;
use rusqlite::{Connection, params};
use serde_json::json;
use spock_trace::{Spec, Trace};
use tempfile::tempdir;

const SPEC_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../spec/embedding_lifecycle.spock"
);

const EMBEDDING_MODEL_KEY: &str = "embedding_model";
const EMBEDDING_REPRESENTATION_KEY: &str = "embedding_representation";
const CURRENT_EMBEDDING_REPRESENTATION: &str = "content-kind-v3";

fn find_cached_potion_snapshot() -> Option<PathBuf> {
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)?;

    let local_model = home.join(".mempalace/models/potion-code-16M-v2");
    if local_model.join("config.json").exists() {
        return Some(local_model);
    }

    let snapshots_dir =
        home.join(".cache/huggingface/hub/models--minishlab--potion-code-16M-v2/snapshots");
    let entries = std::fs::read_dir(snapshots_dir).ok()?;
    for entry in entries.flatten() {
        let candidate = entry.path();
        if candidate.join("config.json").exists() && candidate.join("model.safetensors").exists() {
            return Some(candidate);
        }
    }
    None
}

fn spec_dim_pair(real_dim: usize) -> (&'static str, &'static str, &'static str, usize) {
    // The Spock model abstracts dimensions to a two-element enum {Dim256, Dim512}.
    // Map the real model's dimension to the matching variant and inject the opposite
    // variant's byte length as the legacy mismatched row.
    if real_dim == 256 {
        ("Dim256", "Model256", "Dim512", 512)
    } else {
        ("Dim512", "Model512", "Dim256", 256)
    }
}

fn f32_vec_blob(dim: usize, value: f32) -> Vec<u8> {
    let mut blob = Vec::with_capacity(dim * std::mem::size_of::<f32>());
    for _ in 0..dim {
        blob.extend_from_slice(&value.to_le_bytes());
    }
    blob
}

fn count_rows_by_dim(db_path: &Path, dim: usize) -> usize {
    let conn = Connection::open(db_path).expect("open store sqlite");
    let expected_bytes = (dim * std::mem::size_of::<f32>()) as i64;
    let count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM drawers WHERE length(embedding) = ?1",
            params![expected_bytes],
            |row| row.get(0),
        )
        .expect("count rows by dim");
    count as usize
}

fn seed_legacy_mixed_dim_store(
    db_path: &Path,
    model_id: &str,
    matching_dim: usize,
    mismatched_dim: usize,
) {
    let conn = Connection::open(db_path).expect("open seeded sqlite");
    conn.execute(
        "INSERT OR REPLACE INTO store_metadata(key, value) VALUES (?1, ?2)",
        params![EMBEDDING_MODEL_KEY, model_id],
    )
    .expect("seed embedding_model");
    conn.execute(
        "INSERT OR REPLACE INTO store_metadata(key, value) VALUES (?1, ?2)",
        params![
            EMBEDDING_REPRESENTATION_KEY,
            CURRENT_EMBEDDING_REPRESENTATION
        ],
    )
    .expect("seed embedding_representation");
    conn.execute(
        "INSERT INTO drawers(id, content, retrieval_text, content_kind, wing, room, source_file, chunk_index, added_by, filed_at, embedding)
         VALUES (?1, ?2, ?2, 'prose', 'wing_spock', 'room_legacy', 'legacy_ok.txt', 0, 'test', '2026-01-01T00:00:00Z', ?3)",
        params![
            "drawer_match",
            "alpha matching dimension memory entry",
            f32_vec_blob(matching_dim, 0.25)
        ],
    )
    .expect("insert matching drawer");
    conn.execute(
        "INSERT INTO drawers(id, content, retrieval_text, content_kind, wing, room, source_file, chunk_index, added_by, filed_at, embedding)
         VALUES (?1, ?2, ?2, 'prose', 'wing_spock', 'room_legacy', 'legacy_bad.txt', 0, 'test', '2026-01-01T00:00:00Z', ?3)",
        params![
            "drawer_mismatch",
            "beta mismatched dimension legacy memory entry",
            f32_vec_blob(mismatched_dim, 0.25)
        ],
    )
    .expect("insert mismatched drawer");
}

#[test]
fn all_embedding_lifecycle_spock_models_pass_check() {
    for model in ["embedding_lifecycle", "embedding_lifecycle_reachability"] {
        Spec::new(SPEC_PATH, Some(model)).assert_model_ok();
    }
    // `spock_trace::check_model` checks `Outcome::Ok` directly without applying `expect = ...`,
    // so assert that each negative bug-injection model fails with its expected property.
    for (model, expected_violation) in [
        ("bug_panic_on_dim_mismatch", "State::no_panic_on_search"),
        ("bug_stale_cache_after_local_write", "State::cache_coherent"),
        ("bug_concurrent_remine_stomp", "State::at_most_one_reminer"),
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

#[tokio::test]
async fn real_store_legacy_mismatch_search_and_surgical_remine_conform() {
    let tmp = tempdir().expect("tempdir");
    let palace = tmp.path().join("palace");
    let model_dir = tmp.path().join("models");
    let db_path = palace.join("store.sqlite3");

    let Some(snapshot) = find_cached_potion_snapshot() else {
        // Offline-safe fallback when no cached model2vec weights exist on disk:
        // verify schema initialization, metadata mismatch rejection, and health() reporting
        // through the real SqliteMemoryStore without hitting the network.
        let missing = tmp
            .path()
            .join("no-model-cached")
            .to_string_lossy()
            .to_string();
        let store = SqliteMemoryStore::new(&palace, &model_dir, Some(&missing))
            .expect("open store without downloading model")
            .with_vector_cache(true);
        let err_health = store.health().await.expect("health works offline");
        assert_eq!(err_health.mismatched_embedding_rows, 0);
        assert!(err_health.vector_cache_enabled);

        let trace = Trace::new();
        trace.init(json!({
            "store_meta": "None",
            "dim256_rows": 0,
            "dim512_rows": 0,
            "data_version": 0,
            "write_epoch": 0,
            "cache": null,
            "procs": [["p1", "Closed"], ["p2", "Closed"]],
            "legacy_injected": false,
            "remine_repaired": false,
            "searched_clean": false,
            "last_step": "Init"
        }));
        trace.step(
            "open",
            json!(["p1", "Dim512"]),
            json!({
                "procs": [["p1", { "Open": { "dim": "Dim512" } }], ["p2", "Closed"]],
                "last_step": "Open"
            }),
        );
        Spec::new(SPEC_PATH, Some("embedding_lifecycle"))
            .check(&trace)
            .expect("offline fallback open trace conforms");
        return;
    };

    let model_repo = snapshot.to_string_lossy().to_string();

    // Initialize empty palace and determine the real cached model's vector dimension offline.
    let probe_store = SqliteMemoryStore::new(&palace, &model_dir, Some(&model_repo))
        .expect("open store with local cached snapshot");
    probe_store
        .add_drawer(Drawer {
            id: "probe_drawer".to_owned(),
            content: "dimension probe".to_owned(),
            retrieval_text: Some("dimension probe".to_owned()),
            metadata: DrawerMetadata {
                content_kind: ContentKind::Prose,
                wing: "probe".to_owned(),
                room: "probe".to_owned(),
                source_file: None,
                chunk_index: 0,
                added_by: "test".to_owned(),
                filed_at: None,
            },
        })
        .await
        .expect("embed probe drawer offline");
    let real_dim = probe_store
        .embedding_dim()
        .expect("cached model must report nonzero dim");
    probe_store.delete_wing("probe").await.expect("clear probe");
    drop(probe_store);

    let (match_dim_tok, match_meta_tok, mismatch_dim_tok, mismatch_dim) = spec_dim_pair(real_dim);
    seed_legacy_mixed_dim_store(&db_path, &model_repo, real_dim, mismatch_dim);

    let trace = Trace::new();
    trace.init(json!({
        "store_meta": "None",
        "dim256_rows": 0,
        "dim512_rows": 0,
        "data_version": 0,
        "write_epoch": 0,
        "cache": null,
        "procs": [["p1", "Closed"], ["p2", "Closed"]],
        "legacy_injected": false,
        "remine_repaired": false,
        "searched_clean": false,
        "last_step": "Init"
    }));
    trace.step(
        "load_legacy_mismatch",
        json!([match_dim_tok]),
        json!({
            "store_meta": match_meta_tok,
            "dim256_rows": 1,
            "dim512_rows": 1,
            "legacy_injected": true,
            "last_step": "LoadLegacyMismatch"
        }),
    );

    // Open the real legacy mixed-dimension store with vector cache enabled.
    let store = SqliteMemoryStore::new(&palace, &model_dir, Some(&model_repo))
        .expect("reopen mixed-dim store")
        .with_vector_cache(true);
    trace.step(
        "open",
        json!(["p1", match_dim_tok]),
        json!({
            "procs": [["p1", { "Open": { "dim": match_dim_tok } }], ["p2", "Closed"]],
            "last_step": "Open"
        }),
    );

    // Issue #9: search over a mixed-dim store must succeed without panicking and skip mismatched row in cache.
    let hits = store
        .search(SearchQuery::new("alpha matching dimension"))
        .await
        .expect("search must not panic or fail on mismatched row");
    assert!(!hits.is_empty());
    let health_before = store.health().await.expect("health before remine");
    assert_eq!(health_before.mismatched_embedding_rows, 1);
    assert_eq!(health_before.vector_cache_rows, 1);

    trace.step(
        "search",
        json!(["p1"]),
        json!({
            "cache": {
                "dim": match_dim_tok,
                "data_version": 0,
                "write_epoch": 0,
                "dim256_rows": 1,
                "dim512_rows": 1
            },
            "searched_clean": false,
            "last_step": "Search"
        }),
    );

    // Surgical remine repairs only the mismatched row and invalidates the old cache snapshot.
    let repaired = store
        .remine_mismatched(None)
        .await
        .expect("surgical remine_mismatched");
    assert_eq!(repaired, 1);
    assert_eq!(count_rows_by_dim(&db_path, real_dim), 2);
    assert_eq!(count_rows_by_dim(&db_path, mismatch_dim), 0);

    let (r256, r512) = if match_dim_tok == "Dim256" {
        (2, 0)
    } else {
        (0, 2)
    };
    let _ = mismatch_dim_tok;

    // Logical version projection: SQLite PRAGMA data_version tracks cross-connection writes,
    // while the spec tracks logical remine version increments starting at 0.
    trace.step(
        "remine_mismatched",
        json!(["p1"]),
        json!({
            "dim256_rows": r256,
            "dim512_rows": r512,
            "data_version": 1,
            "cache": null,
            "remine_repaired": true,
            "last_step": "RemineMismatched"
        }),
    );

    // Subsequent search rebuilds a coherent cache containing both repaired rows.
    let hits_after = store
        .search(SearchQuery::new("beta mismatched dimension"))
        .await
        .expect("search repaired row");
    assert!(!hits_after.is_empty());
    let health_after = store.health().await.expect("health after remine");
    assert_eq!(health_after.mismatched_embedding_rows, 0);
    assert_eq!(health_after.vector_cache_rows, 2);

    trace.step(
        "search",
        json!(["p1"]),
        json!({
            "cache": {
                "dim": match_dim_tok,
                "data_version": 1,
                "write_epoch": 0,
                "dim256_rows": r256,
                "dim512_rows": r512
            },
            "searched_clean": true,
            "last_step": "Search"
        }),
    );

    Spec::new(SPEC_PATH, Some("embedding_lifecycle"))
        .check(&trace)
        .expect("real store mixed-dim search + surgical remine trace must conform");
}

#[tokio::test]
async fn real_store_write_cache_coherence_and_concurrent_remine_all_conform() {
    let Some(snapshot) = find_cached_potion_snapshot() else {
        return;
    };
    let tmp = tempdir().expect("tempdir");
    let palace = tmp.path().join("palace");
    let model_dir = tmp.path().join("models");
    let model_repo = snapshot.to_string_lossy().to_string();

    let store = SqliteMemoryStore::new(&palace, &model_dir, Some(&model_repo))
        .expect("open store")
        .with_vector_cache(true);

    store
        .add_drawer(Drawer {
            id: "d1".to_owned(),
            content: "first coherent drawer".to_owned(),
            retrieval_text: Some("first coherent drawer".to_owned()),
            metadata: DrawerMetadata {
                content_kind: ContentKind::Prose,
                wing: "w".to_owned(),
                room: "r".to_owned(),
                source_file: None,
                chunk_index: 0,
                added_by: "test".to_owned(),
                filed_at: None,
            },
        })
        .await
        .expect("add d1");

    let real_dim = store.embedding_dim().expect("dim");
    let (dim_tok, meta_tok, _, _) = spec_dim_pair(real_dim);
    let (r256_1, r512_1) = if dim_tok == "Dim256" { (1, 0) } else { (0, 1) };
    let (r256_2, r512_2) = if dim_tok == "Dim256" { (2, 0) } else { (0, 2) };

    let hits1 = store
        .search(SearchQuery::new("first coherent"))
        .await
        .expect("search 1");
    assert_eq!(hits1.len(), 1);
    assert_eq!(store.health().await.unwrap().vector_cache_rows, 1);

    // Local write must invalidate/refresh cached rows via write_epoch bump.
    store
        .add_drawer(Drawer {
            id: "d2".to_owned(),
            content: "second coherent drawer".to_owned(),
            retrieval_text: Some("second coherent drawer".to_owned()),
            metadata: DrawerMetadata {
                content_kind: ContentKind::Prose,
                wing: "w".to_owned(),
                room: "r".to_owned(),
                source_file: None,
                chunk_index: 0,
                added_by: "test".to_owned(),
                filed_at: None,
            },
        })
        .await
        .expect("add d2");

    let hits2 = store
        .search(SearchQuery::new("second coherent"))
        .await
        .expect("search 2");
    assert!(hits2.iter().any(|h| h.drawer.id == "d2"));
    assert_eq!(store.health().await.unwrap().vector_cache_rows, 2);

    // Concurrent remine_all calls must serialize cleanly via remine_lock without colliding.
    let s1 = store.clone();
    let s2 = store.clone();
    let (res1, res2) = tokio::join!(
        tokio::spawn(async move { s1.remine_all(None).await }),
        tokio::spawn(async move { s2.remine_all(None).await }),
    );
    assert_eq!(res1.expect("join 1").expect("remine 1"), 2);
    assert_eq!(res2.expect("join 2").expect("remine 2"), 2);

    let trace = Trace::new();
    trace.init(json!({
        "store_meta": "None",
        "dim256_rows": 0,
        "dim512_rows": 0,
        "data_version": 0,
        "write_epoch": 0,
        "cache": null,
        "procs": [["p1", "Closed"], ["p2", "Closed"]],
        "legacy_injected": false,
        "remine_repaired": false,
        "searched_clean": false,
        "last_step": "Init"
    }));
    trace.step(
        "open",
        json!(["p1", dim_tok]),
        json!({
            "procs": [["p1", { "Open": { "dim": dim_tok } }], ["p2", "Closed"]],
            "last_step": "Open"
        }),
    );
    trace.step(
        "add_drawer",
        json!(["p1"]),
        json!({
            "store_meta": meta_tok,
            "dim256_rows": r256_1,
            "dim512_rows": r512_1,
            "write_epoch": 1,
            "last_step": "AddDrawer"
        }),
    );
    trace.step(
        "search",
        json!(["p1"]),
        json!({
            "cache": {
                "dim": dim_tok,
                "data_version": 0,
                "write_epoch": 1,
                "dim256_rows": r256_1,
                "dim512_rows": r512_1
            },
            "searched_clean": true,
            "last_step": "Search"
        }),
    );
    trace.step(
        "add_drawer",
        json!(["p1"]),
        json!({
            "dim256_rows": r256_2,
            "dim512_rows": r512_2,
            "write_epoch": 2,
            "last_step": "AddDrawer"
        }),
    );
    trace.step(
        "search",
        json!(["p1"]),
        json!({
            "cache": {
                "dim": dim_tok,
                "data_version": 0,
                "write_epoch": 2,
                "dim256_rows": r256_2,
                "dim512_rows": r512_2
            },
            "last_step": "Search"
        }),
    );
    trace.step(
        "begin_remine_all",
        json!(["p1", dim_tok]),
        json!({
            "procs": [["p1", { "Remining": { "target": dim_tok } }], ["p2", "Closed"]],
            "last_step": "BeginRemineAll"
        }),
    );
    trace.step(
        "commit_remine_all",
        json!(["p1"]),
        json!({
            "data_version": 1,
            "cache": null,
            "procs": [["p1", { "Open": { "dim": dim_tok } }], ["p2", "Closed"]],
            "last_step": "CommitRemineAll"
        }),
    );

    Spec::new(SPEC_PATH, Some("embedding_lifecycle"))
        .check(&trace)
        .expect("write + cache refresh + remine_all trace must conform");
}

#[test]
fn spock_rejects_regressed_embedding_lifecycle_traces() {
    let spec = Spec::new(SPEC_PATH, Some("embedding_lifecycle"));

    // 1. Issue #9: panicking on search when encountering a mismatched-dimension row.
    let panic_trace = Trace::new();
    panic_trace.init(json!({
        "store_meta": "None",
        "dim256_rows": 0,
        "dim512_rows": 0,
        "data_version": 0,
        "write_epoch": 0,
        "cache": null,
        "procs": [["p1", "Closed"], ["p2", "Closed"]],
        "legacy_injected": false,
        "remine_repaired": false,
        "searched_clean": false,
        "last_step": "Init"
    }));
    panic_trace.step(
        "load_legacy_mismatch",
        json!(["Dim512"]),
        json!({
            "store_meta": "Model512",
            "dim256_rows": 1,
            "dim512_rows": 1,
            "legacy_injected": true,
            "last_step": "LoadLegacyMismatch"
        }),
    );
    panic_trace.step(
        "open",
        json!(["p1", "Dim512"]),
        json!({
            "procs": [["p1", { "Open": { "dim": "Dim512" } }], ["p2", "Closed"]],
            "last_step": "Open"
        }),
    );
    panic_trace.step(
        "search",
        json!(["p1"]),
        json!({
            "procs": [["p1", "Panicked"], ["p2", "Closed"]],
            "last_step": "Search"
        }),
    );
    assert!(
        spec.check(&panic_trace).is_err(),
        "spec must reject search panic on dimension mismatch"
    );

    // 2. Stale cache after local write omits write_epoch increment.
    let stale_cache = Trace::new();
    stale_cache.init(json!({
        "store_meta": "None",
        "dim256_rows": 0,
        "dim512_rows": 0,
        "data_version": 0,
        "write_epoch": 0,
        "cache": null,
        "procs": [["p1", "Closed"], ["p2", "Closed"]],
        "legacy_injected": false,
        "remine_repaired": false,
        "searched_clean": false,
        "last_step": "Init"
    }));
    stale_cache.step(
        "open",
        json!(["p1", "Dim512"]),
        json!({
            "procs": [["p1", { "Open": { "dim": "Dim512" } }], ["p2", "Closed"]],
            "last_step": "Open"
        }),
    );
    stale_cache.step(
        "add_drawer",
        json!(["p1"]),
        json!({
            "store_meta": "Model512",
            "dim512_rows": 1,
            "write_epoch": 1,
            "last_step": "AddDrawer"
        }),
    );
    stale_cache.step(
        "search",
        json!(["p1"]),
        json!({
            "cache": {
                "dim": "Dim512",
                "data_version": 0,
                "write_epoch": 1,
                "dim256_rows": 0,
                "dim512_rows": 1
            },
            "last_step": "Search"
        }),
    );
    stale_cache.step(
        "add_drawer",
        json!(["p1"]),
        json!({
            "dim512_rows": 2,
            "write_epoch": 1,
            "last_step": "AddDrawer"
        }),
    );
    assert!(
        spec.check(&stale_cache).is_err(),
        "spec must reject local write that omits write_epoch bump (stale cache)"
    );

    // 3. Concurrent remine stomp: two processes enter Remining simultaneously.
    let concurrent_remine = Trace::new();
    concurrent_remine.init(json!({
        "store_meta": "None",
        "dim256_rows": 0,
        "dim512_rows": 0,
        "data_version": 0,
        "write_epoch": 0,
        "cache": null,
        "procs": [["p1", "Closed"], ["p2", "Closed"]],
        "legacy_injected": false,
        "remine_repaired": false,
        "searched_clean": false,
        "last_step": "Init"
    }));
    concurrent_remine.step(
        "open",
        json!(["p1", "Dim512"]),
        json!({
            "procs": [["p1", { "Open": { "dim": "Dim512" } }], ["p2", "Closed"]],
            "last_step": "Open"
        }),
    );
    concurrent_remine.step(
        "open",
        json!(["p2", "Dim512"]),
        json!({
            "procs": [
                ["p1", { "Open": { "dim": "Dim512" } }],
                ["p2", { "Open": { "dim": "Dim512" } }]
            ],
            "last_step": "Open"
        }),
    );
    concurrent_remine.step(
        "add_drawer",
        json!(["p1"]),
        json!({
            "store_meta": "Model512",
            "dim512_rows": 1,
            "write_epoch": 1,
            "last_step": "AddDrawer"
        }),
    );
    concurrent_remine.step(
        "begin_remine_all",
        json!(["p1", "Dim512"]),
        json!({
            "procs": [
                ["p1", { "Remining": { "target": "Dim512" } }],
                ["p2", { "Open": { "dim": "Dim512" } }]
            ],
            "last_step": "BeginRemineAll"
        }),
    );
    concurrent_remine.step(
        "begin_remine_all",
        json!(["p2", "Dim256"]),
        json!({
            "procs": [
                ["p1", { "Remining": { "target": "Dim512" } }],
                ["p2", { "Remining": { "target": "Dim256" } }]
            ],
            "last_step": "BeginRemineAll"
        }),
    );
    assert!(
        spec.check(&concurrent_remine).is_err(),
        "spec must reject two concurrent processes running remine_all"
    );
}

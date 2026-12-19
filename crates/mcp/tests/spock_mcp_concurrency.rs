use mempalace_mcp::McpServer;
use serde_json::json;
use spock_trace::{Spec, Trace};
use tempfile::tempdir;

const SPEC_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../spec/mcp_concurrency.spock"
);

#[test]
fn all_mcp_concurrency_spock_models_pass_check() {
    for model in ["mcp_concurrency", "mcp_concurrency_reachability"] {
        Spec::new(SPEC_PATH, Some(model)).assert_model_ok();
    }
    // `spock_trace::check_model` checks `Outcome::Ok` directly without applying `expect = ...`,
    // so assert that each negative bug-injection model fails with its expected property.
    for (model, expected_violation) in [
        ("bug_panic_poisons_mutex", "State::no_permanent_lock_poison"),
        (
            "bug_abort_leaks_lease",
            "State::clean_shutdown_releases_lease",
        ),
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
async fn real_mcp_server_concurrent_status_and_error_recovery_conform() {
    let tmp = tempdir().expect("tempdir");
    let palace = tmp.path().join("palace");
    let missing_model = tmp.path().join("no-model").to_string_lossy().to_string();

    let server = McpServer::open_with_palace_and_model(Some(palace), Some(missing_model))
        .await
        .expect("open mcp server");

    // Drive two concurrent client status requests and verify both finish Ok without blocking.
    let s1 = server.clone();
    let s2 = server.clone();
    let (res1, res2) = tokio::join!(s1.tool_status(), s2.tool_status());
    let status1 = res1.expect("c1 status ok");
    let status2 = res2.expect("c2 status ok");
    assert_eq!(status1["total_drawers"], 0);
    assert_eq!(status2["total_drawers"], 0);

    // Trigger an error path (missing local model during search) and confirm the DB lock stays usable.
    let search_err = server
        .tool_search("missing model query".to_owned(), 5, None, None, None)
        .await;
    assert!(
        search_err.is_err(),
        "search with missing local model returns Err"
    );
    let post_err_status = server
        .tool_status()
        .await
        .expect("status after error must succeed");
    assert_eq!(post_err_status["total_drawers"], 0);

    let trace = Trace::new();
    trace.init(json!({
        "clients": [["c1", "Idle"], ["c2", "Idle"]],
        "db_lock": "Free",
        "async_holds_lock": false,
        "sync_state": "Stopped",
        "sync_lease_held": false,
        "server_shutting_down": false,
        "completed_ok_count": 0,
        "clean_shutdown_done": false,
        "last_step": "Init"
    }));
    trace.step(
        "submit_request",
        json!(["c1", "Status"]),
        json!({
            "clients": [["c1", { "Queued": "Status" }], ["c2", "Idle"]],
            "last_step": "SubmitRequest"
        }),
    );
    trace.step(
        "submit_request",
        json!(["c2", "Status"]),
        json!({
            "clients": [
                ["c1", { "Queued": "Status" }],
                ["c2", { "Queued": "Status" }]
            ],
            "last_step": "SubmitRequest"
        }),
    );
    trace.step(
        "dispatch_blocking",
        json!(["c1"]),
        json!({
            "clients": [
                ["c1", { "Running": "Status" }],
                ["c2", { "Queued": "Status" }]
            ],
            "db_lock": { "HeldByWorker": "c1" },
            "last_step": "DispatchBlocking"
        }),
    );
    trace.step(
        "complete_ok",
        json!(["c1"]),
        json!({
            "clients": [
                ["c1", { "DoneOk": "Status" }],
                ["c2", { "Queued": "Status" }]
            ],
            "db_lock": "Free",
            "completed_ok_count": 1,
            "last_step": "CompleteOk"
        }),
    );
    trace.step(
        "dispatch_blocking",
        json!(["c2"]),
        json!({
            "clients": [
                ["c1", { "DoneOk": "Status" }],
                ["c2", { "Running": "Status" }]
            ],
            "db_lock": { "HeldByWorker": "c2" },
            "last_step": "DispatchBlocking"
        }),
    );
    trace.step(
        "complete_ok",
        json!(["c2"]),
        json!({
            "clients": [
                ["c1", { "DoneOk": "Status" }],
                ["c2", { "DoneOk": "Status" }]
            ],
            "db_lock": "Free",
            "completed_ok_count": 2,
            "last_step": "CompleteOk"
        }),
    );
    trace.step(
        "reset_client",
        json!(["c1"]),
        json!({
            "clients": [
                ["c1", "Idle"],
                ["c2", { "DoneOk": "Status" }]
            ],
            "last_step": "ResetClient"
        }),
    );
    trace.step(
        "submit_request",
        json!(["c1", "Search"]),
        json!({
            "clients": [
                ["c1", { "Queued": "Search" }],
                ["c2", { "DoneOk": "Status" }]
            ],
            "last_step": "SubmitRequest"
        }),
    );
    trace.step(
        "dispatch_blocking",
        json!(["c1"]),
        json!({
            "clients": [
                ["c1", { "Running": "Search" }],
                ["c2", { "DoneOk": "Status" }]
            ],
            "db_lock": { "HeldByWorker": "c1" },
            "last_step": "DispatchBlocking"
        }),
    );
    trace.step(
        "complete_err",
        json!(["c1"]),
        json!({
            "clients": [
                ["c1", { "DoneErr": "Search" }],
                ["c2", { "DoneOk": "Status" }]
            ],
            "db_lock": "Free",
            "last_step": "CompleteErr"
        }),
    );
    trace.step(
        "request_shutdown",
        json!([]),
        json!({
            "server_shutting_down": true,
            "last_step": "RequestShutdown"
        }),
    );

    Spec::new(SPEC_PATH, Some("mcp_concurrency"))
        .check(&trace)
        .expect("real McpServer concurrent request + error recovery trace must conform");
}

#[test]
fn spock_rejects_regressed_mcp_concurrency_traces() {
    let spec = Spec::new(SPEC_PATH, Some("mcp_concurrency"));

    // 1. Mutex poison hang after blocking worker panic.
    let poison_trace = Trace::new();
    poison_trace.init(json!({
        "clients": [["c1", "Idle"], ["c2", "Idle"]],
        "db_lock": "Free",
        "async_holds_lock": false,
        "sync_state": "Stopped",
        "sync_lease_held": false,
        "server_shutting_down": false,
        "completed_ok_count": 0,
        "clean_shutdown_done": false,
        "last_step": "Init"
    }));
    poison_trace.step(
        "submit_request",
        json!(["c1", "Search"]),
        json!({
            "clients": [["c1", { "Queued": "Search" }], ["c2", "Idle"]],
            "last_step": "SubmitRequest"
        }),
    );
    poison_trace.step(
        "dispatch_blocking",
        json!(["c1"]),
        json!({
            "clients": [["c1", { "Running": "Search" }], ["c2", "Idle"]],
            "db_lock": { "HeldByWorker": "c1" },
            "last_step": "DispatchBlocking"
        }),
    );
    poison_trace.step(
        "worker_panic",
        json!(["c1"]),
        json!({
            "clients": [["c1", { "DoneErr": "Search" }], ["c2", "Idle"]],
            "db_lock": "Poisoned",
            "last_step": "WorkerPanic"
        }),
    );
    assert!(
        spec.check(&poison_trace).is_err(),
        "spec must reject worker panic leaving db_lock permanently Poisoned"
    );

    // 2. Abort leaks SQLite lease.
    // NOTE: At sync commit 0a59d82, `McpServer::run_stdio()` in `crates/mcp/src/lib.rs:227`
    // still calls `background.abort()` instead of cooperative cancellation (targeted by Wave 2).
    let abort_leak = Trace::new();
    abort_leak.init(json!({
        "clients": [["c1", "Idle"], ["c2", "Idle"]],
        "db_lock": "Free",
        "async_holds_lock": false,
        "sync_state": "Stopped",
        "sync_lease_held": false,
        "server_shutting_down": false,
        "completed_ok_count": 0,
        "clean_shutdown_done": false,
        "last_step": "Init"
    }));
    abort_leak.step(
        "start_sync",
        json!([]),
        json!({
            "sync_state": "Running",
            "sync_lease_held": true,
            "last_step": "StartSync"
        }),
    );
    abort_leak.step(
        "request_shutdown",
        json!([]),
        json!({
            "server_shutting_down": true,
            "sync_state": "Aborted",
            "sync_lease_held": true,
            "last_step": "RequestShutdown"
        }),
    );
    assert!(
        spec.check(&abort_leak).is_err(),
        "spec must reject aborting background sync while leaking the SQLite lease"
    );

    // 3. Async runtime thread holding blocking SQLite lock.
    let async_lock = Trace::new();
    async_lock.init(json!({
        "clients": [["c1", "Idle"], ["c2", "Idle"]],
        "db_lock": "Free",
        "async_holds_lock": true,
        "sync_state": "Stopped",
        "sync_lease_held": false,
        "server_shutting_down": false,
        "completed_ok_count": 0,
        "clean_shutdown_done": false,
        "last_step": "Init"
    }));
    assert!(
        spec.check(&async_lock).is_err(),
        "spec must reject async thread holding blocking DB lock"
    );
}

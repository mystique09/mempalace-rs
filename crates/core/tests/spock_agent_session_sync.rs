use std::{
    collections::{HashMap, HashSet},
    fs,
    io::Write,
    sync::Mutex,
};

use async_trait::async_trait;
use mempalace_core::{
    AgentSessionCheckpoint, AgentSessionCommit, AgentSessionSelection, AgentSessionStore,
    AgentSessionSyncOptions, AgentSessionsConfig, MempalaceError, Result, sync_agent_sessions,
};
use serde_json::json;
use spock_trace::{Spec, Trace};
use tempfile::tempdir;

const SPEC_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../spec/agent_session_sync.spock"
);

#[derive(Default)]
struct FencedMemoryState {
    checkpoints: HashMap<(String, String), AgentSessionCheckpoint>,
    roots: HashSet<(String, String)>,
    drawers: HashMap<String, Vec<String>>,
    lease: Option<(String, i64)>,
    expire_before_next_commit: bool,
    fenced_commits: Vec<(bool, Option<String>, u64, u64)>,
}

#[derive(Default)]
struct FencedMemoryStore {
    state: Mutex<FencedMemoryState>,
}

#[async_trait]
impl AgentSessionStore for FencedMemoryStore {
    async fn agent_session_checkpoint(
        &self,
        adapter: &str,
        source_key: &str,
    ) -> Result<Option<AgentSessionCheckpoint>> {
        Ok(self
            .state
            .lock()
            .expect("lock")
            .checkpoints
            .get(&(adapter.to_owned(), source_key.to_owned()))
            .cloned())
    }

    async fn agent_session_root_initialized(&self, adapter: &str, root: &str) -> Result<bool> {
        Ok(self
            .state
            .lock()
            .expect("lock")
            .roots
            .contains(&(adapter.to_owned(), root.to_owned())))
    }

    async fn mark_agent_session_root_initialized(&self, adapter: &str, root: &str) -> Result<()> {
        self.state
            .lock()
            .expect("lock")
            .roots
            .insert((adapter.to_owned(), root.to_owned()));
        Ok(())
    }

    async fn commit_agent_session_sync(&self, commit: AgentSessionCommit) -> Result<usize> {
        self.commit_agent_session_sync_fenced(commit, None, 0).await
    }

    async fn commit_agent_session_sync_fenced(
        &self,
        commit: AgentSessionCommit,
        lease_owner: Option<&str>,
        now_ms: i64,
    ) -> Result<usize> {
        let mut state = self.state.lock().expect("lock");
        if state.expire_before_next_commit {
            state.expire_before_next_commit = false;
            if let Some((_, expires_at)) = state.lease.as_mut() {
                *expires_at = now_ms - 1;
            }
        }
        if let Some(owner) = lease_owner {
            let valid = state
                .lease
                .as_ref()
                .is_some_and(|(held_owner, expires_at)| {
                    held_owner == owner && *expires_at >= now_ms
                });
            if !valid {
                return Err(MempalaceError::AgentSessionSync(
                    "lease expired or stolen before commit".to_owned(),
                ));
            }
        }
        assert!(
            commit.checkpoint.byte_offset <= commit.checkpoint.file_size,
            "checkpoint byte_offset ({}) must not exceed file_size ({})",
            commit.checkpoint.byte_offset,
            commit.checkpoint.file_size
        );
        let written = commit.drawers.len();
        state.fenced_commits.push((
            commit.replace_source,
            lease_owner.map(str::to_owned),
            commit.checkpoint.byte_offset,
            commit.checkpoint.file_size,
        ));
        let source_path = commit.checkpoint.source_path.clone();
        if commit.replace_source {
            state.drawers.remove(&source_path);
        }
        state
            .drawers
            .entry(source_path)
            .or_default()
            .extend(commit.drawers.into_iter().map(|d| d.content));
        state.checkpoints.insert(
            (
                commit.checkpoint.adapter.clone(),
                commit.checkpoint.source_key.clone(),
            ),
            commit.checkpoint,
        );
        Ok(written)
    }

    async fn try_acquire_agent_session_lease(
        &self,
        owner: &str,
        now_ms: i64,
        expires_at_ms: i64,
    ) -> Result<bool> {
        let mut state = self.state.lock().expect("lock");
        let can_take = match state.lease.as_ref() {
            None => true,
            Some((held_owner, expires_at)) => held_owner == owner || *expires_at < now_ms,
        };
        if can_take {
            state.lease = Some((owner.to_owned(), expires_at_ms));
        }
        Ok(can_take)
    }

    async fn renew_agent_session_lease(&self, owner: &str, expires_at_ms: i64) -> Result<bool> {
        let mut state = self.state.lock().expect("lock");
        if let Some((held_owner, expires_at)) = state.lease.as_mut()
            && held_owner == owner
        {
            *expires_at = expires_at_ms;
            return Ok(true);
        }
        Ok(false)
    }

    async fn release_agent_session_lease(&self, owner: &str) -> Result<()> {
        let mut state = self.state.lock().expect("lock");
        if state
            .lease
            .as_ref()
            .is_some_and(|(held_owner, _)| held_owner == owner)
        {
            state.lease = None;
        }
        Ok(())
    }
}

fn codex_turn(session_id: &str, user_msg: &str, assistant_msg: &str) -> String {
    format!(
        "{{\"timestamp\":\"2026-07-15T01:00:00Z\",\"type\":\"session_meta\",\"payload\":{{\"id\":\"{session_id}\",\"cwd\":\"/repo\"}}}}\n\
         {{\"timestamp\":\"2026-07-15T01:01:00Z\",\"type\":\"event_msg\",\"payload\":{{\"type\":\"user_message\",\"client_id\":\"prompt-1\",\"message\":\"{user_msg}\"}}}}\n\
         {{\"timestamp\":\"2026-07-15T01:02:00Z\",\"type\":\"response_item\",\"payload\":{{\"type\":\"message\",\"role\":\"assistant\",\"phase\":\"final_answer\",\"content\":[{{\"type\":\"output_text\",\"text\":\"{assistant_msg}\"}}]}}}}\n"
    )
}

#[test]
fn all_agent_session_sync_spock_models_pass_check() {
    for model in ["agent_session_sync", "agent_session_sync_reachability"] {
        Spec::new(SPEC_PATH, Some(model)).assert_model_ok();
    }
    // `spock_trace::check_model` checks `Outcome::Ok` directly without applying `expect = ...`,
    // so assert that each negative bug-injection model fails with its expected property.
    for (model, expected_violation) in [
        (
            "bug_unfenced_commit_after_lease_expiry",
            "State::fenced_commit_exclusive",
        ),
        (
            "bug_append_after_truncation",
            "State::no_append_after_rewrite",
        ),
        (
            "bug_stale_file_size_lt_offset",
            "State::checkpoint_offset_bounded",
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
async fn real_sync_append_rewrite_and_peer_lease_preservation_conform() {
    let tmp = tempdir().expect("tempdir");
    let codex_dir = tmp.path().join("codex");
    fs::create_dir_all(&codex_dir).expect("mkdir");
    let session_file = codex_dir.join("rollout-1.jsonl");
    let turn1 = codex_turn("sess-1", "first question", "first answer");
    fs::write(&session_file, &turn1).expect("write turn1");

    let mut config = AgentSessionsConfig::default();
    config.sources.codex.enabled = true;
    config.sources.codex.path = Some(codex_dir.clone());
    config.sources.codex.wing = "wing_codex".to_owned();

    let store = FencedMemoryStore::default();

    // 1. Initial backfill (replace_source = true in real sync for a brand-new source).
    let report1 = sync_agent_sessions(
        &store,
        &config,
        AgentSessionSyncOptions {
            selection: AgentSessionSelection::Codex,
            dry_run: false,
            allow_initial_backfill: true,
        },
    )
    .await
    .expect("initial backfill");
    assert_eq!(report1.files_reconciled, 1);
    assert_eq!(report1.drawers_written, 1);

    // 2. Append a complete second turn: real sync must take append path (replace_source = false).
    let turn2 = "{\"timestamp\":\"2026-07-15T01:03:00Z\",\"type\":\"event_msg\",\"payload\":{\"type\":\"user_message\",\"client_id\":\"prompt-2\",\"message\":\"second question\"}}\n\
                 {\"timestamp\":\"2026-07-15T01:04:00Z\",\"type\":\"response_item\",\"payload\":{\"type\":\"message\",\"role\":\"assistant\",\"phase\":\"final_answer\",\"content\":[{\"type\":\"output_text\",\"text\":\"second answer\"}]}}\n";
    let mut file = fs::OpenOptions::new()
        .append(true)
        .open(&session_file)
        .expect("open for append");
    file.write_all(turn2.as_bytes()).expect("append turn2");
    file.flush().expect("flush append");
    let report2 = sync_agent_sessions(
        &store,
        &config,
        AgentSessionSyncOptions {
            selection: AgentSessionSelection::Codex,
            dry_run: false,
            allow_initial_backfill: false,
        },
    )
    .await
    .expect("append sync");
    assert_eq!(report2.files_appended, 1);
    assert_eq!(report2.drawers_written, 1);

    // 3. Rewrite/truncate the file: real sync must reconcile with replace_source = true, never append.
    let rewritten = codex_turn("sess-1", "rewritten question", "rewritten answer");
    fs::write(&session_file, &rewritten).expect("rewrite file");
    let report3 = sync_agent_sessions(
        &store,
        &config,
        AgentSessionSyncOptions {
            selection: AgentSessionSelection::Codex,
            dry_run: false,
            allow_initial_backfill: false,
        },
    )
    .await
    .expect("rewrite reconcile sync");
    assert_eq!(report3.files_reconciled, 1);
    assert_eq!(report3.files_appended, 0);

    {
        let state = store.state.lock().expect("lock");
        assert!(state.lease.is_none(), "lease released after sync");
        assert_eq!(state.fenced_commits.len(), 3);
        assert!(state.fenced_commits[0].0, "initial commit replaces");
        assert!(!state.fenced_commits[1].0, "append commit does not replace");
        assert!(state.fenced_commits[2].0, "rewrite commit replaces");
        for (_, owner, byte_offset, file_size) in &state.fenced_commits {
            assert!(owner.is_some(), "every commit passes lease owner");
            assert!(byte_offset <= file_size, "byte_offset <= file_size");
        }
    }

    // 4. Verify releasing a non-owner lease preserves the peer's lease.
    assert!(
        store
            .try_acquire_agent_session_lease("w1", 0, 10_000)
            .await
            .unwrap()
    );
    store.release_agent_session_lease("w2").await.unwrap();
    assert_eq!(
        store
            .state
            .lock()
            .unwrap()
            .lease
            .as_ref()
            .map(|(o, _)| o.as_str()),
        Some("w1"),
        "w2 releasing must preserve w1's lease"
    );
    store.release_agent_session_lease("w1").await.unwrap();

    // 5. Record matching abstract trace over the spec's bounded domain and check conformance.
    let trace = Trace::new();
    trace.init(json!({
        "clock": 0,
        "lease": "None",
        "file": { "size": 1, "epoch": 0 },
        "checkpoint": { "byte_offset": 0, "file_size": 1, "epoch": 0 },
        "workers": [["w1", "Idle"], ["w2", "Idle"]],
        "committed_replace": false,
        "committed_append": false,
        "last_actor": null,
        "last_step": "Init"
    }));
    trace.step(
        "acquire_lease",
        json!(["w1"]),
        json!({
            "lease": { "Held": { "owner": "w1", "expires_at": 1 } },
            "last_step": "AcquireLease"
        }),
    );
    trace.step(
        "file_append",
        json!([]),
        json!({
            "file": { "size": 2, "epoch": 0 },
            "last_step": "FileAppend"
        }),
    );
    trace.step(
        "begin_sync",
        json!(["w1"]),
        json!({
            "workers": [
                ["w1", { "Syncing": { "file_epoch": 0, "base_size": 1, "parsed_end": 2, "replace_source": false } }],
                ["w2", "Idle"]
            ],
            "last_step": "BeginSync"
        }),
    );
    trace.step(
        "commit",
        json!(["w1"]),
        json!({
            "checkpoint": { "byte_offset": 2, "file_size": 2, "epoch": 0 },
            "workers": [["w1", "Idle"], ["w2", "Idle"]],
            "committed_append": true,
            "last_step": "Commit"
        }),
    );
    trace.step(
        "file_rewrite",
        json!([1]),
        json!({
            "file": { "size": 1, "epoch": 1 },
            "last_step": "FileRewrite"
        }),
    );
    trace.step(
        "begin_sync",
        json!(["w1"]),
        json!({
            "workers": [
                ["w1", { "Syncing": { "file_epoch": 1, "base_size": 2, "parsed_end": 1, "replace_source": true } }],
                ["w2", "Idle"]
            ],
            "last_step": "BeginSync"
        }),
    );
    trace.step(
        "commit",
        json!(["w1"]),
        json!({
            "checkpoint": { "byte_offset": 1, "file_size": 2, "epoch": 1 },
            "workers": [["w1", "Idle"], ["w2", "Idle"]],
            "committed_replace": true,
            "last_step": "Commit"
        }),
    );
    trace.step(
        "release_lease",
        json!(["w2"]),
        json!({
            "lease": { "Held": { "owner": "w1", "expires_at": 1 } },
            "last_actor": "w2",
            "last_step": "ReleaseLease"
        }),
    );
    trace.step(
        "release_lease",
        json!(["w1"]),
        json!({
            "lease": "None",
            "last_actor": "w1",
            "last_step": "ReleaseLease"
        }),
    );

    Spec::new(SPEC_PATH, Some("agent_session_sync"))
        .check(&trace)
        .expect("real agent session sync lifecycle must conform");
}

#[tokio::test]
async fn real_sync_rejects_commit_after_lease_expiry() {
    let tmp = tempdir().expect("tempdir");
    let codex_dir = tmp.path().join("codex");
    fs::create_dir_all(&codex_dir).expect("mkdir");
    fs::write(
        codex_dir.join("rollout-exp.jsonl"),
        codex_turn("sess-exp", "q", "a"),
    )
    .expect("write");

    let mut config = AgentSessionsConfig::default();
    config.sources.codex.enabled = true;
    config.sources.codex.path = Some(codex_dir);

    let store = FencedMemoryStore::default();
    store.state.lock().expect("lock").expire_before_next_commit = true;

    let err = sync_agent_sessions(
        &store,
        &config,
        AgentSessionSyncOptions {
            selection: AgentSessionSelection::Codex,
            dry_run: false,
            allow_initial_backfill: true,
        },
    )
    .await
    .expect_err("expired lease must abort commit");
    assert!(matches!(err, MempalaceError::AgentSessionSync(_)));
    assert!(store.state.lock().expect("lock").checkpoints.is_empty());
}

#[test]
fn spock_rejects_regressed_agent_session_sync_traces() {
    let spec = Spec::new(SPEC_PATH, Some("agent_session_sync"));

    // 1. Unfenced commit after lease expiry.
    let expired_commit = Trace::new();
    expired_commit.init(json!({
        "clock": 0,
        "lease": "None",
        "file": { "size": 1, "epoch": 0 },
        "checkpoint": { "byte_offset": 0, "file_size": 1, "epoch": 0 },
        "workers": [["w1", "Idle"], ["w2", "Idle"]],
        "committed_replace": false,
        "committed_append": false,
        "last_actor": null,
        "last_step": "Init"
    }));
    expired_commit.step(
        "acquire_lease",
        json!(["w1"]),
        json!({
            "lease": { "Held": { "owner": "w1", "expires_at": 1 } },
            "last_step": "AcquireLease"
        }),
    );
    expired_commit.step(
        "begin_sync",
        json!(["w1"]),
        json!({
            "workers": [
                ["w1", { "Syncing": { "file_epoch": 0, "base_size": 1, "parsed_end": 1, "replace_source": false } }],
                ["w2", "Idle"]
            ],
            "last_step": "BeginSync"
        }),
    );
    expired_commit.step(
        "tick",
        json!([]),
        json!({ "clock": 1, "last_step": "Tick" }),
    );
    expired_commit.step(
        "commit",
        json!(["w1"]),
        json!({
            "checkpoint": { "byte_offset": 1, "file_size": 1, "epoch": 0 },
            "workers": [["w1", "Idle"], ["w2", "Idle"]],
            "committed_append": true,
            "last_step": "Commit"
        }),
    );
    assert!(
        spec.check(&expired_commit).is_err(),
        "spec must reject commit after lease expiry"
    );

    // 2. Append commit after file rewrite/truncation.
    let append_after_trunc = Trace::new();
    append_after_trunc.init(json!({
        "clock": 0,
        "lease": "None",
        "file": { "size": 1, "epoch": 0 },
        "checkpoint": { "byte_offset": 0, "file_size": 1, "epoch": 0 },
        "workers": [["w1", "Idle"], ["w2", "Idle"]],
        "committed_replace": false,
        "committed_append": false,
        "last_actor": null,
        "last_step": "Init"
    }));
    append_after_trunc.step(
        "acquire_lease",
        json!(["w1"]),
        json!({
            "lease": { "Held": { "owner": "w1", "expires_at": 1 } },
            "last_step": "AcquireLease"
        }),
    );
    append_after_trunc.step(
        "begin_sync",
        json!(["w1"]),
        json!({
            "workers": [
                ["w1", { "Syncing": { "file_epoch": 0, "base_size": 1, "parsed_end": 1, "replace_source": false } }],
                ["w2", "Idle"]
            ],
            "last_step": "BeginSync"
        }),
    );
    append_after_trunc.step(
        "file_rewrite",
        json!([1]),
        json!({ "file": { "size": 1, "epoch": 1 }, "last_step": "FileRewrite" }),
    );
    append_after_trunc.step(
        "commit",
        json!(["w1"]),
        json!({
            "checkpoint": { "byte_offset": 1, "file_size": 1, "epoch": 0 },
            "workers": [["w1", "Idle"], ["w2", "Idle"]],
            "committed_append": true,
            "last_step": "Commit"
        }),
    );
    assert!(
        spec.check(&append_after_trunc).is_err(),
        "spec must reject append commit after truncation/rewrite"
    );

    // 3. Stale file_size < byte_offset recorded on checkpoint.
    let stale_size = Trace::new();
    stale_size.init(json!({
        "clock": 0,
        "lease": "None",
        "file": { "size": 1, "epoch": 0 },
        "checkpoint": { "byte_offset": 0, "file_size": 1, "epoch": 0 },
        "workers": [["w1", "Idle"], ["w2", "Idle"]],
        "committed_replace": false,
        "committed_append": false,
        "last_actor": null,
        "last_step": "Init"
    }));
    stale_size.step(
        "acquire_lease",
        json!(["w1"]),
        json!({
            "lease": { "Held": { "owner": "w1", "expires_at": 1 } },
            "last_step": "AcquireLease"
        }),
    );
    stale_size.step(
        "file_append",
        json!([]),
        json!({ "file": { "size": 2, "epoch": 0 }, "last_step": "FileAppend" }),
    );
    stale_size.step(
        "begin_sync",
        json!(["w1"]),
        json!({
            "workers": [
                ["w1", { "Syncing": { "file_epoch": 0, "base_size": 1, "parsed_end": 2, "replace_source": false } }],
                ["w2", "Idle"]
            ],
            "last_step": "BeginSync"
        }),
    );
    stale_size.step(
        "commit",
        json!(["w1"]),
        json!({
            "checkpoint": { "byte_offset": 2, "file_size": 1, "epoch": 0 },
            "workers": [["w1", "Idle"], ["w2", "Idle"]],
            "committed_append": true,
            "last_step": "Commit"
        }),
    );
    assert!(
        spec.check(&stale_size).is_err(),
        "spec must reject checkpoint with file_size < byte_offset"
    );

    // 4. Non-owner deleting peer's active lease.
    let peer_delete = Trace::new();
    peer_delete.init(json!({
        "clock": 0,
        "lease": "None",
        "file": { "size": 1, "epoch": 0 },
        "checkpoint": { "byte_offset": 0, "file_size": 1, "epoch": 0 },
        "workers": [["w1", "Idle"], ["w2", "Idle"]],
        "committed_replace": false,
        "committed_append": false,
        "last_actor": null,
        "last_step": "Init"
    }));
    peer_delete.step(
        "acquire_lease",
        json!(["w1"]),
        json!({
            "lease": { "Held": { "owner": "w1", "expires_at": 1 } },
            "last_step": "AcquireLease"
        }),
    );
    peer_delete.step(
        "release_lease",
        json!(["w2"]),
        json!({
            "lease": "None",
            "last_actor": "w2",
            "last_step": "ReleaseLease"
        }),
    );
    assert!(
        spec.check(&peer_delete).is_err(),
        "spec must reject non-owner deleting peer lease"
    );
}

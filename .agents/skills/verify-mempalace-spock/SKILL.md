---
name: verify-mempalace-spock
description: Formally verify MemPalace's embedding lifecycle (Issue #9), agent-session sync leases and checkpoints, MCP blocking-pool concurrency and shutdown, and temporal knowledge graph invariants using Spock 0.18.0 and spock_trace conformance tests. Use when changing crates/store/src/lib.rs, crates/core/src/agent_sessions.rs, crates/core/src/knowledge_graph.rs, crates/mcp/src/lib.rs, or any file under spec/.
---

# Verify MemPalace with Spock

Run these checks whenever you change SQLite storage/embedding metadata, vector caching, remine logic, agent-session sync leases/checkpoints, knowledge-graph writes/temporal queries, or MCP concurrency/shutdown.

Tooling: **Spock 0.18.0** (`spock` CLI + `spock_trace = "0.18.0"` dev-dependency with `features = ["check", "tracing"]`). Spock was chosen because all four high-risk areas are small concurrent/stateful protocols where ordering bugs, stale state, and crash/expiry races evade hand-written unit tests, while explicit-state model checking covers every interleaving within the stated bounds and `spock_trace` checks real Rust execution traces inside `cargo test`.

## Sync Commit

- Last confirmed sync commit: **`0a59d82`** (`feat(store,core,spec): harden SQLite, optimize search, fix sync/KG bugs, add Spock specs`).
- Wave 2 is expected to wire graceful cooperative cancellation into MCP (`crates/mcp/src/lib.rs`) and CLI surfaces.
- **Only move the sync commit forward** after confirming that every `.spock` model and `spock_*` conformance test still accurately describes the covered Rust code at the new commit.

> **Open finding at `0a59d82`:** `McpServer::run_stdio()` (`crates/mcp/src/lib.rs:220-230`) still calls `background.abort()` on line 227 instead of cooperative cancellation that waits for lease release. The `mcp_concurrency` spec models the target clean-shutdown contract (`Stopping -> Stopped` with `sync_lease_held == false`), and `bug_abort_leaks_lease` proves the abort path violates `clean_shutdown_releases_lease`. Do not weaken the invariant to match `background.abort()`.

## Coverage Record

| Spec file | Models (18 total) | Rust source files & functions covered | Conformance test suite |
| --- | --- | --- | --- |
| `spec/embedding_lifecycle.spock` | `embedding_lifecycle`, `embedding_lifecycle_reachability`, `bug_panic_on_dim_mismatch`, `bug_stale_cache_after_local_write`, `bug_concurrent_remine_stomp` | `crates/store/src/lib.rs`: `VectorIndexCache` (L343), `VectorIndexCache::is_coherent` (L458), `SqliteMemoryStore::health` (L883), `SqliteMemoryStore::remine_mismatched` (L954), `SqliteMemoryStore::remine_all` (L1081), `SqliteMemoryStore::remine_all_inner` (L1097), `ensure_embedding_metadata_for` (L2118) | `crates/store/tests/spock_embedding_lifecycle.rs` |
| `spec/agent_session_sync.spock` | `agent_session_sync`, `agent_session_sync_reachability`, `bug_unfenced_commit_after_lease_expiry`, `bug_append_after_truncation`, `bug_stale_file_size_lt_offset` | `crates/core/src/agent_sessions.rs`: `sync_agent_sessions` (L182), `sync_agent_sessions_with_progress` (L190), `sync_agent_sessions_cancellable` (L198), `renew_sync_lease` (L435), `sync_claude_memory_file` (L458), `sync_claude_file` (L573), `sync_codex_file` (L687); `crates/store/src/lib.rs`: `commit_agent_session_sync_inner` (L677), `try_acquire_agent_session_lease` (L2057), `renew_agent_session_lease` (L2080), `release_agent_session_lease` (L2094) | `crates/core/tests/spock_agent_session_sync.rs` |
| `spec/knowledge_graph_temporal.spock` | `knowledge_graph_temporal`, `knowledge_graph_reachability`, `bug_toctou_duplicate_active_triple`, `bug_replace_orphans_entity` | `crates/core/src/knowledge_graph.rs`: `KnowledgeGraph::add_entity` (L106), `KnowledgeGraph::add_triple` (L130), `KnowledgeGraph::invalidate` (L200), `KnowledgeGraph::query_entity` (L225), `KnowledgeGraph::query_relationship` (L293) | `crates/core/tests/spock_knowledge_graph.rs` |
| `spec/mcp_concurrency.spock` | `mcp_concurrency`, `mcp_concurrency_reachability`, `bug_panic_poisons_mutex`, `bug_abort_leaks_lease` | `crates/mcp/src/lib.rs`: `McpServer::run_stdio` (L220), `McpServer::spawn_background_session_sync` (L232), `McpServer::tool_status` (L257), `McpServer::tool_search` (L339); `crates/store/src/lib.rs`: `with_locked_conn` (L2108) | `crates/mcp/tests/spock_mcp_concurrency.rs` |

## Commands

Run from the repository root (on Windows PowerShell 5.1, chain with `;` and check `$LASTEXITCODE`, never `&&` or `||`):

```powershell
spock fmt --check spec/
spock lint spec/
spock check spec/embedding_lifecycle.spock
spock check spec/agent_session_sync.spock
spock check spec/mcp_concurrency.spock
spock check spec/knowledge_graph_temporal.spock
cargo test --workspace --test 'spock_*'
cargo clippy -p mempalace-core -p mempalace-store -p mempalace-mcp --tests -- -D warnings
cargo hakari generate --diff
cargo fmt --all -- --check
```

Note: At commit `0a59d82`, `spock fmt --check spec/` flags formatting diffs in all four `.spock` files. Running `spock fmt spec/` fixes formatting when editing specs.

## Plain-Language Properties and Harm

### `embedding_lifecycle.spock`
- `no_panic_on_search`: Searching a store that contains mismatched-dimension legacy embeddings must never panic (Issue #9 harm: crashes MCP/CLI search).
- `at_most_one_reminer`: At most one process runs a full `remine_all` migration at a time (harm: concurrent remines stomp migration state or temp tables).
- `cache_coherent`: A warm `VectorIndexCache` whose `data_version` and `write_epoch` match SQLite must hold the same row counts as SQLite (harm: silent stale search results after writes).
- `no_mixed_dim_writes`: Adding a drawer under matching `store_metadata` only writes rows of that model's dimension (harm: corrupts the store with mixed vector lengths).
- `remine_atomic`: Committing a full remine leaves all rows matching the new `store_metadata` (harm: half-migrated store).

### `agent_session_sync.spock`
- `checkpoint_offset_bounded`: Recorded `checkpoint.byte_offset` never exceeds recorded `checkpoint.file_size` (harm: corrupt resume cursor skips or rejects valid appends).
- `fenced_commit_exclusive`: A commit only succeeds while the committing worker holds an unexpired lease checked inside the commit transaction (harm: zombie worker overwrites a newer worker's state).
- `no_append_after_rewrite`: An append commit (`replace_source == false`) never runs after the source file was truncated or rewritten (harm: mixes lines from old and new file epochs).
- `release_preserves_peer_lease`: Releasing a lease only deletes the caller's own lease row (harm: drops mutual exclusion while another worker is still running).

### `knowledge_graph_temporal.spock`
- `at_most_one_active_triple`: At most one active (`valid_to IS NULL`) triple exists for each `(subject, predicate, object)` (harm: duplicate current facts corrupt queries and invalidation).
- `referential_integrity`: Every stored triple's subject and object exist in `entities` (harm: orphaned facts when `INSERT OR REPLACE` deletes and re-inserts a row).
- `temporal_query_sound`: `as_of` filtering matches inclusive interval semantics `valid_from <= t <= valid_to` (harm: wrong historical answers on boundary dates).

### `mcp_concurrency.spock`
- `no_permanent_lock_poison`: A blocking worker panic must not leave the SQLite mutex permanently poisoned (harm: all subsequent MCP tool calls fail or hang until restart).
- `no_async_thread_holds_lock`: Async runtime threads never hold the blocking SQLite connection lock (harm: stalls the Tokio executor across unrelated requests).
- `clean_shutdown_releases_lease`: Stopping or aborting background session sync leaves no SQLite lease held (harm: next server startup is blocked until lease TTL expires).
- `no_request_hang` (liveness): From every reachable state, every client can complete its request (`DoneOk` or `DoneErr`).

## Scope, Bounds, Assumptions, and Explicit Gaps

- **Bounds:**
  - `embedding_lifecycle`: `Proc = {p1, p2}`, `Dim = {Dim256, Dim512}`, `Version = 0..=2`, `RowCount = 0..=2`.
  - `agent_session_sync`: `Worker = {w1, w2}`, `Clock = 0..=3`, `BytePos = 0..=3`, `Epoch = 0..=2`.
  - `knowledge_graph_temporal`: `Writer = {w1, w2}`, `Entity = {alice, bob}`, `Time = 0..=2`, `SlotId = 0..=1`.
  - `mcp_concurrency`: `Client = {c1, c2}`, `completed_ok_count = 0..=2`.
- **Assumptions & projections:**
  - `embedding_lifecycle` maps SQLite `PRAGMA data_version` (cross-connection counter starting at 1) to a logical `data_version` (`0..=2`) bumped by remine commits. Real `SqliteMemoryStore` integration tests load `minishlab/potion-code-16M-v2` offline from the local HuggingFace/MemPalace cache when present, and fall back to offline `health()` + schema checks when no local weights exist (never downloading from the network).
  - `agent_session_sync` drives real `sync_agent_sessions` against temp JSONL files using an in-memory `AgentSessionStore` mirroring SQLite lease-fencing semantics (`owner == ?1 AND expires_at_ms >= ?2`).
  - `mcp_concurrency` exercises real `McpServer` concurrent `tool_status()` and error recovery (`tool_search` with a missing model path). Cooperative shutdown is not yet wired in `McpServer::run_stdio()` at `0a59d82`.
- **Explicit gaps (NOT verified here):**
  - Cross-process OS file-lock and WAL crash-recovery durability beyond SQLite's documented guarantees.
  - Unbounded row counts, multi-wing partial remines, and vector-cache eviction when `MEMPALACE_VECTOR_CACHE_MAX_MB` is exceeded.
  - Full `rmcp` stdio transport framing, JSON-RPC cancellation, and `mempalace-rs` CLI argument parsing.
  - Claude lineage pruning and multi-batch >10k-record JSONL parsing edge cases inside `agent_sessions.rs`.
  - Model dimension correctness for models other than the two-variant `{Dim256, Dim512}` abstraction.
  - `KnowledgeGraph` mutex-poison recovery (currently returns `MempalaceError::LockPoisoned("knowledge_graph_connection")` rather than clearing poison).

## Failed Mutation Checks

Every invariant guarded by these specs has been proven able to fail both in Spock model checking (via negative `expect = ...` models checked by `spock check` CLI and via `Spec::check_model()` returning the expected violation inside `cargo test`, since `spock_trace 0.18.0`'s `check_model` reports `Outcome::Ok` directly without applying `expect`) and in Rust conformance tests (via rejected regressed traces):

| Defect injected | Model proving failure | Expected violation | Regressed Rust trace test |
| --- | --- | --- | --- |
| Panic when search reads mismatched-dim row (Issue #9) | `bug_panic_on_dim_mismatch` | `invariant(State::no_panic_on_search)` | `spock_rejects_regressed_embedding_lifecycle_traces` |
| Local write omits `write_epoch` bump (stale cache) | `bug_stale_cache_after_local_write` | `invariant(State::cache_coherent)` | `spock_rejects_regressed_embedding_lifecycle_traces` |
| Concurrent `remine_all` without mutex guard | `bug_concurrent_remine_stomp` | `invariant(State::at_most_one_reminer)` | `spock_rejects_regressed_embedding_lifecycle_traces` |
| Unfenced commit after lease expiry | `bug_unfenced_commit_after_lease_expiry` | `step_property(State::fenced_commit_exclusive)` | `spock_rejects_regressed_agent_session_sync_traces` |
| Append commit after file rewrite/truncation | `bug_append_after_truncation` | `step_property(State::no_append_after_rewrite)` | `spock_rejects_regressed_agent_session_sync_traces` |
| Stale `file_size < byte_offset` checkpoint | `bug_stale_file_size_lt_offset` | `invariant(State::checkpoint_offset_bounded)` | `spock_rejects_regressed_agent_session_sync_traces` |
| Non-owner deleting peer's active lease | (step property check) | `step_property(State::release_preserves_peer_lease)` | `spock_rejects_regressed_agent_session_sync_traces` |
| Worker panic leaves mutex poisoned | `bug_panic_poisons_mutex` | `invariant(State::no_permanent_lock_poison)` | `spock_rejects_regressed_mcp_concurrency_traces` |
| Aborting background sync leaks SQLite lease | `bug_abort_leaks_lease` | `invariant(State::clean_shutdown_releases_lease)` | `spock_rejects_regressed_mcp_concurrency_traces` |
| Async thread holds blocking SQLite lock | (invariant check) | `invariant(State::no_async_thread_holds_lock)` | `spock_rejects_regressed_mcp_concurrency_traces` |
| Check-then-insert TOCTOU duplicate active triple | `bug_toctou_duplicate_active_triple` | `invariant(State::at_most_one_active_triple)` | `spock_rejects_regressed_knowledge_graph_traces` |
| `INSERT OR REPLACE` deletes entity and orphans triple | `bug_replace_orphans_entity` | `invariant(State::referential_integrity)` | `spock_rejects_regressed_knowledge_graph_traces` |

## Real Bug vs. Model Drift

1. **Reproduce in the Rust code first.** If a `spock_*` conformance test fails after a code change, inspect the exact rejected trace line and mismatching state fields printed by `spock_trace`.
2. **If the code broke the plain-language promise above** (for example, allowing an unfenced commit, duplicating an active triple, panicking on a mismatched embedding, or leaking a lease), it is a **real bug**. Fix the Rust code; do not weaken the spec.
3. **If an intentional design change altered state names, transition granularity, or bounds** while keeping the core safety promises true, it is **model drift**:
   - Update the `.spock` spec and its JSON trace contract header comment together.
   - Keep every negative `bug_*` model passing its `expect = ...` check.
   - Update the matching `crates/*/tests/spock_*.rs` trace emitter and regressed trace test.
   - Re-run all commands above and confirm zero failures before moving the sync commit forward.

To bring this skill back in line after changes that skipped verification, run `$maintain-formal-verification-skill`.

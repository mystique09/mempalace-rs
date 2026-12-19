# AGENTS.md

## Scope

This repository contains two codebases:

- the active Rust workspace in `bin/` and `crates/`
- a checked-in Python reference implementation in `mempalace/`

Default to changing the Rust workspace unless the task explicitly asks for Python parity work or reference updates.

## What This Repo Ships Today

The Rust code currently owns:

- the `mempalace-rs` CLI
- the `mempalace-mcp` stdio MCP server
- the SQLite/FTS5 drawer store
- the AAAK compression utilities
- the SQLite knowledge graph library
- incremental Codex/Claude session synchronization and Claude durable-memory ingestion

The Rust CLI surface is intentionally smaller than the Python package. Do not document or imply Python-only commands as if they already exist in Rust.

## Repository Map

- `bin/mempalace-rs/src/main.rs` - CLI command definitions and onboarding flow
- `bin/mempalace-mcp/src/main.rs` - MCP binary entry point
- `crates/core/src/config.rs` - config loading, default paths, and legacy Chroma handoff
- `crates/core/src/project_miner.rs` - file scanning, chunking, room detection, and mining heuristics
- `crates/core/src/agent_sessions.rs` - resumable agent-history discovery, filtering, and adapter orchestration
- `crates/core/src/knowledge_graph.rs` - temporal fact graph stored in SQLite
- `crates/core/src/aaak.rs` - AAAK dialect and compression helpers
- `crates/store/src/lib.rs` - SQLite storage, exact-cosine/FTS5 search, and embeddings
- `crates/mcp/src/lib.rs` - MCP tool implementations
- `mempalace/` - reference Python implementation, examples, and upstream docs

## Working Rules

- Keep the README honest about current Rust functionality.
- Treat `mempalace/README.md` as product context, not as the source of truth for Rust parity.
- The embedding backend uses model2vec-rs (pure Rust, no C dependencies). Models auto-download from HuggingFace Hub on first run.
- Do not rely on generated or runtime directories such as `target/`, `palace/`, or `palce/` as stable source inputs.
- If you change CLI flags or command behavior, update `README.md`.
- If you change the MCP tool surface, update the docs that describe the tool list.

## Verification

### Local Dev Builds (`forge`)

Use [`forge`](https://github.com/0xtlt/forge) (or `just` / `nu tools/local_dev.nu forge ...`) for all local development `build`, `check`, `test`, `clippy`, and `run` commands. `tools/local_dev.nu` and the `just` dev recipes automatically set `CARGO_INCREMENTAL=1`, `CARGO_PROFILE_DEV_DEBUG=0`, and `FORGE_EXPERIMENTAL_WINDOWS=1` on Windows (falling back to plain `cargo` only when `forge` is unavailable).

- Keep the Forge store on the same filesystem as your worktrees so copy-on-write reflinks stay enabled (for example, `forge store config set F:\.forge-store`).
- Cap the shared store so Forge garbage-collects old units automatically: `forge store config set --max-size 20G`.
- Keep CI workflows, shipped `--release` builds, and non-build Cargo subcommands (`cargo fmt`, `cargo rail`) on standard `cargo` (LLVM).

Run the narrowest useful check for the code you touched. Common commands:

```bash
cargo fmt --all
forge check --locked --workspace --all-targets
forge clippy --locked --workspace --all-targets -- -D warnings
forge test --locked --workspace
forge test --locked -p mempalace-core
forge test --locked -p mempalace-store
forge run --locked --bin mempalace-rs -- --help
```

Or use the matching `just` recipes (`just check`, `just clippy`, `just test`, `just test-fast`, `just run --help`, `just verify`, `just build-release`).

For CLI changes, verify the relevant `--help` output. For mining, config, AAAK, or storage changes, prefer the crate-level tests in the crate you modified.

Formal verification commands:

```bash
spock fmt --check spec/
spock lint spec/
spock check
forge test --locked --workspace --test 'spock_*'
```

## Implementation Notes

- `init` can run an interactive onboarding flow unless `--no-onboarding` is passed. That flow writes config, people maps, critical facts, and AAAK entity files under `~/.mempalace/`.
- `mine` skips common build and cache directories, skips noisy data files by default, uses the first project path segment as the room, and deduplicates by `source_file`.
- `search` can infer the wing from an explicit scope path or from the current working directory when it looks like a project root.
- Search computes cosine similarity using a bounded wing/room-partitioned SQ8 (`i8`) cache with runtime-dispatched SIMD (`AVX2`/`NEON`/scalar) and Stage 2 exact `f32` rescoring (enabled in `mempalace-mcp`, capped by `MEMPALACE_VECTOR_CACHE_MAX_MB` defaulting to 256 MiB, which fits ~997k 256-dim rows, with incremental `drawer_mutations` delta sync and a 4-connection SQLite WAL reader pool), falling back to streaming exact `f32` SQLite scan in single-shot CLI commands, and fuses results with an independent FTS5 ranking; do not introduce an approximate HNSW vector index.
- Rust mining uses Tree-sitter structural chunks and stores enriched embedding text separately from verbatim drawer content. Other code uses line-aligned chunks; non-code keeps the text chunker.
- The default embedding model is `minishlab/potion-code-16M-v2`. Stored model metadata must match the configured model; use a full `remine` to change it.
- `remine` recomputes vectors for existing drawers but does not rechunk files. Delete and mine a wing again when adopting new structural chunking behavior. Use `remine --mismatched` to surgically re-embed only rows whose stored embedding blob byte length mismatches the model dimension (and `remine --dry-run` to inspect health/counts without writing).
- Agent-session synchronization is opt-in in global config. Run the manual first backfill for each canonical source root before relying on MCP background polling; unchanged JSONL files are skipped, active files resume from complete-line checkpoints, large files are committed in bounded batches, and raw Codex/Claude logs must not be sent through the generic miner.
- `compress` is lossy. Keep the docs and code comments explicit about that.
- The knowledge graph exists in Rust as a library and MCP tool set even though there are no Rust CLI subcommands for it yet.

## When Porting From Python

- Port behavior intentionally, not by copy-pasting feature claims.
- Prefer bringing over tests or adding Rust equivalents when you port logic.
- Keep naming and UX aligned where it makes sense, but do not hide current gaps between the implementations.

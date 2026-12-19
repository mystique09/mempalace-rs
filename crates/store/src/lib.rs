use std::{
    cmp::{Ordering, Reverse},
    collections::{BinaryHeap, HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering},
    },
};

use async_trait::async_trait;
use chrono::{DateTime, Datelike, Duration, FixedOffset, NaiveDate, Weekday};
use model2vec_rs::model::StaticModel;
use rusqlite::{Connection, OpenFlags, params, params_from_iter, types::Value};

use mempalace_core::{
    AgentSessionCheckpoint, AgentSessionCommit, AgentSessionStore, ContentKind, Drawer,
    DrawerMetadata, MemoryStore, MempalaceError, Result, RoomGraphSummary, RoomStatus, SearchHit,
    SearchQuery, StoreHealth, StoreStatus,
};

const DEFAULT_MODEL_REPO: &str = "minishlab/potion-code-16M-v2";
const LEGACY_DEFAULT_MODEL_REPO: &str = "minishlab/potion-base-32M";
const EMBEDDING_MODEL_KEY: &str = "embedding_model";
const EMBEDDING_REPRESENTATION_KEY: &str = "embedding_representation";
const CURRENT_EMBEDDING_REPRESENTATION: &str = "content-kind-v3";
const RRF_K: usize = 60;
const AGENT_SESSION_EMBEDDING_BATCH_SIZE: usize = 64;
const SQL_IN_CHUNK_SIZE: usize = 500;
const DEFAULT_VECTOR_CACHE_MAX_MB: usize = 256;
const PARALLEL_CACHE_THRESHOLD: usize = 4096;
const REMINE_BATCH_SIZE: i64 = 256;
const SQLITE_READ_POOL_SIZE: usize = 4;
const MAX_INCREMENTAL_MUTATIONS: usize = 4096;
const MUTATION_LOG_RETAIN_ROWS: i64 = 8192;
const COARSE_RESCORE_EXTRA: usize = 512;
const KIND_TOMBSTONE: u8 = u8::MAX;
const SLAB_COMPACT_MIN_TOMBSTONES: usize = 256;
const MAX_SIMD_I8_DIM: usize = 16_384;

static REMINE_TABLE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Schema DDL for the SQLite store.
const SCHEMA_DDL: &str = "
CREATE TABLE IF NOT EXISTS drawers (
    id          TEXT PRIMARY KEY,
    content     TEXT NOT NULL,
    retrieval_text TEXT,
    content_kind TEXT NOT NULL DEFAULT 'unknown',
    wing        TEXT NOT NULL,
    room        TEXT NOT NULL,
    source_file TEXT,
    chunk_index INTEGER NOT NULL DEFAULT 0,
    added_by    TEXT NOT NULL,
    filed_at    TEXT,
    embedding   BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS store_metadata (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_session_sync_state (
    adapter        TEXT NOT NULL,
    source_key     TEXT NOT NULL,
    source_path    TEXT NOT NULL,
    file_size      INTEGER NOT NULL,
    modified_ns    INTEGER NOT NULL,
    byte_offset    INTEGER NOT NULL,
    fingerprint    TEXT NOT NULL,
    parser_version INTEGER NOT NULL,
    cursor_json    TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    PRIMARY KEY (adapter, source_key)
);

CREATE TABLE IF NOT EXISTS agent_session_sync_leases (
    lease_name     TEXT PRIMARY KEY,
    owner          TEXT NOT NULL,
    expires_at_ms  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_session_sync_roots (
    adapter        TEXT NOT NULL,
    root_path      TEXT NOT NULL,
    initialized_at TEXT NOT NULL,
    PRIMARY KEY (adapter, root_path)
);

CREATE VIRTUAL TABLE IF NOT EXISTS drawers_fts USING fts5(
    content,
    content='drawers',
    content_rowid='rowid'
);

CREATE TRIGGER IF NOT EXISTS drawers_ai AFTER INSERT ON drawers BEGIN
    INSERT INTO drawers_fts(rowid, content) VALUES (new.rowid, new.content);
END;

CREATE TRIGGER IF NOT EXISTS drawers_ad AFTER DELETE ON drawers BEGIN
    INSERT INTO drawers_fts(drawers_fts, rowid, content) VALUES ('delete', old.rowid, old.content);
END;

CREATE TRIGGER IF NOT EXISTS drawers_au AFTER UPDATE OF content ON drawers BEGIN
    INSERT INTO drawers_fts(drawers_fts, rowid, content) VALUES ('delete', old.rowid, old.content);
    INSERT INTO drawers_fts(rowid, content) VALUES (new.rowid, new.content);
END;

CREATE INDEX IF NOT EXISTS idx_drawers_wing_room ON drawers(wing, room);
CREATE INDEX IF NOT EXISTS idx_drawers_source_file ON drawers(source_file) WHERE source_file IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_drawers_room ON drawers(room);
CREATE INDEX IF NOT EXISTS idx_drawers_wing_room_kind ON drawers(wing, room, content_kind);
CREATE INDEX IF NOT EXISTS idx_drawers_embedding_len ON drawers(length(embedding));

CREATE TABLE IF NOT EXISTS drawer_mutations (
    seq          INTEGER PRIMARY KEY AUTOINCREMENT,
    drawer_rowid INTEGER NOT NULL,
    op           INTEGER NOT NULL
);

CREATE TRIGGER IF NOT EXISTS drawers_mut_ai AFTER INSERT ON drawers BEGIN
    INSERT INTO drawer_mutations(drawer_rowid, op) VALUES (new.rowid, 1);
END;

CREATE TRIGGER IF NOT EXISTS drawers_mut_au AFTER UPDATE OF embedding, wing, room, content_kind ON drawers BEGIN
    INSERT INTO drawer_mutations(drawer_rowid, op) VALUES (new.rowid, 2);
END;

CREATE TRIGGER IF NOT EXISTS drawers_mut_ad AFTER DELETE ON drawers BEGIN
    INSERT INTO drawer_mutations(drawer_rowid, op) VALUES (old.rowid, 3);
END;
";

/// Derive the local cache directory basename for a model repo slug.
fn model_basename(repo: &str) -> &str {
    repo.rsplit('/').next().unwrap_or(repo)
}

fn stored_embedding_model(conn: &Connection) -> Result<Option<String>> {
    match conn.query_row(
        "SELECT value FROM store_metadata WHERE key = ?1",
        params![EMBEDDING_MODEL_KEY],
        |row| row.get(0),
    ) {
        Ok(model) => Ok(Some(model)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn stored_embedding_representation(conn: &Connection) -> Result<Option<String>> {
    match conn.query_row(
        "SELECT value FROM store_metadata WHERE key = ?1",
        params![EMBEDDING_REPRESENTATION_KEY],
        |row| row.get(0),
    ) {
        Ok(version) => Ok(Some(version)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn ensure_drawers_columns(conn: &Connection) -> Result<()> {
    let columns = {
        let mut statement = conn.prepare("PRAGMA table_info(drawers)")?;
        statement
            .query_map([], |row| row.get::<_, String>(1))?
            .collect::<std::result::Result<Vec<_>, _>>()?
    };
    if !columns.iter().any(|column| column == "retrieval_text") {
        conn.execute("ALTER TABLE drawers ADD COLUMN retrieval_text TEXT", [])?;
    }
    let has_content_kind = columns.iter().any(|column| column == "content_kind");
    if !has_content_kind {
        let transaction = conn.unchecked_transaction()?;
        transaction.execute(
            "ALTER TABLE drawers ADD COLUMN content_kind TEXT NOT NULL DEFAULT 'unknown'",
            [],
        )?;
        backfill_legacy_content_kinds(&transaction)?;
        transaction.commit()?;
    }
    Ok(())
}

fn ensure_legacy_drawers_migrated_before_schema(conn: &Connection) -> Result<()> {
    let has_drawers: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'drawers')",
        [],
        |row| row.get(0),
    )?;
    if has_drawers {
        ensure_drawers_columns(conn)?;
    }
    Ok(())
}

fn migrate_schema(conn: &Connection) -> Result<()> {
    ensure_drawers_columns(conn)?;
    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_drawers_source_file ON drawers(source_file) WHERE source_file IS NOT NULL;
         CREATE INDEX IF NOT EXISTS idx_drawers_room ON drawers(room);
         CREATE INDEX IF NOT EXISTS idx_drawers_wing_room_kind ON drawers(wing, room, content_kind);
         CREATE INDEX IF NOT EXISTS idx_drawers_embedding_len ON drawers(length(embedding));
         CREATE TABLE IF NOT EXISTS drawer_mutations (
             seq          INTEGER PRIMARY KEY AUTOINCREMENT,
             drawer_rowid INTEGER NOT NULL,
             op           INTEGER NOT NULL
         );
         CREATE TRIGGER IF NOT EXISTS drawers_mut_ai AFTER INSERT ON drawers BEGIN
             INSERT INTO drawer_mutations(drawer_rowid, op) VALUES (new.rowid, 1);
         END;
         CREATE TRIGGER IF NOT EXISTS drawers_mut_au AFTER UPDATE OF embedding, wing, room, content_kind ON drawers BEGIN
             INSERT INTO drawer_mutations(drawer_rowid, op) VALUES (new.rowid, 2);
         END;
         CREATE TRIGGER IF NOT EXISTS drawers_mut_ad AFTER DELETE ON drawers BEGIN
             INSERT INTO drawer_mutations(drawer_rowid, op) VALUES (old.rowid, 3);
         END;",
    )?;
    Ok(())
}

fn backfill_legacy_content_kinds(conn: &Connection) -> Result<()> {
    let rows = {
        let mut statement = conn.prepare("SELECT id, wing, room, source_file FROM drawers")?;
        statement
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, Option<String>>(3)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
    };

    let mut update = conn.prepare("UPDATE drawers SET content_kind = ?1 WHERE id = ?2")?;
    for (id, wing, room, source_file) in rows {
        let kind = infer_legacy_content_kind(&wing, &room, source_file.as_deref());
        update.execute(params![kind.to_string(), id])?;
    }
    Ok(())
}

fn infer_legacy_content_kind(wing: &str, room: &str, source_file: Option<&str>) -> ContentKind {
    let wing = wing.to_ascii_lowercase();
    let room = room.to_ascii_lowercase();
    let source = source_file
        .unwrap_or_default()
        .to_ascii_lowercase()
        .replace('\\', "/");
    let path = Path::new(&source);
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default();

    if room == "diary" || source.split(['/', '\\']).any(|part| part == "diary") {
        return ContentKind::Diary;
    }
    if [
        "c", "cc", "cpp", "cxx", "cs", "go", "h", "hpp", "java", "js", "jsx", "kt", "kts", "mjs",
        "php", "py", "rb", "rs", "sh", "swift", "ts", "tsx", "zsh",
    ]
    .contains(&extension)
    {
        return ContentKind::Code;
    }
    if ["session", "conversation", "transcript", "chat"]
        .iter()
        .any(|marker| wing.contains(marker) || room.contains(marker) || source.contains(marker))
    {
        return ContentKind::Conversation;
    }
    if ["md", "mdx", "rst", "adoc", "asciidoc"].contains(&extension)
        || ["readme", "prd", "adr", "changelog"]
            .iter()
            .any(|prefix| file_name.starts_with(prefix))
    {
        return ContentKind::Documentation;
    }
    if source_file.is_some() {
        ContentKind::Prose
    } else {
        ContentKind::Unknown
    }
}

fn initialize_legacy_embedding_model(conn: &Connection) -> Result<()> {
    if stored_embedding_model(conn)?.is_some() {
        return Ok(());
    }

    let drawer_count: i64 = conn.query_row("SELECT COUNT(*) FROM drawers", [], |row| row.get(0))?;
    if drawer_count > 0 {
        conn.execute(
            "INSERT INTO store_metadata(key, value) VALUES (?1, ?2)",
            params![EMBEDDING_MODEL_KEY, LEGACY_DEFAULT_MODEL_REPO],
        )?;
    }

    Ok(())
}

fn initialize_embedding_representation(conn: &Connection) -> Result<()> {
    if stored_embedding_representation(conn)?.is_some() {
        return Ok(());
    }

    let drawer_count: i64 = conn.query_row("SELECT COUNT(*) FROM drawers", [], |row| row.get(0))?;
    if drawer_count == 0 {
        conn.execute(
            "INSERT INTO store_metadata(key, value) VALUES (?1, ?2)",
            params![
                EMBEDDING_REPRESENTATION_KEY,
                CURRENT_EMBEDDING_REPRESENTATION
            ],
        )?;
    }
    Ok(())
}

fn configure_connection(conn: &Connection) -> Result<()> {
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    conn.execute_batch(
        "PRAGMA journal_mode=WAL;
         PRAGMA synchronous = NORMAL;
         PRAGMA temp_store = MEMORY;",
    )?;
    Ok(())
}

fn content_kind_to_u8(kind: ContentKind) -> u8 {
    match kind {
        ContentKind::Code => 0,
        ContentKind::Conversation => 1,
        ContentKind::Documentation => 2,
        ContentKind::Diary => 3,
        ContentKind::Prose => 4,
        ContentKind::Unknown => 5,
    }
}

fn content_kind_from_u8(value: u8) -> ContentKind {
    match value {
        0 => ContentKind::Code,
        1 => ContentKind::Conversation,
        2 => ContentKind::Documentation,
        3 => ContentKind::Diary,
        4 => ContentKind::Prose,
        _ => ContentKind::Unknown,
    }
}

fn vector_cache_max_bytes() -> usize {
    let max_mb = std::env::var("MEMPALACE_VECTOR_CACHE_MAX_MB")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_VECTOR_CACHE_MAX_MB);
    max_mb.saturating_mul(1024 * 1024)
}

fn intern_string(
    dict: &mut Vec<String>,
    map: &mut HashMap<String, u16>,
    value: &str,
) -> Option<u16> {
    if let Some(&id) = map.get(value) {
        return Some(id);
    }
    let id = u16::try_from(dict.len()).ok()?;
    let owned = value.to_owned();
    dict.push(owned.clone());
    map.insert(owned, id);
    Some(id)
}

fn prune_mutation_log(conn: &Connection, retain_rows: i64) -> Result<()> {
    let max_seq: i64 = conn.query_row(
        "SELECT COALESCE(MAX(seq), 0) FROM drawer_mutations",
        [],
        |row| row.get(0),
    )?;
    if max_seq > retain_rows {
        let cutoff = max_seq.saturating_sub(retain_rows);
        conn.execute(
            "DELETE FROM drawer_mutations WHERE seq <= ?1",
            params![cutoff],
        )?;
    }
    Ok(())
}

fn mutation_log_bounds(conn: &Connection) -> Result<(i64, i64)> {
    let (min_seq, max_seq): (i64, i64) = conn.query_row(
        "SELECT COALESCE(MIN(seq), 0), COALESCE(MAX(seq), 0) FROM drawer_mutations",
        [],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    Ok((min_seq, max_seq))
}

fn configure_reader_connection(conn: &Connection) -> Result<()> {
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    conn.execute_batch(
        "PRAGMA query_only = ON;
         PRAGMA cache_size = -2048;
         PRAGMA mmap_size = 0;
         PRAGMA temp_store = MEMORY;",
    )?;
    Ok(())
}

struct SqliteReadPool {
    readers: Vec<Mutex<Connection>>,
    cursor: AtomicUsize,
}

impl SqliteReadPool {
    fn open(db_path: &Path, count: usize) -> Result<Self> {
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY
            | OpenFlags::SQLITE_OPEN_NO_MUTEX
            | OpenFlags::SQLITE_OPEN_URI;
        let mut readers = Vec::with_capacity(count);
        for _ in 0..count {
            let conn = Connection::open_with_flags(db_path, flags)?;
            configure_reader_connection(&conn)?;
            readers.push(Mutex::new(conn));
        }
        Ok(Self {
            readers,
            cursor: AtomicUsize::new(0),
        })
    }

    fn with_reader<F, T>(&self, f: F) -> Result<T>
    where
        F: FnOnce(&Connection) -> Result<T>,
    {
        let len = self.readers.len();
        let start = self.cursor.fetch_add(1, AtomicOrdering::Relaxed) % len;
        for offset in 0..len {
            let idx = (start + offset) % len;
            match self.readers[idx].try_lock() {
                Ok(guard) => return f(&guard),
                Err(std::sync::TryLockError::WouldBlock) => continue,
                Err(std::sync::TryLockError::Poisoned(_)) => {
                    return Err(MempalaceError::LockPoisoned("sqlite_reader"));
                }
            }
        }
        let guard = self.readers[start]
            .lock()
            .map_err(|_| MempalaceError::LockPoisoned("sqlite_reader"))?;
        f(&guard)
    }
}

/// Symmetric per-vector SQ8 quantization for an L2-normalized vector.
/// Returns the dequantization scale (`max_abs / 127.0`), writing `i8` values into `out`.
fn quantize_sq8_normalized(values: &[f32], out: &mut [i8]) -> f32 {
    let mut max_abs = 0.0_f32;
    for &value in values {
        let abs = value.abs();
        if abs > max_abs {
            max_abs = abs;
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        out.fill(0);
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    for (dst, &value) in out.iter_mut().zip(values) {
        *dst = (value * inv_scale).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

/// Normalizes a raw little-endian `f32` blob into `norm_buf` and quantizes to SQ8 in `q_buf`.
/// Returns `Some(scale)` on valid blobs, or `None` if `blob.len() != dim * 4`.
fn blob_to_sq8(blob: &[u8], norm_buf: &mut [f32], q_buf: &mut [i8]) -> Option<f32> {
    let dim = norm_buf.len();
    if blob.len() != dim.saturating_mul(std::mem::size_of::<f32>()) || q_buf.len() != dim {
        return None;
    }
    let mut norm_sq = 0.0_f32;
    let (chunks, _) = blob.as_chunks::<4>();
    for (dst, chunk) in norm_buf.iter_mut().zip(chunks) {
        let value = f32::from_le_bytes(*chunk);
        *dst = value;
        norm_sq += value * value;
    }
    if norm_sq > 0.0 {
        let inv_norm = 1.0 / norm_sq.sqrt();
        if inv_norm.is_finite() {
            for dst in norm_buf.iter_mut() {
                *dst *= inv_norm;
            }
        } else {
            norm_buf.fill(0.0);
        }
    } else {
        norm_buf.fill(0.0);
    }
    Some(quantize_sq8_normalized(norm_buf, q_buf))
}

struct RoomSlab {
    /// Flat SQ8 vectors of length `rowids.len() * dim`.
    vectors_i8: Vec<i8>,
    /// Per-vector dequantization scale (`max_abs / 127.0`).
    scales: Vec<f32>,
    /// Sorted ascending rowids aligned with `vectors_i8`, `scales`, and `kinds`.
    rowids: Vec<i64>,
    /// `ContentKind` byte or `KIND_TOMBSTONE` for logically deleted slots.
    kinds: Vec<u8>,
    tombstones: usize,
}

impl RoomSlab {
    fn new() -> Self {
        Self {
            vectors_i8: Vec::new(),
            scales: Vec::new(),
            rowids: Vec::new(),
            kinds: Vec::new(),
            tombstones: 0,
        }
    }

    fn live_len(&self) -> usize {
        self.rowids.len().saturating_sub(self.tombstones)
    }

    fn shrink_to_fit(&mut self) {
        self.vectors_i8.shrink_to_fit();
        self.scales.shrink_to_fit();
        self.rowids.shrink_to_fit();
        self.kinds.shrink_to_fit();
    }

    fn lookup_index(&self, rowid: i64) -> Option<usize> {
        let first = *self.rowids.first()?;
        let last = *self.rowids.last()?;
        if rowid < first || rowid > last {
            return None;
        }
        let idx = self.rowids.binary_search(&rowid).ok()?;
        (self.kinds[idx] != KIND_TOMBSTONE).then_some(idx)
    }

    fn insert_or_replace(&mut self, rowid: i64, q_vec: &[i8], scale: f32, kind: u8) -> bool {
        let dim = q_vec.len();
        if let Some(&last) = self.rowids.last()
            && rowid > last
        {
            self.rowids.push(rowid);
            self.kinds.push(kind);
            self.scales.push(scale);
            self.vectors_i8.extend_from_slice(q_vec);
            return true;
        }
        match self.rowids.binary_search(&rowid) {
            Ok(idx) => {
                let was_tombstone = self.kinds[idx] == KIND_TOMBSTONE;
                if was_tombstone {
                    self.tombstones = self.tombstones.saturating_sub(1);
                }
                self.kinds[idx] = kind;
                self.scales[idx] = scale;
                let start = idx * dim;
                self.vectors_i8[start..start + dim].copy_from_slice(q_vec);
                was_tombstone
            }
            Err(idx) => {
                self.rowids.insert(idx, rowid);
                self.kinds.insert(idx, kind);
                self.scales.insert(idx, scale);
                let byte_idx = idx * dim;
                self.vectors_i8
                    .splice(byte_idx..byte_idx, q_vec.iter().copied());
                true
            }
        }
    }

    fn tombstone(&mut self, rowid: i64, dim: usize) -> bool {
        let Some(first) = self.rowids.first().copied() else {
            return false;
        };
        let Some(last) = self.rowids.last().copied() else {
            return false;
        };
        if rowid < first || rowid > last {
            return false;
        }
        let Ok(idx) = self.rowids.binary_search(&rowid) else {
            return false;
        };
        if self.kinds[idx] == KIND_TOMBSTONE {
            return false;
        }
        self.kinds[idx] = KIND_TOMBSTONE;
        self.tombstones += 1;
        if self.tombstones > SLAB_COMPACT_MIN_TOMBSTONES
            && self.tombstones.saturating_mul(16) >= self.rowids.len()
        {
            self.compact(dim);
        }
        true
    }

    fn compact(&mut self, dim: usize) {
        let live = self.live_len();
        let mut vectors_i8 = Vec::with_capacity(live.saturating_mul(dim));
        let mut scales = Vec::with_capacity(live);
        let mut rowids = Vec::with_capacity(live);
        let mut kinds = Vec::with_capacity(live);
        for (idx, &kind) in self.kinds.iter().enumerate() {
            if kind == KIND_TOMBSTONE {
                continue;
            }
            let start = idx * dim;
            vectors_i8.extend_from_slice(&self.vectors_i8[start..start + dim]);
            scales.push(self.scales[idx]);
            rowids.push(self.rowids[idx]);
            kinds.push(kind);
        }
        self.vectors_i8 = vectors_i8;
        self.scales = scales;
        self.rowids = rowids;
        self.kinds = kinds;
        self.tombstones = 0;
    }
}

struct VectorIndexCache {
    data_version: i64,
    write_epoch: u64,
    last_mutation_seq: i64,
    dim: usize,
    slabs: Vec<RoomSlab>,
    wings: Vec<String>,
    rooms: Vec<String>,
    wing_map: HashMap<String, u16>,
    room_map: HashMap<String, u16>,
    wing_to_slabs: Vec<Vec<usize>>,
    room_to_slabs: Vec<Vec<usize>>,
    wing_room_slab: HashMap<(u16, u16), usize>,
    live_rows: usize,
    mismatched_rows: usize,
    mismatched_rowids: HashSet<i64>,
}

impl VectorIndexCache {
    fn estimate_bytes(total_rows: usize, dim: usize) -> Option<usize> {
        // Per row: dim * i8 + f32 scale (4) + i64 rowid (8) + u8 kind (1).
        total_rows.checked_mul(dim.checked_add(13)?)
    }

    fn load(
        conn: &Connection,
        dim: usize,
        write_epoch: u64,
        max_bytes: usize,
    ) -> Result<Option<Self>> {
        if dim == 0 || dim > MAX_SIMD_I8_DIM || max_bytes == 0 {
            return Ok(None);
        }
        let total_rows: i64 =
            conn.query_row("SELECT COUNT(*) FROM drawers", [], |row| row.get(0))?;
        let total_rows_usize = usize::try_from(total_rows.max(0)).unwrap_or(usize::MAX);
        if Self::estimate_bytes(total_rows_usize, dim).is_none_or(|bytes| bytes > max_bytes) {
            return Ok(None);
        }

        let data_version: i64 = conn.query_row("PRAGMA data_version", [], |row| row.get(0))?;
        let (_, last_mutation_seq) = mutation_log_bounds(conn)?;

        let mut slabs = Vec::<RoomSlab>::new();
        let mut wings = Vec::new();
        let mut rooms = Vec::new();
        let mut wing_map = HashMap::new();
        let mut room_map = HashMap::new();
        let mut wing_to_slabs = Vec::<Vec<usize>>::new();
        let mut room_to_slabs = Vec::<Vec<usize>>::new();
        let mut wing_room_slab = HashMap::<(u16, u16), usize>::new();
        let mut live_rows = 0_usize;
        let mut mismatched_rowids = HashSet::new();

        let mut stmt = conn.prepare(
            "SELECT rowid, embedding, content_kind, wing, room FROM drawers ORDER BY rowid",
        )?;
        let mut rows = stmt.query([])?;
        let mut norm_buf = vec![0.0_f32; dim];
        let mut q_buf = vec![0_i8; dim];

        while let Some(row) = rows.next()? {
            let rowid: i64 = row.get(0)?;
            let blob = blob_ref(row, 1)?;
            let Some(scale) = blob_to_sq8(blob, &mut norm_buf, &mut q_buf) else {
                mismatched_rowids.insert(rowid);
                continue;
            };
            let kind = content_kind_to_u8(ContentKind::from_db_str(str_ref(row, 2)?));
            let wing = str_ref(row, 3)?;
            let room = str_ref(row, 4)?;
            let Some(wing_id) = intern_string(&mut wings, &mut wing_map, wing) else {
                return Ok(None);
            };
            let Some(room_id) = intern_string(&mut rooms, &mut room_map, room) else {
                return Ok(None);
            };
            while wing_to_slabs.len() <= wing_id as usize {
                wing_to_slabs.push(Vec::new());
            }
            while room_to_slabs.len() <= room_id as usize {
                room_to_slabs.push(Vec::new());
            }
            let slab_idx = *wing_room_slab.entry((wing_id, room_id)).or_insert_with(|| {
                let idx = slabs.len();
                slabs.push(RoomSlab::new());
                wing_to_slabs[wing_id as usize].push(idx);
                room_to_slabs[room_id as usize].push(idx);
                idx
            });
            let slab = &mut slabs[slab_idx];
            slab.rowids.push(rowid);
            slab.kinds.push(kind);
            slab.scales.push(scale);
            slab.vectors_i8.extend_from_slice(&q_buf);
            live_rows += 1;
        }

        for slab in &mut slabs {
            slab.shrink_to_fit();
        }
        slabs.shrink_to_fit();
        wing_to_slabs.shrink_to_fit();
        room_to_slabs.shrink_to_fit();

        let mismatched_rows = mismatched_rowids.len();
        Ok(Some(Self {
            data_version,
            write_epoch,
            last_mutation_seq,
            dim,
            slabs,
            wings,
            rooms,
            wing_map,
            room_map,
            wing_to_slabs,
            room_to_slabs,
            wing_room_slab,
            live_rows,
            mismatched_rows,
            mismatched_rowids,
        }))
    }

    fn is_coherent(&self, data_version: i64, write_epoch: u64, dim: usize) -> bool {
        self.data_version == data_version && self.write_epoch == write_epoch && self.dim == dim
    }

    /// Attempts to apply incremental mutations from `drawer_mutations` in place.
    /// Returns `Ok(true)` if the cache is now synchronized, or `Ok(false)` if a full rebuild is required.
    fn try_apply_mutations(
        &mut self,
        conn: &Connection,
        data_version: i64,
        write_epoch: u64,
        min_seq: i64,
        max_seq: i64,
        max_bytes: usize,
    ) -> Result<bool> {
        if max_seq < self.last_mutation_seq {
            return Ok(false);
        }
        if max_seq == self.last_mutation_seq {
            // An external writer may have bypassed triggers (raw SQLite mutation or restore).
            if data_version != self.data_version {
                return Ok(false);
            }
            self.write_epoch = write_epoch;
            return Ok(true);
        }
        // Mutation log was pruned past our cursor — gap means full rebuild.
        if min_seq > self.last_mutation_seq.saturating_add(1) {
            return Ok(false);
        }

        let mut stmt = conn.prepare_cached(
            "SELECT DISTINCT drawer_rowid FROM drawer_mutations WHERE seq > ?1 AND seq <= ?2",
        )?;
        let mutated_rowids = stmt
            .query_map(params![self.last_mutation_seq, max_seq], |row| {
                row.get::<_, i64>(0)
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if mutated_rowids.len() > MAX_INCREMENTAL_MUTATIONS {
            return Ok(false);
        }

        let mut lookup_stmt = conn.prepare_cached(
            "SELECT embedding, content_kind, wing, room FROM drawers WHERE rowid = ?1",
        )?;
        let mut norm_buf = vec![0.0_f32; self.dim];
        let mut q_buf = vec![0_i8; self.dim];

        for rowid in mutated_rowids {
            // Remove any previous entry for `rowid`.
            self.mismatched_rowids.remove(&rowid);
            for slab in &mut self.slabs {
                if slab.tombstone(rowid, self.dim) {
                    self.live_rows = self.live_rows.saturating_sub(1);
                }
            }

            let fetched = match lookup_stmt.query_row(params![rowid], |row| {
                let blob = blob_ref(row, 0)?.to_vec();
                let kind = content_kind_to_u8(ContentKind::from_db_str(str_ref(row, 1)?));
                let wing = str_ref(row, 2)?.to_owned();
                let room = str_ref(row, 3)?.to_owned();
                Ok((blob, kind, wing, room))
            }) {
                Ok(row) => Some(row),
                Err(rusqlite::Error::QueryReturnedNoRows) => None,
                Err(err) => return Err(err.into()),
            };

            let Some((blob, kind, wing, room)) = fetched else {
                continue;
            };
            let Some(scale) = blob_to_sq8(&blob, &mut norm_buf, &mut q_buf) else {
                self.mismatched_rowids.insert(rowid);
                continue;
            };
            let Some(wing_id) = intern_string(&mut self.wings, &mut self.wing_map, &wing) else {
                return Ok(false);
            };
            let Some(room_id) = intern_string(&mut self.rooms, &mut self.room_map, &room) else {
                return Ok(false);
            };
            while self.wing_to_slabs.len() <= wing_id as usize {
                self.wing_to_slabs.push(Vec::new());
            }
            while self.room_to_slabs.len() <= room_id as usize {
                self.room_to_slabs.push(Vec::new());
            }
            let slab_idx = *self
                .wing_room_slab
                .entry((wing_id, room_id))
                .or_insert_with(|| {
                    let idx = self.slabs.len();
                    self.slabs.push(RoomSlab::new());
                    self.wing_to_slabs[wing_id as usize].push(idx);
                    self.room_to_slabs[room_id as usize].push(idx);
                    idx
                });
            if self.slabs[slab_idx].insert_or_replace(rowid, &q_buf, scale, kind) {
                self.live_rows += 1;
            }
        }

        if Self::estimate_bytes(self.live_rows, self.dim).is_none_or(|b| b > max_bytes) {
            return Ok(false);
        }

        self.mismatched_rows = self.mismatched_rowids.len();
        self.last_mutation_seq = max_seq;
        self.data_version = data_version;
        self.write_epoch = write_epoch;
        Ok(true)
    }

    fn lookup_kind(&self, rowid: i64, wing_id: Option<u16>, room_id: Option<u16>) -> Option<u8> {
        match (wing_id, room_id) {
            (Some(wid), Some(rid)) => {
                let &slab_idx = self.wing_room_slab.get(&(wid, rid))?;
                let slab = &self.slabs[slab_idx];
                slab.lookup_index(rowid).map(|idx| slab.kinds[idx])
            }
            (Some(wid), None) => {
                let slab_indices = self.wing_to_slabs.get(wid as usize)?;
                for &slab_idx in slab_indices {
                    let slab = &self.slabs[slab_idx];
                    if let Some(idx) = slab.lookup_index(rowid) {
                        return Some(slab.kinds[idx]);
                    }
                }
                None
            }
            (None, Some(rid)) => {
                let slab_indices = self.room_to_slabs.get(rid as usize)?;
                for &slab_idx in slab_indices {
                    let slab = &self.slabs[slab_idx];
                    if let Some(idx) = slab.lookup_index(rowid) {
                        return Some(slab.kinds[idx]);
                    }
                }
                None
            }
            (None, None) => {
                for slab in &self.slabs {
                    if let Some(idx) = slab.lookup_index(rowid) {
                        return Some(slab.kinds[idx]);
                    }
                }
                None
            }
        }
    }

    fn wing_id(&self, wing: &str) -> Option<u16> {
        self.wing_map.get(wing).copied()
    }

    fn room_id(&self, room: &str) -> Option<u16> {
        self.room_map.get(room).copied()
    }
}

#[derive(Clone)]
pub struct SqliteMemoryStore {
    embedder: Arc<EmbeddingBackend>,
    conn: Arc<Mutex<Connection>>,
    read_pool: Arc<SqliteReadPool>,
    embedding_model: String,
    remine_lock: Arc<tokio::sync::Mutex<()>>,
    write_epoch: Arc<AtomicU64>,
    mismatch_warned: Arc<AtomicBool>,
    vector_cache_enabled: bool,
    vector_cache: Arc<RwLock<Option<VectorIndexCache>>>,
}

impl SqliteMemoryStore {
    pub fn embedding_dim(&self) -> Option<usize> {
        self.embedder.embedding_dim()
    }

    /// Enables or disables the bounded in-memory vector cache (disabled by default).
    #[must_use]
    pub fn with_vector_cache(mut self, enabled: bool) -> Self {
        self.vector_cache_enabled = enabled;
        self
    }

    pub fn new(
        palace_path: impl Into<PathBuf>,
        model_dir: impl Into<PathBuf>,
        model_repo: Option<&str>,
    ) -> Result<Self> {
        let palace_path = palace_path.into();
        let model_dir = model_dir.into();
        let embedding_model = model_repo.unwrap_or(DEFAULT_MODEL_REPO).to_owned();

        let repo_or_path = model_repo
            .map(|r| r.to_owned())
            .or_else(|| {
                // Derive local cache dir from the default model name
                let local = model_dir.join(model_basename(DEFAULT_MODEL_REPO));
                local
                    .join("config.json")
                    .exists()
                    .then(|| local.to_string_lossy().to_string())
            })
            .unwrap_or_else(|| DEFAULT_MODEL_REPO.to_owned());

        let db_path = palace_path.join("store.sqlite3");

        // Ensure parent directory exists
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let conn = Connection::open(&db_path)?;
        configure_connection(&conn)?;

        // Keep each MCP process bounded. Exact search streams embedding blobs,
        // so a huge per-process SQLite cache/mmap provides little benefit.
        conn.execute_batch("PRAGMA mmap_size = 67108864;")?; // 64 MiB
        conn.execute_batch("PRAGMA cache_size = -16384;")?; // 16 MiB

        // Create schema (migrate legacy drawers columns before creating column-dependent indexes)
        ensure_legacy_drawers_migrated_before_schema(&conn)?;
        conn.execute_batch(SCHEMA_DDL)?;
        migrate_schema(&conn)?;
        initialize_legacy_embedding_model(&conn)?;
        initialize_embedding_representation(&conn)?;
        // Legacy vectorlite triggers point at a connection-local index and make
        // concurrent MCP processes return incomplete results. Exact search uses
        // the canonical embeddings in `drawers`, so retire those triggers.
        conn.execute_batch(
            "DROP TRIGGER IF EXISTS drawers_vec_ai; DROP TRIGGER IF EXISTS drawers_vec_ad;",
        )?;

        let stored_dimension = match conn.query_row(
            "SELECT length(embedding) / 4 FROM drawers LIMIT 1",
            [],
            |row| row.get::<_, i64>(0),
        ) {
            Ok(dimension) => dimension as usize,
            Err(rusqlite::Error::QueryReturnedNoRows) => 0,
            Err(error) => return Err(error.into()),
        };

        let read_pool = SqliteReadPool::open(&db_path, SQLITE_READ_POOL_SIZE)?;

        Ok(Self {
            embedder: Arc::new(EmbeddingBackend::Model2Vec {
                repo_or_path,
                inner: Box::new(Mutex::new(None)),
                dimension: AtomicUsize::new(stored_dimension),
            }),
            conn: Arc::new(Mutex::new(conn)),
            read_pool: Arc::new(read_pool),
            embedding_model,
            remine_lock: Arc::new(tokio::sync::Mutex::new(())),
            write_epoch: Arc::new(AtomicU64::new(0)),
            mismatch_warned: Arc::new(AtomicBool::new(false)),
            vector_cache_enabled: false,
            vector_cache: Arc::new(RwLock::new(None)),
        })
    }

    #[cfg(test)]
    fn new_for_tests(palace_path: impl Into<PathBuf>) -> Self {
        Self::new_for_tests_with_model(palace_path, DEFAULT_MODEL_REPO)
    }

    #[cfg(test)]
    fn new_for_tests_with_model(
        palace_path: impl Into<PathBuf>,
        embedding_model: impl Into<String>,
    ) -> Self {
        Self::new_for_tests_with_dim(palace_path, embedding_model, 512)
    }

    #[cfg(test)]
    fn new_for_tests_with_dim(
        palace_path: impl Into<PathBuf>,
        embedding_model: impl Into<String>,
        dim: usize,
    ) -> Self {
        let palace_path = palace_path.into();
        let db_path = palace_path.join("store.sqlite3");
        let conn = Connection::open(&db_path).unwrap();
        configure_connection(&conn).unwrap();
        ensure_legacy_drawers_migrated_before_schema(&conn).unwrap();
        conn.execute_batch(SCHEMA_DDL).unwrap();
        migrate_schema(&conn).unwrap();
        initialize_legacy_embedding_model(&conn).unwrap();
        initialize_embedding_representation(&conn).unwrap();

        let read_pool = SqliteReadPool::open(&db_path, SQLITE_READ_POOL_SIZE).unwrap();

        Self {
            embedder: Arc::new(EmbeddingBackend::Deterministic { dim }),
            conn: Arc::new(Mutex::new(conn)),
            read_pool: Arc::new(read_pool),
            embedding_model: embedding_model.into(),
            remine_lock: Arc::new(tokio::sync::Mutex::new(())),
            write_epoch: Arc::new(AtomicU64::new(0)),
            mismatch_warned: Arc::new(AtomicBool::new(false)),
            vector_cache_enabled: false,
            vector_cache: Arc::new(RwLock::new(None)),
        }
    }

    #[cfg(test)]
    fn with_conn<F, T>(&self, f: F) -> Result<T>
    where
        F: FnOnce(&Connection) -> Result<T>,
    {
        with_locked_conn(&self.conn, f)
    }

    async fn run_blocking<F, T>(&self, f: F) -> Result<T>
    where
        F: FnOnce() -> Result<T> + Send + 'static,
        T: Send + 'static,
    {
        tokio::task::spawn_blocking(f)
            .await
            .map_err(|err| MempalaceError::TaskJoin(err.to_string()))?
    }

    async fn run_with_conn<F, T>(&self, f: F) -> Result<T>
    where
        F: FnOnce(&Connection) -> Result<T> + Send + 'static,
        T: Send + 'static,
    {
        let conn = Arc::clone(&self.conn);
        self.run_blocking(move || with_locked_conn(&conn, f)).await
    }

    async fn run_with_reader<F, T>(&self, f: F) -> Result<T>
    where
        F: FnOnce(&Connection) -> Result<T> + Send + 'static,
        T: Send + 'static,
    {
        let pool = Arc::clone(&self.read_pool);
        self.run_blocking(move || pool.with_reader(f)).await
    }

    fn search_filter_parts(query: &SearchQuery, prefix: &str) -> (String, Vec<Value>) {
        let mut parts = Vec::new();
        let mut values = Vec::new();
        if let Some(wing) = &query.wing {
            parts.push(format!("{prefix}wing = ?"));
            values.push(Value::Text(wing.clone()));
        }
        if let Some(room) = &query.room {
            parts.push(format!("{prefix}room = ?"));
            values.push(Value::Text(room.clone()));
        }
        (parts.join(" AND "), values)
    }

    fn search_filter_clause(query: &SearchQuery) -> (String, Vec<Value>) {
        let (condition, values) = Self::search_filter_parts(query, "");
        if condition.is_empty() {
            (String::new(), values)
        } else {
            (format!("WHERE {condition}"), values)
        }
    }

    async fn commit_agent_session_sync_inner(
        &self,
        commit: AgentSessionCommit,
        lease_owner: Option<String>,
        now_ms: i64,
    ) -> Result<usize> {
        let embedding_model = self.embedding_model.clone();
        self.run_with_conn(move |conn| ensure_embedding_metadata_for(conn, &embedding_model, true))
            .await?;
        let texts = commit
            .drawers
            .iter()
            .map(|drawer| {
                embedding_input(
                    &drawer.content,
                    drawer.retrieval_text.as_deref(),
                    drawer.metadata.source_file.as_deref(),
                    drawer.metadata.content_kind,
                )
            })
            .collect::<Vec<_>>();
        let embedder = Arc::clone(&self.embedder);
        let vectors = self
            .run_blocking(move || {
                let mut vectors = Vec::with_capacity(texts.len());
                for batch in texts.chunks(AGENT_SESSION_EMBEDDING_BATCH_SIZE) {
                    vectors.extend(embedder.embed_batch(batch)?);
                }
                Ok(vectors)
            })
            .await?;
        let written = commit.drawers.len();
        let write_epoch = Arc::clone(&self.write_epoch);

        self.run_with_conn(move |conn| {
            let transaction = rusqlite::Transaction::new_unchecked(
                conn,
                rusqlite::TransactionBehavior::Immediate,
            )?;
            if let Some(owner) = lease_owner.as_deref() {
                let holds_valid_lease: bool = transaction.query_row(
                    "SELECT EXISTS(
                        SELECT 1 FROM agent_session_sync_leases
                        WHERE lease_name = 'agent-sessions'
                          AND owner = ?1
                          AND expires_at_ms >= ?2
                    )",
                    params![owner, now_ms],
                    |row| row.get(0),
                )?;
                if !holds_valid_lease {
                    return Err(MempalaceError::AgentSessionSync(
                        "agent-session synchronization lease was lost before commit".to_owned(),
                    ));
                }
            }
            if commit.replace_source {
                let previous_source = match transaction.query_row(
                    "SELECT source_path FROM agent_session_sync_state
                     WHERE adapter = ?1 AND source_key = ?2",
                    params![commit.checkpoint.adapter, commit.checkpoint.source_key],
                    |row| row.get::<_, String>(0),
                ) {
                    Ok(source) => Some(source),
                    Err(rusqlite::Error::QueryReturnedNoRows) => None,
                    Err(error) => return Err(error.into()),
                };
                if let Some(previous_source) = previous_source
                    && previous_source != commit.checkpoint.source_path
                {
                    transaction.execute(
                        "DELETE FROM drawers WHERE source_file = ?1",
                        params![previous_source],
                    )?;
                }
                transaction.execute(
                    "DELETE FROM drawers WHERE source_file = ?1",
                    params![commit.checkpoint.source_path],
                )?;
            }
            for (drawer, vector) in commit.drawers.iter().zip(vectors.iter()) {
                transaction.execute(
                    "INSERT INTO drawers
                        (id, content, retrieval_text, content_kind, wing, room, source_file,
                         chunk_index, added_by, filed_at, embedding)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                     ON CONFLICT(id) DO UPDATE SET
                        content = excluded.content,
                        retrieval_text = excluded.retrieval_text,
                        content_kind = excluded.content_kind,
                        wing = excluded.wing,
                        room = excluded.room,
                        source_file = excluded.source_file,
                        chunk_index = excluded.chunk_index,
                        added_by = excluded.added_by,
                        filed_at = excluded.filed_at,
                        embedding = excluded.embedding",
                    params![
                        drawer.id,
                        drawer.content,
                        drawer.retrieval_text,
                        drawer.metadata.content_kind.to_string(),
                        drawer.metadata.wing,
                        drawer.metadata.room,
                        drawer.metadata.source_file,
                        drawer.metadata.chunk_index,
                        drawer.metadata.added_by,
                        drawer.metadata.filed_at,
                        vector_to_blob(vector),
                    ],
                )?;
            }
            let checkpoint = &commit.checkpoint;
            transaction.execute(
                "INSERT INTO agent_session_sync_state
                    (adapter, source_key, source_path, file_size, modified_ns, byte_offset,
                     fingerprint, parser_version, cursor_json, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
                 ON CONFLICT(adapter, source_key) DO UPDATE SET
                    source_path = excluded.source_path,
                    file_size = excluded.file_size,
                    modified_ns = excluded.modified_ns,
                    byte_offset = excluded.byte_offset,
                    fingerprint = excluded.fingerprint,
                    parser_version = excluded.parser_version,
                    cursor_json = excluded.cursor_json,
                    updated_at = excluded.updated_at",
                params![
                    checkpoint.adapter,
                    checkpoint.source_key,
                    checkpoint.source_path,
                    checkpoint.file_size as i64,
                    checkpoint.modified_ns,
                    checkpoint.byte_offset as i64,
                    checkpoint.fingerprint,
                    checkpoint.parser_version as i64,
                    checkpoint.cursor_json,
                    checkpoint.updated_at,
                ],
            )?;
            transaction.commit()?;
            let _ = prune_mutation_log(conn, MUTATION_LOG_RETAIN_ROWS);
            if written > 0 || commit.replace_source {
                write_epoch.fetch_add(1, AtomicOrdering::Release);
            }
            Ok(())
        })
        .await?;

        Ok(written)
    }

    fn retrieval_limit(limit: usize) -> usize {
        limit.min(1024).saturating_mul(8).clamp(1024, 8192)
    }

    fn ensure_or_refresh_vector_cache(&self, conn: &Connection, dim: usize) -> Result<bool> {
        if !self.vector_cache_enabled || dim == 0 || dim > MAX_SIMD_I8_DIM {
            return Ok(false);
        }
        let data_version: i64 = conn.query_row("PRAGMA data_version", [], |row| row.get(0))?;
        let current_epoch = self.write_epoch.load(AtomicOrdering::Acquire);
        {
            let guard = self
                .vector_cache
                .read()
                .map_err(|_| MempalaceError::LockPoisoned("vector_cache"))?;
            if let Some(cache) = guard.as_ref()
                && cache.is_coherent(data_version, current_epoch, dim)
            {
                return Ok(true);
            }
        }

        let max_bytes = vector_cache_max_bytes();
        let (min_seq, max_seq) = mutation_log_bounds(conn)?;

        let mut guard = self
            .vector_cache
            .write()
            .map_err(|_| MempalaceError::LockPoisoned("vector_cache"))?;
        if let Some(cache) = guard.as_mut()
            && cache.dim == dim
        {
            if cache.is_coherent(data_version, current_epoch, dim) {
                return Ok(true);
            }
            if cache.try_apply_mutations(
                conn,
                data_version,
                current_epoch,
                min_seq,
                max_seq,
                max_bytes,
            )? {
                return Ok(true);
            }
        }

        // Drop the old cache BEFORE allocating the new one so peak RSS never doubles.
        *guard = None;
        let loaded = VectorIndexCache::load(conn, dim, current_epoch, max_bytes)?;
        let available = loaded.is_some();
        *guard = loaded;
        Ok(available)
    }

    fn warn_mismatched_once(&self, mismatched_rows: usize, expected_dim: usize) {
        if !self.mismatch_warned.swap(true, AtomicOrdering::Relaxed) {
            eprintln!(
                "warning: skipped {mismatched_rows} drawer(s) with mismatched embedding dimensions (expected {expected_dim} dims); run `mempalace-rs remine --mismatched`"
            );
        }
    }

    /// Inspects store embedding metadata, dimension mismatches, and vector cache state.
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail or the blocking task cannot join.
    pub async fn health(&self) -> Result<StoreHealth> {
        let configured_model = self.embedding_model.clone();
        let embedding_dim = self.embedder.embedding_dim();
        let vector_cache_enabled = self.vector_cache_enabled;
        let vector_cache = Arc::clone(&self.vector_cache);

        self.run_with_reader(move |conn| {
            let embedding_model = stored_embedding_model(conn)?;
            let embedding_representation = stored_embedding_representation(conn)?;
            let mismatched_embedding_rows = if let Some(dim) = embedding_dim.filter(|&d| d > 0) {
                let expected_bytes = (dim as i64).saturating_mul(std::mem::size_of::<f32>() as i64);
                let count: i64 = conn.query_row(
                    "SELECT COUNT(*) FROM drawers WHERE length(embedding) != ?1",
                    params![expected_bytes],
                    |row| row.get(0),
                )?;
                count.max(0) as usize
            } else {
                let mut stmt = conn.prepare_cached(
                    "SELECT length(embedding), COUNT(*) FROM drawers GROUP BY length(embedding)",
                )?;
                let counts = stmt
                    .query_map([], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?)))?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                if counts.len() <= 1 {
                    0
                } else {
                    let total: i64 = counts.iter().map(|(_, count)| *count).sum();
                    let majority = counts.iter().map(|(_, count)| *count).max().unwrap_or(0);
                    (total - majority).max(0) as usize
                }
            };
            let vector_cache_rows = vector_cache
                .read()
                .map_err(|_| MempalaceError::LockPoisoned("vector_cache"))?
                .as_ref()
                .map_or(0, |cache| cache.live_rows);

            Ok(StoreHealth {
                embedding_model,
                configured_model,
                embedding_dim,
                embedding_representation,
                mismatched_embedding_rows,
                vector_cache_enabled,
                vector_cache_rows,
            })
        })
        .await
    }

    /// Delete all drawers in a wing. Cascades to FTS via triggers.
    /// Returns the number of deleted drawers.
    pub async fn delete_wing(&self, wing: &str) -> Result<usize> {
        let wing = wing.to_owned();
        let write_epoch = Arc::clone(&self.write_epoch);
        self.run_with_conn(move |conn| {
            let deleted = conn.execute("DELETE FROM drawers WHERE wing = ?1", params![wing])?;
            if deleted > 0 {
                let _ = prune_mutation_log(conn, MUTATION_LOG_RETAIN_ROWS);
                write_epoch.fetch_add(1, AtomicOrdering::Release);
            }
            Ok(deleted)
        })
        .await
    }

    /// Re-embeds only drawers whose stored embedding blob byte length does not match the model dimension.
    ///
    /// # Errors
    /// Returns an error if the model or representation metadata mismatches, embedding fails,
    /// or SQLite returns an error.
    pub async fn remine_mismatched(&self, wing: Option<&str>) -> Result<usize> {
        let _remine_guard = self.remine_lock.lock().await;
        let wing = wing.map(str::to_owned);
        let embedding_model = self.embedding_model.clone();

        let (initial_model, initial_representation) = self
            .run_with_conn(|conn| {
                Ok((
                    stored_embedding_model(conn)?,
                    stored_embedding_representation(conn)?,
                ))
            })
            .await?;
        if initial_model
            .as_deref()
            .is_some_and(|stored| stored != embedding_model)
            || initial_representation
                .as_deref()
                .is_some_and(|stored| stored != CURRENT_EMBEDDING_REPRESENTATION)
        {
            return Err(MempalaceError::Embedding(
                "changing the embedding model or representation requires a full remine without --mismatched"
                    .to_owned(),
            ));
        }

        let embedder = Arc::clone(&self.embedder);
        let dim = self.run_blocking(move || embedder.probe_dim()).await?;
        if dim == 0 {
            return Err(MempalaceError::Embedding(
                "embedding model returned zero dimensions".to_owned(),
            ));
        }
        let expected_bytes = (dim as i64).saturating_mul(std::mem::size_of::<f32>() as i64);

        let mut last_rowid: Option<i64> = None;
        let mut updated = 0_usize;

        loop {
            let wing_filter = wing.clone();
            let batch = self
                .run_with_conn(move |conn| {
                    let mut sql = String::from(
                        "SELECT rowid, id, content, retrieval_text, source_file, content_kind
                         FROM drawers
                         WHERE length(embedding) != ?",
                    );
                    let mut bind = vec![Value::Integer(expected_bytes)];
                    if let Some(wing) = wing_filter {
                        sql.push_str(" AND wing = ?");
                        bind.push(Value::Text(wing));
                    }
                    if let Some(cursor) = last_rowid {
                        sql.push_str(" AND rowid > ?");
                        bind.push(Value::Integer(cursor));
                    }
                    sql.push_str(" ORDER BY rowid LIMIT ?");
                    bind.push(Value::Integer(REMINE_BATCH_SIZE));

                    let mut statement = conn.prepare(&sql)?;
                    let rows = statement
                        .query_map(params_from_iter(bind), |row| {
                            Ok((
                                row.get::<_, i64>(0)?,
                                row.get::<_, String>(1)?,
                                row.get::<_, String>(2)?,
                                row.get::<_, Option<String>>(3)?,
                                row.get::<_, Option<String>>(4)?,
                                row.get::<_, String>(5)?,
                            ))
                        })?
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    Ok(rows)
                })
                .await?;

            if batch.is_empty() {
                break;
            }

            let texts = batch
                .iter()
                .map(
                    |(_, _, content, retrieval_text, source_file, content_kind)| {
                        embedding_input(
                            content,
                            retrieval_text.as_deref(),
                            source_file.as_deref(),
                            ContentKind::from_db_str(content_kind),
                        )
                    },
                )
                .collect::<Vec<_>>();
            let embedder = Arc::clone(&self.embedder);
            let vectors = self
                .run_blocking(move || embedder.embed_batch(&texts))
                .await?;

            last_rowid = batch.last().map(|(rowid, ..)| *rowid);
            let rowids = batch.iter().map(|(rowid, ..)| *rowid).collect::<Vec<_>>();
            let batch_len = rowids.len();
            let write_epoch = Arc::clone(&self.write_epoch);

            self.run_with_conn(move |conn| {
                let transaction = conn.unchecked_transaction()?;
                {
                    let mut update = transaction
                        .prepare("UPDATE drawers SET embedding = ?1 WHERE rowid = ?2")?;
                    for (rowid, vector) in rowids.into_iter().zip(&vectors) {
                        update.execute(params![vector_to_blob(vector), rowid])?;
                    }
                }
                transaction.commit()?;
                write_epoch.fetch_add(1, AtomicOrdering::Release);
                Ok(())
            })
            .await?;

            updated += batch_len;
        }

        if updated > 0 {
            self.mismatch_warned.store(false, AtomicOrdering::Relaxed);
        }
        Ok(updated)
    }

    pub async fn remine_all(&self, wing: Option<&str>) -> Result<usize> {
        let _remine_guard = self.remine_lock.lock().await;
        let table_id = REMINE_TABLE_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
        let temp_table = format!("embedding_migration_{table_id}");

        let result = self.remine_all_inner(wing, &temp_table).await;
        let drop_sql = format!("DROP TABLE IF EXISTS temp.{temp_table};");
        let _ = self
            .run_with_conn(move |conn| {
                conn.execute_batch(&drop_sql)?;
                Ok(())
            })
            .await;
        result
    }

    async fn remine_all_inner(&self, wing: Option<&str>, temp_table: &str) -> Result<usize> {
        let embedding_model = self.embedding_model.clone();
        let (initial_model, initial_representation) = self
            .run_with_conn(|conn| {
                Ok((
                    stored_embedding_model(conn)?,
                    stored_embedding_representation(conn)?,
                ))
            })
            .await?;
        if wing.is_some()
            && (initial_model
                .as_deref()
                .is_some_and(|stored| stored != embedding_model)
                || initial_representation.as_deref() != Some(CURRENT_EMBEDDING_REPRESENTATION))
        {
            return Err(MempalaceError::Embedding(
                "changing the embedding model or representation requires a full remine without --wing"
                    .to_owned(),
            ));
        }

        let create_sql = format!(
            "CREATE TEMP TABLE {temp_table} (
                id TEXT PRIMARY KEY,
                embedding BLOB NOT NULL
             );"
        );
        self.run_with_conn(move |conn| {
            conn.execute_batch(&create_sql)?;
            Ok(())
        })
        .await?;

        let wing_owned = wing.map(str::to_owned);
        let mut last_rowid: Option<i64> = None;
        let mut total = 0_usize;
        let insert_sql = format!("INSERT INTO {temp_table}(id, embedding) VALUES (?1, ?2)");

        loop {
            let wing_filter = wing_owned.clone();
            let batch = self
                .run_with_conn(move |conn| {
                    let mut sql = String::from(
                        "SELECT rowid, id, content, retrieval_text, source_file, content_kind
                         FROM drawers",
                    );
                    let mut conditions = Vec::new();
                    let mut bind = Vec::new();
                    if let Some(wing) = wing_filter {
                        conditions.push("wing = ?");
                        bind.push(Value::Text(wing));
                    }
                    if let Some(cursor) = last_rowid {
                        conditions.push("rowid > ?");
                        bind.push(Value::Integer(cursor));
                    }
                    if !conditions.is_empty() {
                        sql.push_str(" WHERE ");
                        sql.push_str(&conditions.join(" AND "));
                    }
                    sql.push_str(" ORDER BY rowid LIMIT ?");
                    bind.push(Value::Integer(REMINE_BATCH_SIZE));

                    let mut statement = conn.prepare(&sql)?;
                    let rows = statement
                        .query_map(params_from_iter(bind), |row| {
                            Ok((
                                row.get::<_, i64>(0)?,
                                row.get::<_, String>(1)?,
                                row.get::<_, String>(2)?,
                                row.get::<_, Option<String>>(3)?,
                                row.get::<_, Option<String>>(4)?,
                                row.get::<_, String>(5)?,
                            ))
                        })?
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    Ok(rows)
                })
                .await?;

            if batch.is_empty() {
                break;
            }

            let texts = batch
                .iter()
                .map(
                    |(_, _, content, retrieval_text, source_file, content_kind)| {
                        embedding_input(
                            content,
                            retrieval_text.as_deref(),
                            source_file.as_deref(),
                            ContentKind::from_db_str(content_kind),
                        )
                    },
                )
                .collect::<Vec<_>>();
            let embedder = Arc::clone(&self.embedder);
            let vectors = self
                .run_blocking(move || embedder.embed_batch(&texts))
                .await?;

            last_rowid = batch.last().map(|(rowid, ..)| *rowid);
            let batch_len = batch.len();
            let ids = batch.into_iter().map(|(_, id, ..)| id).collect::<Vec<_>>();
            let insert_sql_owned = insert_sql.clone();

            self.run_with_conn(move |conn| {
                let transaction = conn.unchecked_transaction()?;
                {
                    let mut insert = transaction.prepare(&insert_sql_owned)?;
                    for (id, vector) in ids.into_iter().zip(&vectors) {
                        insert.execute(params![id, vector_to_blob(vector)])?;
                    }
                }
                transaction.commit()?;
                Ok(())
            })
            .await?;

            total += batch_len;
        }

        let temp_table_owned = temp_table.to_owned();
        let write_epoch = Arc::clone(&self.write_epoch);
        let mismatch_warned = Arc::clone(&self.mismatch_warned);
        let wing_commit = wing_owned;

        self.run_with_conn(move |conn| {
            let transaction = conn.unchecked_transaction()?;
            if stored_embedding_model(&transaction)? != initial_model {
                return Err(MempalaceError::Embedding(
                    "the embedding model changed during remine; retry the operation".to_owned(),
                ));
            }
            if stored_embedding_representation(&transaction)? != initial_representation {
                return Err(MempalaceError::Embedding(
                    "the embedding representation changed during remine; retry the operation"
                        .to_owned(),
                ));
            }

            let current_count: i64 = if let Some(wing) = &wing_commit {
                transaction.query_row(
                    "SELECT COUNT(*) FROM drawers WHERE wing = ?1",
                    params![wing],
                    |row| row.get(0),
                )?
            } else {
                transaction.query_row("SELECT COUNT(*) FROM drawers", [], |row| row.get(0))?
            };
            let matched_count: i64 = if let Some(wing) = &wing_commit {
                let sql = format!(
                    "SELECT COUNT(*) FROM drawers AS d
                     JOIN {temp_table_owned} AS m ON m.id = d.id
                     WHERE d.wing = ?1"
                );
                transaction.query_row(&sql, params![wing], |row| row.get(0))?
            } else {
                let sql = format!(
                    "SELECT COUNT(*) FROM drawers AS d
                     JOIN {temp_table_owned} AS m ON m.id = d.id"
                );
                transaction.query_row(&sql, [], |row| row.get(0))?
            };
            if current_count != total as i64 || matched_count != total as i64 {
                return Err(MempalaceError::Embedding(
                    "drawers changed during remine; no embeddings were replaced, retry the operation"
                        .to_owned(),
                ));
            }

            if let Some(wing) = &wing_commit {
                let sql = format!(
                    "UPDATE drawers SET embedding = (
                        SELECT embedding FROM {temp_table_owned} WHERE id = drawers.id
                     ) WHERE wing = ?1"
                );
                transaction.execute(&sql, params![wing])?;
            } else {
                let sql = format!(
                    "UPDATE drawers SET embedding = (
                        SELECT embedding FROM {temp_table_owned} WHERE id = drawers.id
                     )"
                );
                transaction.execute(&sql, [])?;
                transaction.execute(
                    "INSERT INTO store_metadata(key, value) VALUES (?1, ?2)
                     ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    params![EMBEDDING_MODEL_KEY, embedding_model],
                )?;
                transaction.execute(
                    "INSERT INTO store_metadata(key, value) VALUES (?1, ?2)
                     ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    params![
                        EMBEDDING_REPRESENTATION_KEY,
                        CURRENT_EMBEDDING_REPRESENTATION
                    ],
                )?;
            }

            transaction.commit()?;
            let _ = prune_mutation_log(conn, if wing_commit.is_none() { 1 } else { MUTATION_LOG_RETAIN_ROWS });
            write_epoch.fetch_add(1, AtomicOrdering::Release);
            if wing_commit.is_none() {
                mismatch_warned.store(false, AtomicOrdering::Relaxed);
            }
            Ok(())
        })
        .await?;

        Ok(total)
    }
}

#[async_trait]
impl MemoryStore for SqliteMemoryStore {
    async fn add_drawer(&self, drawer: Drawer) -> Result<()> {
        self.add_drawers(vec![drawer]).await
    }

    async fn add_drawers(&self, drawers: Vec<Drawer>) -> Result<()> {
        if drawers.is_empty() {
            return Ok(());
        }

        let embedding_model = self.embedding_model.clone();
        self.run_with_conn(move |conn| ensure_embedding_metadata_for(conn, &embedding_model, true))
            .await?;

        let texts: Vec<String> = drawers
            .iter()
            .map(|drawer| {
                embedding_input(
                    &drawer.content,
                    drawer.retrieval_text.as_deref(),
                    drawer.metadata.source_file.as_deref(),
                    drawer.metadata.content_kind,
                )
            })
            .collect();
        let embedder = Arc::clone(&self.embedder);
        let vectors = self
            .run_blocking(move || embedder.embed_batch(&texts))
            .await?;
        let write_epoch = Arc::clone(&self.write_epoch);

        self.run_with_conn(move |conn| {
            let tx = conn.unchecked_transaction()?;
            {
                let mut insert = tx.prepare(
                    "INSERT INTO drawers (id, content, retrieval_text, content_kind, wing, room, source_file, chunk_index, added_by, filed_at, embedding)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                )?;
                for (drawer, vector) in drawers.iter().zip(vectors.iter()) {
                    let blob = vector_to_blob(vector);
                    insert.execute(params![
                        drawer.id,
                        drawer.content,
                        drawer.retrieval_text,
                        drawer.metadata.content_kind.to_string(),
                        drawer.metadata.wing,
                        drawer.metadata.room,
                        drawer.metadata.source_file,
                        drawer.metadata.chunk_index,
                        drawer.metadata.added_by,
                        drawer.metadata.filed_at,
                        blob,
                    ])?;
                }
            }
            tx.commit()?;
            let _ = prune_mutation_log(conn, MUTATION_LOG_RETAIN_ROWS);
            write_epoch.fetch_add(1, AtomicOrdering::Release);
            Ok(())
        })
        .await
    }

    async fn get_drawer(&self, drawer_id: &str) -> Result<Option<Drawer>> {
        let drawer_id = drawer_id.to_owned();
        self.run_with_reader(move |conn| {
            let mut stmt = conn.prepare_cached(
                "SELECT id, content, retrieval_text, content_kind, wing, room, source_file, chunk_index, added_by, filed_at
                 FROM drawers WHERE id = ?1",
            )?;
            let rows = stmt
                .query_map(params![drawer_id], row_to_drawer)?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(rows.into_iter().next())
        })
        .await
    }

    async fn delete_drawer(&self, drawer_id: &str) -> Result<bool> {
        let drawer_id = drawer_id.to_owned();
        let write_epoch = Arc::clone(&self.write_epoch);
        self.run_with_conn(move |conn| {
            let deleted = conn.execute("DELETE FROM drawers WHERE id = ?1", params![drawer_id])?;
            if deleted > 0 {
                write_epoch.fetch_add(1, AtomicOrdering::Release);
            }
            Ok(deleted > 0)
        })
        .await
    }

    async fn delete_source_file(&self, source_file: &str) -> Result<usize> {
        let source_file = source_file.to_owned();
        let write_epoch = Arc::clone(&self.write_epoch);
        self.run_with_conn(move |conn| {
            let deleted = conn.execute(
                "DELETE FROM drawers WHERE source_file = ?1",
                params![source_file],
            )?;
            if deleted > 0 {
                let _ = prune_mutation_log(conn, MUTATION_LOG_RETAIN_ROWS);
                write_epoch.fetch_add(1, AtomicOrdering::Release);
            }
            Ok(deleted)
        })
        .await
    }

    async fn list_drawers(&self, wing: Option<&str>) -> Result<Vec<Drawer>> {
        let wing = wing.map(str::to_owned);
        self.run_with_reader(move |conn| {
            let (sql, params_vec): (&str, Vec<Value>) = if let Some(w) = wing {
                (
                    "SELECT id, content, retrieval_text, content_kind, wing, room, source_file, chunk_index, added_by, filed_at
                     FROM drawers WHERE wing = ?",
                    vec![Value::Text(w)],
                )
            } else {
                (
                    "SELECT id, content, retrieval_text, content_kind, wing, room, source_file, chunk_index, added_by, filed_at
                     FROM drawers",
                    Vec::new(),
                )
            };

            let mut stmt = conn.prepare_cached(sql)?;
            let rows = stmt
                .query_map(params_from_iter(params_vec), row_to_drawer)?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(rows)
        })
        .await
    }

    async fn search(&self, query: SearchQuery) -> Result<Vec<SearchHit>> {
        if query.limit == 0 {
            return Ok(Vec::new());
        }

        let embedding_model = self.embedding_model.clone();
        self.run_with_reader(move |conn| {
            ensure_embedding_metadata_for(conn, &embedding_model, false)
        })
        .await?;

        let result_limit = query.limit.min(1024);
        let retrieval_limit = Self::retrieval_limit(query.limit);
        let query_views = query_embedding_views(&query.query);
        let query_texts = query_views
            .iter()
            .map(|view| view.text.clone())
            .collect::<Vec<_>>();
        let embedder = Arc::clone(&self.embedder);
        let query_vectors = self
            .run_blocking(move || embedder.embed_batch(&query_texts))
            .await?;
        let query_dim = query_vectors
            .first()
            .ok_or_else(|| MempalaceError::Embedding("no query embedding returned".to_owned()))?
            .len();
        if query_dim == 0 {
            return Err(MempalaceError::Embedding(
                "query embedding has zero dimensions".to_owned(),
            ));
        }
        let expected_bytes = query_dim.saturating_mul(std::mem::size_of::<f32>());

        let query_is_nonzero = query_vectors
            .iter()
            .map(|vector| vector.iter().any(|&v| v != 0.0))
            .collect::<Vec<_>>();
        let norm_queries = query_vectors
            .iter()
            .map(|vector| normalize_vector_slice(vector))
            .collect::<Vec<_>>();

        // Check/refresh warm SQ8 cache under a reader connection, then score in-place under read lock.
        let cache_ready = if self.vector_cache_enabled {
            let store_clone = self.clone();
            let pool = Arc::clone(&self.read_pool);
            self.run_blocking(move || {
                pool.with_reader(|conn| store_clone.ensure_or_refresh_vector_cache(conn, query_dim))
            })
            .await?
        } else {
            false
        };

        let query_views_targets = query_views.iter().map(|v| v.target).collect::<Vec<_>>();
        let has_metadata_filter = query.wing.is_some() || query.room.is_some();

        // Try the warm SQ8 cache first (Stage 1 coarse -> Stage 2 exact f32 rescore).
        let cached_stage1 = if cache_ready {
            let vector_cache = Arc::clone(&self.vector_cache);
            let query_wing = query.wing.clone();
            let query_room = query.room.clone();
            let norm_queries_for_score = norm_queries.clone();
            let targets_for_score = query_views_targets.clone();
            let nonzero_for_score = query_is_nonzero.clone();
            let coarse_limit = retrieval_limit.saturating_add(COARSE_RESCORE_EXTRA);
            self.run_blocking(move || {
                let guard = vector_cache
                    .read()
                    .map_err(|_| MempalaceError::LockPoisoned("vector_cache"))?;
                let Some(cache) = guard.as_ref() else {
                    return Ok(None);
                };
                if cache.dim != query_dim || (has_metadata_filter && cache.mismatched_rows > 0) {
                    return Ok(None);
                }
                let wing_id = match query_wing.as_deref() {
                    Some(wing) => match cache.wing_id(wing) {
                        Some(id) => Some(id),
                        None => return Ok(Some(None)),
                    },
                    None => None,
                };
                let room_id = match query_room.as_deref() {
                    Some(room) => match cache.room_id(room) {
                        Some(id) => Some(id),
                        None => return Ok(Some(None)),
                    },
                    None => None,
                };
                let (coarse_heaps, valid_count, has_code, has_general) = score_cache_sq8(
                    cache,
                    &norm_queries_for_score,
                    &targets_for_score,
                    &nonzero_for_score,
                    wing_id,
                    room_id,
                    coarse_limit,
                );
                Ok(Some(Some((
                    coarse_heaps,
                    valid_count,
                    cache.mismatched_rows,
                    wing_id,
                    room_id,
                    has_code,
                    has_general,
                ))))
            })
            .await?
        } else {
            None
        };

        let (
            vector_heaps,
            mut known_scores,
            valid_rows,
            mut mismatched_rows,
            used_cache_filter,
            filtered_kinds,
            scan_has_code,
            scan_has_general,
        ) = match cached_stage1 {
            Some(None) => return Ok(Vec::new()),
            Some(Some((
                coarse_heaps,
                valid_count,
                mismatched,
                wing_id,
                room_id,
                has_code,
                has_general,
            ))) => {
                // Stage 2: Exact f32 rescore of the deduplicated Stage 1 candidate union.
                let mut shortlist = Vec::new();
                for heap in &coarse_heaps {
                    shortlist.extend(heap.iter().map(|Reverse(c)| c.rowid));
                }
                shortlist.sort_unstable();
                shortlist.dedup();

                let pool = Arc::clone(&self.read_pool);
                let norm_queries_for_rescore = norm_queries.clone();
                let targets_for_rescore = query_views_targets.clone();
                let nonzero_for_rescore = query_is_nonzero.clone();
                let (exact_heaps, extra_mismatched) = self
                    .run_blocking(move || {
                        let mut heaps = targets_for_rescore
                            .iter()
                            .map(|_| BinaryHeap::with_capacity(retrieval_limit.saturating_add(1)))
                            .collect::<Vec<BinaryHeap<Reverse<VectorCandidate>>>>();
                        let view_count = targets_for_rescore.len();
                        let mut active_mask = vec![false; view_count];
                        let mut view_scores = vec![0.0_f32; view_count];
                        let mut rescore_mismatched = 0_usize;

                        pool.with_reader(|conn| {
                            for chunk in shortlist.chunks(SQL_IN_CHUNK_SIZE) {
                                let ph = placeholders(chunk.len());
                                let sql = format!(
                                    "SELECT rowid, embedding, content_kind FROM drawers WHERE rowid IN ({ph})"
                                );
                                let mut stmt = conn.prepare(&sql)?;
                                let mut rows = stmt.query(params_from_iter(
                                    chunk.iter().copied().map(Value::Integer),
                                ))?;
                                while let Some(row) = rows.next()? {
                                    let rowid: i64 = row.get(0)?;
                                    let blob = blob_ref(row, 1)?;
                                    if blob.len() != expected_bytes {
                                        rescore_mismatched += 1;
                                        continue;
                                    }
                                    let content_kind = ContentKind::from_db_str(str_ref(row, 2)?);
                                    let mut any_active = false;
                                    for (idx, target) in targets_for_rescore.iter().enumerate() {
                                        let active = target.applies_to(content_kind)
                                            && nonzero_for_rescore[idx];
                                        active_mask[idx] = active;
                                        any_active |= active;
                                    }
                                    if any_active {
                                        score_blob_multiview(
                                            blob,
                                            &norm_queries_for_rescore,
                                            &active_mask,
                                            &mut view_scores,
                                        );
                                    }
                                    for ((target, &is_nonzero), (heap, &similarity)) in
                                        targets_for_rescore
                                            .iter()
                                            .zip(&nonzero_for_rescore)
                                            .zip(heaps.iter_mut().zip(&view_scores))
                                    {
                                        if !target.applies_to(content_kind) {
                                            continue;
                                        }
                                        let sim = if is_nonzero { similarity } else { 0.0 };
                                        retain_top_candidate(
                                            heap,
                                            VectorCandidate {
                                                rowid,
                                                similarity: sim,
                                            },
                                            retrieval_limit,
                                        );
                                    }
                                }
                            }
                            Ok(())
                        })?;
                        Ok((heaps, rescore_mismatched))
                    })
                    .await?;
                (
                    exact_heaps,
                    HashMap::<i64, f32>::new(),
                    valid_count,
                    mismatched.saturating_add(extra_mismatched),
                    Some((wing_id, room_id)),
                    None,
                    has_code,
                    has_general,
                )
            }
            None => {
                let pool = Arc::clone(&self.read_pool);
                let query_for_scan = query.clone();
                let norm_queries_for_scan = norm_queries.clone();
                let query_views_targets_scan = query_views_targets.clone();
                let query_is_nonzero_for_scan = query_is_nonzero.clone();
                let (heaps, valid_count, mismatched, kinds_map, has_code, has_general) = self
                    .run_blocking(move || {
                        pool.with_reader(|conn| {
                            let (filter_where, filter_params) =
                                SqliteMemoryStore::search_filter_clause(&query_for_scan);
                            let vector_sql = format!(
                                "SELECT rowid, embedding, content_kind FROM drawers {filter_where}"
                            );
                            let mut vector_stmt = conn.prepare_cached(&vector_sql)?;
                            let mut vector_rows =
                                vector_stmt.query(params_from_iter(filter_params))?;
                            let mut heaps = query_views_targets_scan
                                .iter()
                                .map(|_| {
                                    BinaryHeap::with_capacity(retrieval_limit.saturating_add(1))
                                })
                                .collect::<Vec<BinaryHeap<Reverse<VectorCandidate>>>>();
                            let view_count = query_views_targets_scan.len();
                            let mut active_mask = vec![false; view_count];
                            let mut view_scores = vec![0.0_f32; view_count];
                            let mut valid_rows = 0_usize;
                            let mut mismatched_rows = 0_usize;
                            let mut has_code = false;
                            let mut has_general = false;
                            let track_filtered_kinds =
                                query_for_scan.wing.is_some() || query_for_scan.room.is_some();
                            let mut filtered_kinds = if track_filtered_kinds {
                                Some(HashMap::<i64, ContentKind>::new())
                            } else {
                                None
                            };

                            while let Some(row) = vector_rows.next()? {
                                let rowid: i64 = row.get(0)?;
                                let blob = blob_ref(row, 1)?;
                                if blob.len() != expected_bytes {
                                    mismatched_rows += 1;
                                    continue;
                                }
                                let content_kind = ContentKind::from_db_str(str_ref(row, 2)?);
                                valid_rows += 1;
                                if content_kind == ContentKind::Code {
                                    has_code = true;
                                } else {
                                    has_general = true;
                                }
                                if let Some(map) = filtered_kinds.as_mut() {
                                    map.insert(rowid, content_kind);
                                }

                                let mut any_active = false;
                                for (idx, target) in query_views_targets_scan.iter().enumerate() {
                                    let active = target.applies_to(content_kind)
                                        && query_is_nonzero_for_scan[idx];
                                    active_mask[idx] = active;
                                    any_active |= active;
                                }
                                if any_active {
                                    score_blob_multiview(
                                        blob,
                                        &norm_queries_for_scan,
                                        &active_mask,
                                        &mut view_scores,
                                    );
                                }
                                for ((target, &is_nonzero), (heap, &similarity)) in
                                    query_views_targets_scan
                                        .iter()
                                        .zip(&query_is_nonzero_for_scan)
                                        .zip(heaps.iter_mut().zip(&view_scores))
                                {
                                    if !target.applies_to(content_kind) {
                                        continue;
                                    }
                                    let sim = if is_nonzero { similarity } else { 0.0 };
                                    retain_top_candidate(
                                        heap,
                                        VectorCandidate {
                                            rowid,
                                            similarity: sim,
                                        },
                                        retrieval_limit,
                                    );
                                }
                            }
                            Ok((
                                heaps,
                                valid_rows,
                                mismatched_rows,
                                filtered_kinds,
                                has_code,
                                has_general,
                            ))
                        })
                    })
                    .await?;
                (
                    heaps,
                    HashMap::<i64, f32>::new(),
                    valid_count,
                    mismatched,
                    None,
                    kinds_map,
                    has_code,
                    has_general,
                )
            }
        };

        if valid_rows == 0 && mismatched_rows > 0 {
            return Err(MempalaceError::Embedding(format!(
                "all {mismatched_rows} stored embedding(s) have mismatched dimensions (expected {query_dim} dims); run `mempalace-rs remine`"
            )));
        }
        if valid_rows > 0 && mismatched_rows > 0 {
            self.warn_mismatched_once(mismatched_rows, query_dim);
        }

        let mut fused_scores = HashMap::<i64, f32>::new();
        for (view_index, heap) in vector_heaps.into_iter().enumerate() {
            let mut candidates = heap
                .into_iter()
                .map(|Reverse(candidate)| candidate)
                .collect::<Vec<_>>();
            if view_index == 0 {
                known_scores.reserve(candidates.len());
                for candidate in &candidates {
                    known_scores.insert(candidate.rowid, candidate.similarity);
                }
            }
            candidates.sort_by(|left, right| right.cmp(left));
            let weight = query_views[view_index].weight;
            for (rank, candidate) in candidates.iter().enumerate() {
                *fused_scores.entry(candidate.rowid).or_default() +=
                    weight * reciprocal_rank_score(rank, RRF_K);
            }
        }

        let pool = Arc::clone(&self.read_pool);
        let vector_cache = Arc::clone(&self.vector_cache);
        let original_query_norm = norm_queries.into_iter().next().unwrap_or_default();
        let original_query_nonzero = query_is_nonzero.first().copied().unwrap_or(false);
        let store_warn = self.clone();

        self.run_blocking(move || {
            let fts_results = pool.with_reader(|conn| {
                if let Some((wing_id, room_id)) = used_cache_filter {
                    let guard = vector_cache
                        .read()
                        .map_err(|_| MempalaceError::LockPoisoned("vector_cache"))?;
                    if let Some(cache) = guard.as_ref() {
                        return fts_ranked_candidates_with_eligibility(
                            conn,
                            &query,
                            retrieval_limit,
                            FtsEligibility::Cached {
                                cache,
                                wing_id,
                                room_id,
                                has_code: scan_has_code,
                                has_general: scan_has_general,
                            },
                        );
                    }
                }
                let eligibility = if let Some(ref kinds) = filtered_kinds {
                    FtsEligibility::FilteredMap {
                        kinds,
                        has_code: scan_has_code,
                        has_general: scan_has_general,
                    }
                } else {
                    FtsEligibility::Sql {
                        has_code: scan_has_code,
                        has_general: scan_has_general,
                    }
                };
                fts_ranked_candidates_with_eligibility(conn, &query, retrieval_limit, eligibility)
            })?;

            for ranked_rowids in fts_results {
                for (rank, rowid) in ranked_rowids.rowids.into_iter().enumerate() {
                    *fused_scores.entry(rowid).or_default() +=
                        ranked_rowids.weight * reciprocal_rank_score(rank, RRF_K);
                }
            }
            if fused_scores.is_empty() {
                return Ok(Vec::new());
            }

            let mut ordered_rowids = fused_scores.keys().copied().collect::<Vec<_>>();
            ordered_rowids.sort_unstable();

            let mut rowids_known = Vec::new();
            let mut rowids_need_blob = Vec::new();
            for rowid in ordered_rowids {
                if known_scores.contains_key(&rowid) {
                    rowids_known.push(rowid);
                } else {
                    rowids_need_blob.push(rowid);
                }
            }

            let mut hits = Vec::with_capacity(rowids_known.len() + rowids_need_blob.len());
            let mut fetch_mismatched = 0_usize;

            pool.with_reader(|conn| {
                for chunk in rowids_known.chunks(SQL_IN_CHUNK_SIZE) {
                    let ph = placeholders(chunk.len());
                    let fetch_sql = format!(
                        "SELECT rowid, id, content, retrieval_text, content_kind, wing, room, source_file, chunk_index, added_by, filed_at
                         FROM drawers WHERE rowid IN ({ph})"
                    );
                    let mut fetch_stmt = conn.prepare(&fetch_sql)?;
                    let mut fetched_rows = fetch_stmt.query(params_from_iter(
                        chunk.iter().copied().map(Value::Integer),
                    ))?;
                    while let Some(row) = fetched_rows.next()? {
                        let rowid: i64 = row.get(0)?;
                        let Some(&score) = known_scores.get(&rowid) else {
                            continue;
                        };
                        let Some(&relevance) = fused_scores.get(&rowid) else {
                            continue;
                        };
                        hits.push(SearchHit {
                            drawer: row_to_drawer_offset(row, 1)?,
                            score,
                            relevance,
                        });
                    }
                }

                for chunk in rowids_need_blob.chunks(SQL_IN_CHUNK_SIZE) {
                    let ph = placeholders(chunk.len());
                    let fetch_sql = format!(
                        "SELECT rowid, id, content, retrieval_text, content_kind, wing, room, source_file, chunk_index, added_by, filed_at, embedding
                         FROM drawers WHERE rowid IN ({ph})"
                    );
                    let mut fetch_stmt = conn.prepare(&fetch_sql)?;
                    let mut fetched_rows = fetch_stmt.query(params_from_iter(
                        chunk.iter().copied().map(Value::Integer),
                    ))?;
                    while let Some(row) = fetched_rows.next()? {
                        let rowid: i64 = row.get(0)?;
                        let blob = blob_ref(row, 11)?;
                        let Some(score) =
                            cosine_similarity_blob_opt(&original_query_norm, original_query_nonzero, blob)
                        else {
                            fetch_mismatched += 1;
                            continue;
                        };
                        let Some(&relevance) = fused_scores.get(&rowid) else {
                            continue;
                        };
                        hits.push(SearchHit {
                            drawer: row_to_drawer_offset(row, 1)?,
                            score,
                            relevance,
                        });
                    }
                }
                Ok(())
            })?;

            if fetch_mismatched > 0 {
                mismatched_rows += fetch_mismatched;
                if valid_rows == 0 && hits.is_empty() {
                    return Err(MempalaceError::Embedding(format!(
                        "all {mismatched_rows} stored embedding(s) have mismatched dimensions (expected {query_dim} dims); run `mempalace-rs remine`"
                    )));
                }
                store_warn.warn_mismatched_once(mismatched_rows, query_dim);
            }

            normalize_relevance_scores(&mut hits);
            rerank_search_hits(&mut hits, &query);
            hits.retain(|h| {
                query
                    .min_score
                    .is_none_or(|threshold| h.score >= threshold)
            });
            hits.truncate(result_limit);

            Ok(hits)
        })
        .await
    }

    async fn status(&self) -> Result<StoreStatus> {
        self.run_with_reader(|conn| {
            let count: i64 =
                conn.query_row("SELECT COUNT(*) FROM drawers", [], |row| row.get(0))?;
            Ok(StoreStatus {
                total_drawers: count as usize,
            })
        })
        .await
    }

    async fn has_source_file(&self, source_file: &str) -> Result<bool> {
        let source_file = source_file.to_owned();
        self.run_with_reader(move |conn| {
            let count: i64 = conn.query_row(
                "SELECT COUNT(*) FROM drawers WHERE source_file = ?1",
                params![source_file],
                |row| row.get(0),
            )?;
            Ok(count > 0)
        })
        .await
    }

    async fn source_files(&self) -> Result<HashSet<String>> {
        self.run_with_reader(|conn| {
            let mut stmt = conn.prepare_cached(
                "SELECT DISTINCT source_file FROM drawers WHERE source_file IS NOT NULL",
            )?;
            let files = stmt
                .query_map([], |row| row.get::<_, String>(0))?
                .collect::<std::result::Result<HashSet<String>, _>>()?;
            Ok(files)
        })
        .await
    }

    async fn room_counts(&self) -> Result<Vec<RoomStatus>> {
        self.run_with_reader(|conn| {
            let mut stmt = conn.prepare_cached(
                "SELECT wing, room, COUNT(*) as cnt FROM drawers GROUP BY wing, room ORDER BY wing, room",
            )?;
            let rows = stmt
                .query_map([], |row| {
                    Ok(RoomStatus {
                        wing: row.get(0)?,
                        room: row.get(1)?,
                        total_drawers: row.get::<_, i64>(2)? as usize,
                    })
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(rows)
        })
        .await
    }

    async fn room_graph_summaries(&self) -> Result<Vec<RoomGraphSummary>> {
        self.run_with_reader(|conn| {
            let mut stmt = conn.prepare_cached(
                "SELECT room, wing, COUNT(*), MAX(substr(filed_at, 1, 10))
                 FROM drawers
                 WHERE room != '' AND room != 'general'
                 GROUP BY room, wing
                 ORDER BY room, wing",
            )?;
            let rows = stmt
                .query_map([], |row| {
                    Ok(RoomGraphSummary {
                        room: row.get(0)?,
                        wing: row.get(1)?,
                        count: row.get::<_, i64>(2)?.max(0) as usize,
                        latest_date: row.get(3)?,
                    })
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(rows)
        })
        .await
    }

    async fn diary_drawers(&self, wing: &str, limit: usize) -> Result<(Vec<Drawer>, usize)> {
        let wing = wing.to_owned();
        self.run_with_reader(move |conn| {
            let total: i64 = conn.query_row(
                "SELECT COUNT(*) FROM drawers WHERE wing = ?1 AND room = 'diary'",
                params![&wing],
                |row| row.get(0),
            )?;
            if limit == 0 {
                return Ok((Vec::new(), total.max(0) as usize));
            }
            let mut stmt = conn.prepare_cached(
                "SELECT id, content, retrieval_text, content_kind, wing, room, source_file, chunk_index, added_by, filed_at
                 FROM drawers
                 WHERE wing = ?1 AND room = 'diary'
                 ORDER BY filed_at DESC
                 LIMIT ?2",
            )?;
            let rows = stmt
                .query_map(params![&wing, limit as i64], row_to_drawer)?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok((rows, total.max(0) as usize))
        })
        .await
    }
}

#[async_trait]
impl AgentSessionStore for SqliteMemoryStore {
    async fn agent_session_checkpoint(
        &self,
        adapter: &str,
        source_key: &str,
    ) -> Result<Option<AgentSessionCheckpoint>> {
        let adapter = adapter.to_owned();
        let source_key = source_key.to_owned();
        self.run_with_reader(move |conn| {
            let mut statement = conn.prepare_cached(
                "SELECT adapter, source_key, source_path, file_size, modified_ns,
                        byte_offset, fingerprint, parser_version, cursor_json, updated_at
                 FROM agent_session_sync_state
                 WHERE adapter = ?1 AND source_key = ?2",
            )?;
            match statement.query_row(params![adapter, source_key], |row| {
                Ok(AgentSessionCheckpoint {
                    adapter: row.get(0)?,
                    source_key: row.get(1)?,
                    source_path: row.get(2)?,
                    file_size: row.get::<_, i64>(3)?.max(0) as u64,
                    modified_ns: row.get(4)?,
                    byte_offset: row.get::<_, i64>(5)?.max(0) as u64,
                    fingerprint: row.get(6)?,
                    parser_version: row.get::<_, i64>(7)?.max(0) as u32,
                    cursor_json: row.get(8)?,
                    updated_at: row.get(9)?,
                })
            }) {
                Ok(checkpoint) => Ok(Some(checkpoint)),
                Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
                Err(error) => Err(error.into()),
            }
        })
        .await
    }

    async fn agent_session_root_initialized(&self, adapter: &str, root: &str) -> Result<bool> {
        let adapter = adapter.to_owned();
        let root = root.to_owned();
        self.run_with_reader(move |conn| {
            let count: i64 = conn.query_row(
                "SELECT COUNT(*) FROM agent_session_sync_roots
                 WHERE adapter = ?1 AND root_path = ?2",
                params![adapter, root],
                |row| row.get(0),
            )?;
            Ok(count > 0)
        })
        .await
    }

    async fn mark_agent_session_root_initialized(&self, adapter: &str, root: &str) -> Result<()> {
        let adapter = adapter.to_owned();
        let root = root.to_owned();
        self.run_with_conn(move |conn| {
            conn.execute(
                "INSERT INTO agent_session_sync_roots(adapter, root_path, initialized_at)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(adapter, root_path) DO UPDATE SET
                    initialized_at = excluded.initialized_at",
                params![adapter, root, chrono::Utc::now().to_rfc3339()],
            )?;
            Ok(())
        })
        .await
    }

    async fn commit_agent_session_sync(&self, commit: AgentSessionCommit) -> Result<usize> {
        self.commit_agent_session_sync_inner(commit, None, 0).await
    }

    async fn commit_agent_session_sync_fenced(
        &self,
        commit: AgentSessionCommit,
        lease_owner: Option<&str>,
        now_ms: i64,
    ) -> Result<usize> {
        let lease_owner = lease_owner.map(str::to_owned);
        self.commit_agent_session_sync_inner(commit, lease_owner, now_ms)
            .await
    }

    async fn try_acquire_agent_session_lease(
        &self,
        owner: &str,
        now_ms: i64,
        expires_at_ms: i64,
    ) -> Result<bool> {
        let owner = owner.to_owned();
        self.run_with_conn(move |conn| {
            let changed = conn.execute(
                "INSERT INTO agent_session_sync_leases(lease_name, owner, expires_at_ms)
                 VALUES ('agent-sessions', ?1, ?2)
                 ON CONFLICT(lease_name) DO UPDATE SET
                    owner = excluded.owner,
                    expires_at_ms = excluded.expires_at_ms
                 WHERE agent_session_sync_leases.owner = excluded.owner
                    OR agent_session_sync_leases.expires_at_ms < ?3",
                params![owner, expires_at_ms, now_ms],
            )?;
            Ok(changed > 0)
        })
        .await
    }

    async fn renew_agent_session_lease(&self, owner: &str, expires_at_ms: i64) -> Result<bool> {
        let owner = owner.to_owned();
        self.run_with_conn(move |conn| {
            let changed = conn.execute(
                "UPDATE agent_session_sync_leases
                 SET expires_at_ms = ?2
                 WHERE lease_name = 'agent-sessions' AND owner = ?1",
                params![owner, expires_at_ms],
            )?;
            Ok(changed > 0)
        })
        .await
    }

    async fn release_agent_session_lease(&self, owner: &str) -> Result<()> {
        let owner = owner.to_owned();
        self.run_with_conn(move |conn| {
            conn.execute(
                "DELETE FROM agent_session_sync_leases
                 WHERE lease_name = 'agent-sessions' AND owner = ?1",
                params![owner],
            )?;
            Ok(())
        })
        .await
    }
}

fn with_locked_conn<F, T>(conn: &Mutex<Connection>, f: F) -> Result<T>
where
    F: FnOnce(&Connection) -> Result<T>,
{
    let guard = conn
        .lock()
        .map_err(|_| MempalaceError::LockPoisoned("sqlite_connection"))?;
    f(&guard)
}

fn ensure_embedding_metadata_for(
    conn: &Connection,
    embedding_model: &str,
    initialize: bool,
) -> Result<()> {
    let stored = stored_embedding_model(conn)?;
    match stored {
        Some(stored) if stored != embedding_model => {
            return Err(MempalaceError::Embedding(format!(
                "store embeddings use model '{stored}', but this process is configured for '{embedding_model}'; reopen with --model {stored} or run a full `mempalace-rs --model {embedding_model} remine`"
            )));
        }
        Some(_) => {}
        None if initialize => {
            conn.execute(
                "INSERT INTO store_metadata(key, value) VALUES (?1, ?2)",
                params![EMBEDDING_MODEL_KEY, embedding_model],
            )?;
        }
        None => {}
    }

    let stored_representation = stored_embedding_representation(conn)?;
    match stored_representation.as_deref() {
        Some(CURRENT_EMBEDDING_REPRESENTATION) => Ok(()),
        Some(stored) => Err(MempalaceError::Embedding(format!(
            "store embeddings use representation '{stored}', but this version requires '{CURRENT_EMBEDDING_REPRESENTATION}'; run a full `mempalace-rs remine`"
        ))),
        None if initialize => {
            let drawer_count: i64 =
                conn.query_row("SELECT COUNT(*) FROM drawers", [], |row| row.get(0))?;
            if drawer_count > 0 {
                return Err(MempalaceError::Embedding(
                    "store embeddings use the legacy raw-content representation; run a full `mempalace-rs remine` before adding drawers"
                        .to_owned(),
                ));
            }
            conn.execute(
                "INSERT INTO store_metadata(key, value) VALUES (?1, ?2)",
                params![
                    EMBEDDING_REPRESENTATION_KEY,
                    CURRENT_EMBEDDING_REPRESENTATION
                ],
            )?;
            Ok(())
        }
        None => {
            let drawer_count: i64 =
                conn.query_row("SELECT COUNT(*) FROM drawers", [], |row| row.get(0))?;
            if drawer_count == 0 {
                Ok(())
            } else {
                Err(MempalaceError::Embedding(
                    "store embeddings use the legacy raw-content representation; run a full `mempalace-rs remine`"
                        .to_owned(),
                ))
            }
        }
    }
}

// --- Embedding Backend ---

enum EmbeddingBackend {
    Model2Vec {
        repo_or_path: String,
        inner: Box<Mutex<Option<StaticModel>>>,
        dimension: AtomicUsize,
    },
    #[cfg(test)]
    Deterministic { dim: usize },
}

impl EmbeddingBackend {
    fn embedding_dim(&self) -> Option<usize> {
        match self {
            Self::Model2Vec { dimension, .. } => {
                let dimension = dimension.load(AtomicOrdering::Relaxed);
                (dimension > 0).then_some(dimension)
            }
            #[cfg(test)]
            Self::Deterministic { dim } => Some(*dim),
        }
    }

    fn probe_dim(&self) -> Result<usize> {
        match self {
            Self::Model2Vec {
                repo_or_path,
                inner,
                dimension,
            } => {
                let mut guard = inner
                    .lock()
                    .map_err(|_| MempalaceError::LockPoisoned("model2vec"))?;
                if guard.is_none() {
                    *guard = Some(
                        StaticModel::from_pretrained(repo_or_path, None, None, None)
                            .map_err(|err| MempalaceError::Embedding(err.to_string()))?,
                    );
                }
                let Some(model) = guard.as_ref() else {
                    return Err(MempalaceError::Embedding(
                        "failed to initialize embedding model".to_owned(),
                    ));
                };
                let probe = model.encode(&["dimension probe".to_owned()]);
                let dim = probe.first().map_or(0, Vec::len);
                if dim > 0 {
                    dimension.store(dim, AtomicOrdering::Relaxed);
                }
                Ok(dim)
            }
            #[cfg(test)]
            Self::Deterministic { dim } => Ok(*dim),
        }
    }

    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Model2Vec {
                repo_or_path,
                inner,
                dimension,
            } => {
                let mut guard = inner
                    .lock()
                    .map_err(|_| MempalaceError::LockPoisoned("model2vec"))?;
                if guard.is_none() {
                    *guard = Some(
                        StaticModel::from_pretrained(repo_or_path, None, None, None)
                            .map_err(|err| MempalaceError::Embedding(err.to_string()))?,
                    );
                }
                let Some(model) = guard.as_ref() else {
                    return Err(MempalaceError::Embedding(
                        "failed to initialize embedding model".to_owned(),
                    ));
                };
                let embeddings = model.encode(texts);
                if let Some(first) = embeddings.first() {
                    dimension.store(first.len(), AtomicOrdering::Relaxed);
                }
                Ok(embeddings.into_iter().map(normalize_vector).collect())
            }
            #[cfg(test)]
            Self::Deterministic { dim } => Ok(texts
                .iter()
                .map(|text| deterministic_embedding(text, *dim))
                .collect()),
        }
    }
}

// --- Vector helpers ---

fn vector_to_blob(vector: &[f32]) -> Vec<u8> {
    vector.iter().flat_map(|f| f.to_le_bytes()).collect()
}

#[derive(Debug, Copy, Clone)]
struct VectorCandidate {
    rowid: i64,
    similarity: f32,
}

impl PartialEq for VectorCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.rowid == other.rowid && self.similarity.to_bits() == other.similarity.to_bits()
    }
}

impl Eq for VectorCandidate {}

impl PartialOrd for VectorCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for VectorCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.similarity
            .total_cmp(&other.similarity)
            .then_with(|| self.rowid.cmp(&other.rowid))
    }
}

fn retain_top_candidate(
    heap: &mut BinaryHeap<Reverse<VectorCandidate>>,
    candidate: VectorCandidate,
    limit: usize,
) {
    if limit == 0 || !candidate.similarity.is_finite() {
        return;
    }

    if heap.len() < limit {
        heap.push(Reverse(candidate));
        return;
    }

    if heap
        .peek()
        .is_some_and(|Reverse(lowest)| candidate > *lowest)
    {
        heap.pop();
        heap.push(Reverse(candidate));
    }
}

#[inline]
#[cfg(test)]
fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&av, &bv) in a_rem.iter().zip(b_rem) {
        sum += av * bv;
    }
    sum
}

/// Computes `stored_norm` once and dot products against all active pre-normalized query views
/// in a single pass over `blob`.
fn score_blob_multiview(
    blob: &[u8],
    norm_queries: &[Vec<f32>],
    active_mask: &[bool],
    out_scores: &mut [f32],
) {
    let view_count = norm_queries.len();
    let expected_dim = blob.len() / std::mem::size_of::<f32>();
    if blob.len() != expected_dim * std::mem::size_of::<f32>()
        || norm_queries.iter().any(|q| q.len() != expected_dim)
    {
        out_scores.fill(0.0);
        return;
    }

    if view_count <= 4 {
        let mut active_indices = [0_usize; 4];
        let mut active_count = 0_usize;
        for (idx, &is_active) in active_mask.iter().enumerate() {
            if is_active {
                active_indices[active_count] = idx;
                active_count += 1;
            }
        }
        let active_slice = &active_indices[..active_count];
        let mut dots = [0.0_f32; 4];
        let mut norm_sq0 = 0.0_f32;
        let mut norm_sq1 = 0.0_f32;
        let mut norm_sq2 = 0.0_f32;
        let mut norm_sq3 = 0.0_f32;

        let mut i = 0_usize;
        let (byte_chunks, byte_rem) = blob.as_chunks::<16>();
        for chunk in byte_chunks {
            let v0 = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let v1 = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let v2 = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
            let v3 = f32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
            norm_sq0 += v0 * v0;
            norm_sq1 += v1 * v1;
            norm_sq2 += v2 * v2;
            norm_sq3 += v3 * v3;
            for (slot, &view_idx) in active_slice.iter().enumerate() {
                if let Some(q) = norm_queries[view_idx].get(i..i + 4) {
                    dots[slot] += q[0] * v0 + q[1] * v1 + q[2] * v2 + q[3] * v3;
                }
            }
            i += 4;
        }
        let mut norm_sq = (norm_sq0 + norm_sq1) + (norm_sq2 + norm_sq3);
        let (rem_chunks, _) = byte_rem.as_chunks::<4>();
        for chunk in rem_chunks {
            let v = f32::from_le_bytes(*chunk);
            norm_sq += v * v;
            for (slot, &view_idx) in active_slice.iter().enumerate() {
                if let Some(&qv) = norm_queries[view_idx].get(i) {
                    dots[slot] += qv * v;
                }
            }
            i += 1;
        }

        out_scores[..view_count].fill(0.0);
        if norm_sq > 0.0 {
            let inv_norm = 1.0 / norm_sq.sqrt();
            if inv_norm.is_finite() {
                for (slot, &view_idx) in active_slice.iter().enumerate() {
                    out_scores[view_idx] = (dots[slot] * inv_norm).clamp(-1.0, 1.0);
                }
            }
        }
        return;
    }

    out_scores.fill(0.0);
    let mut norm_sq = 0.0_f32;
    let (chunks, _) = blob.as_chunks::<4>();
    for (i, chunk) in chunks.iter().enumerate() {
        let v = f32::from_le_bytes(*chunk);
        norm_sq += v * v;
        for (view_idx, query) in norm_queries.iter().enumerate() {
            if active_mask.get(view_idx).copied().unwrap_or(false)
                && let Some(&qv) = query.get(i)
            {
                out_scores[view_idx] += qv * v;
            }
        }
    }
    if norm_sq > 0.0 {
        let inv_norm = 1.0 / norm_sq.sqrt();
        if inv_norm.is_finite() {
            for (view_idx, score) in out_scores.iter_mut().enumerate() {
                if active_mask.get(view_idx).copied().unwrap_or(false) {
                    *score = (*score * inv_norm).clamp(-1.0, 1.0);
                }
            }
        } else {
            out_scores.fill(0.0);
        }
    } else {
        out_scores.fill(0.0);
    }
}

fn cosine_similarity_blob_opt(
    norm_query: &[f32],
    query_is_nonzero: bool,
    blob: &[u8],
) -> Option<f32> {
    let expected_bytes = norm_query.len().saturating_mul(std::mem::size_of::<f32>());
    if blob.len() != expected_bytes {
        return None;
    }
    if !query_is_nonzero {
        return Some(0.0);
    }

    let mut dot0 = 0.0_f32;
    let mut dot1 = 0.0_f32;
    let mut norm_sq0 = 0.0_f32;
    let mut norm_sq1 = 0.0_f32;
    let mut i = 0_usize;
    let (byte_chunks, byte_rem) = blob.as_chunks::<16>();
    for chunk in byte_chunks {
        let v0 = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let v1 = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let v2 = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        let v3 = f32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
        norm_sq0 += v0 * v0 + v1 * v1;
        norm_sq1 += v2 * v2 + v3 * v3;
        if let Some(q) = norm_query.get(i..i + 4) {
            dot0 += q[0] * v0 + q[1] * v1;
            dot1 += q[2] * v2 + q[3] * v3;
        }
        i += 4;
    }
    let mut dot = dot0 + dot1;
    let mut norm_sq = norm_sq0 + norm_sq1;
    let (rem_chunks, _) = byte_rem.as_chunks::<4>();
    for chunk in rem_chunks {
        let v = f32::from_le_bytes(*chunk);
        norm_sq += v * v;
        if let Some(&qv) = norm_query.get(i) {
            dot += qv * v;
        }
        i += 1;
    }
    if norm_sq == 0.0 {
        return Some(0.0);
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    if !inv_norm.is_finite() {
        return Some(0.0);
    }
    Some((dot * inv_norm).clamp(-1.0, 1.0))
}

#[inline]
fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    let mut acc0 = 0_i32;
    let mut acc1 = 0_i32;
    let mut acc2 = 0_i32;
    let mut acc3 = 0_i32;
    let mut acc4 = 0_i32;
    let mut acc5 = 0_i32;
    let mut acc6 = 0_i32;
    let mut acc7 = 0_i32;
    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b.as_chunks::<8>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks) {
        acc0 += i32::from(ac[0]) * i32::from(bc[0]);
        acc1 += i32::from(ac[1]) * i32::from(bc[1]);
        acc2 += i32::from(ac[2]) * i32::from(bc[2]);
        acc3 += i32::from(ac[3]) * i32::from(bc[3]);
        acc4 += i32::from(ac[4]) * i32::from(bc[4]);
        acc5 += i32::from(ac[5]) * i32::from(bc[5]);
        acc6 += i32::from(ac[6]) * i32::from(bc[6]);
        acc7 += i32::from(ac[7]) * i32::from(bc[7]);
    }
    let mut total = ((acc0 + acc1) + (acc2 + acc3)) + ((acc4 + acc5) + (acc6 + acc7));
    for (&av, &bv) in a_rem.iter().zip(b_rem) {
        total += i32::from(av) * i32::from(bv);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;

    let len = a.len().min(b.len());
    let mut acc = _mm256_setzero_si256();
    let mut i = 0_usize;

    while i + 16 <= len {
        // SAFETY: `i + 16 <= len <= a.len()` and `b.len()`; `_mm_loadu_si128` allows unaligned reads.
        let va8 = unsafe { _mm_loadu_si128(a.as_ptr().add(i).cast::<__m128i>()) };
        let vb8 = unsafe { _mm_loadu_si128(b.as_ptr().add(i).cast::<__m128i>()) };
        let va16 = _mm256_cvtepi8_epi16(va8);
        let vb16 = _mm256_cvtepi8_epi16(vb8);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va16, vb16));
        i += 16;
    }

    let mut lanes = [0_i32; 8];
    // SAFETY: `lanes` is a valid 8-element `i32` array (32 bytes); `_mm256_storeu_si256` allows unaligned writes.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), acc) };
    let mut total = lanes.iter().sum::<i32>();
    while i < len {
        total += i32::from(a[i]) * i32::from(b[i]);
        i += 1;
    }
    total
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_i8_neon(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::aarch64::*;

    let len = a.len().min(b.len());
    let mut acc = vdupq_n_s32(0);
    let mut i = 0_usize;

    while i + 16 <= len {
        // SAFETY: `i + 16 <= len <= a.len()` and `b.len()`.
        let va8 = unsafe { vld1q_s8(a.as_ptr().add(i)) };
        let vb8 = unsafe { vld1q_s8(b.as_ptr().add(i)) };
        let lo = vmull_s8(vget_low_s8(va8), vget_low_s8(vb8));
        let hi = vmull_s8(vget_high_s8(va8), vget_high_s8(vb8));
        acc = vpadalq_s16(acc, lo);
        acc = vpadalq_s16(acc, hi);
        i += 16;
    }

    let mut total = vaddvq_s32(acc);
    while i < len {
        total += i32::from(a[i]) * i32::from(b[i]);
        i += 1;
    }
    total
}

#[inline]
fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: runtime feature check confirmed AVX2 support.
            return unsafe { dot_i8_avx2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64.
        return unsafe { dot_i8_neon(a, b) };
    }
    #[allow(unreachable_code)]
    dot_i8_scalar(a, b)
}

struct QuantizedQuery {
    values: Vec<i8>,
    scale: f32,
}

fn score_cache_sq8(
    cache: &VectorIndexCache,
    norm_queries: &[Vec<f32>],
    targets: &[QueryViewTarget],
    query_is_nonzero: &[bool],
    wing_id: Option<u16>,
    room_id: Option<u16>,
    coarse_limit: usize,
) -> (Vec<BinaryHeap<Reverse<VectorCandidate>>>, usize, bool, bool) {
    let dim = cache.dim;
    let quantized_queries: Vec<QuantizedQuery> = norm_queries
        .iter()
        .zip(query_is_nonzero)
        .map(|(q, &nonzero)| {
            let mut values = vec![0_i8; dim];
            let scale = if nonzero {
                quantize_sq8_normalized(q, &mut values)
            } else {
                0.0
            };
            QuantizedQuery { values, scale }
        })
        .collect();

    let slab_indices: Vec<usize> = match (wing_id, room_id) {
        (Some(wid), Some(rid)) => cache
            .wing_room_slab
            .get(&(wid, rid))
            .copied()
            .into_iter()
            .collect(),
        (Some(wid), None) => cache
            .wing_to_slabs
            .get(wid as usize)
            .cloned()
            .unwrap_or_default(),
        (None, Some(rid)) => cache
            .room_to_slabs
            .get(rid as usize)
            .cloned()
            .unwrap_or_default(),
        (None, None) => (0..cache.slabs.len()).collect(),
    };

    if slab_indices.is_empty() {
        let heaps = targets
            .iter()
            .map(|_| BinaryHeap::new())
            .collect::<Vec<_>>();
        return (heaps, 0, false, false);
    }

    let total_live: usize = slab_indices
        .iter()
        .map(|&idx| cache.slabs[idx].live_len())
        .sum();

    let score_chunk = |slab_slice: &[usize]| {
        let mut heaps = targets
            .iter()
            .map(|_| BinaryHeap::with_capacity(coarse_limit.saturating_add(1)))
            .collect::<Vec<BinaryHeap<Reverse<VectorCandidate>>>>();
        let mut valid_rows = 0_usize;
        let mut has_code = false;
        let mut has_general = false;

        for &slab_idx in slab_slice {
            let slab = &cache.slabs[slab_idx];
            let row_count = slab.rowids.len();
            for row_idx in 0..row_count {
                let kind_byte = slab.kinds[row_idx];
                if kind_byte == KIND_TOMBSTONE {
                    continue;
                }
                let kind = content_kind_from_u8(kind_byte);
                valid_rows += 1;
                if kind == ContentKind::Code {
                    has_code = true;
                } else {
                    has_general = true;
                }
                let rowid = slab.rowids[row_idx];
                let row_scale = slab.scales[row_idx];
                let start = row_idx * dim;
                let row_vec = &slab.vectors_i8[start..start + dim];

                for (((qq, target), &is_nonzero), heap) in quantized_queries
                    .iter()
                    .zip(targets)
                    .zip(query_is_nonzero)
                    .zip(&mut heaps)
                {
                    if !target.applies_to(kind) {
                        continue;
                    }
                    let similarity = if is_nonzero && row_scale > 0.0 && qq.scale > 0.0 {
                        let dot = dot_i8(&qq.values, row_vec) as f32;
                        (dot * qq.scale * row_scale).clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                    retain_top_candidate(heap, VectorCandidate { rowid, similarity }, coarse_limit);
                }
            }
        }
        (heaps, valid_rows, has_code, has_general)
    };

    if total_live < PARALLEL_CACHE_THRESHOLD {
        return score_chunk(&slab_indices);
    }

    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8)
        .min((total_live / 1024).max(1));
    if max_threads <= 1 {
        return score_chunk(&slab_indices);
    }

    // Split a single huge slab across threads directly, or distribute slabs across threads.
    let partials = if slab_indices.len() == 1 {
        let slab = &cache.slabs[slab_indices[0]];
        let row_count = slab.rowids.len();
        let chunk_rows = row_count.div_ceil(max_threads);
        let q_ref = &quantized_queries;
        std::thread::scope(|scope| {
            let handles = (0..max_threads)
                .filter_map(|thread_idx| {
                    let start_row = thread_idx * chunk_rows;
                    if start_row >= row_count {
                        return None;
                    }
                    let end_row = (start_row + chunk_rows).min(row_count);
                    Some(scope.spawn(move || {
                        let mut heaps = targets
                            .iter()
                            .map(|_| BinaryHeap::with_capacity(coarse_limit.saturating_add(1)))
                            .collect::<Vec<BinaryHeap<Reverse<VectorCandidate>>>>();
                        let mut valid_rows = 0_usize;
                        let mut has_code = false;
                        let mut has_general = false;
                        for row_idx in start_row..end_row {
                            let kind_byte = slab.kinds[row_idx];
                            if kind_byte == KIND_TOMBSTONE {
                                continue;
                            }
                            let kind = content_kind_from_u8(kind_byte);
                            valid_rows += 1;
                            if kind == ContentKind::Code {
                                has_code = true;
                            } else {
                                has_general = true;
                            }
                            let rowid = slab.rowids[row_idx];
                            let row_scale = slab.scales[row_idx];
                            let start = row_idx * dim;
                            let row_vec = &slab.vectors_i8[start..start + dim];
                            for (((qq, target), &is_nonzero), heap) in q_ref
                                .iter()
                                .zip(targets)
                                .zip(query_is_nonzero)
                                .zip(&mut heaps)
                            {
                                if !target.applies_to(kind) {
                                    continue;
                                }
                                let similarity = if is_nonzero && row_scale > 0.0 && qq.scale > 0.0
                                {
                                    let dot = dot_i8(&qq.values, row_vec) as f32;
                                    (dot * qq.scale * row_scale).clamp(-1.0, 1.0)
                                } else {
                                    0.0
                                };
                                retain_top_candidate(
                                    heap,
                                    VectorCandidate { rowid, similarity },
                                    coarse_limit,
                                );
                            }
                        }
                        (heaps, valid_rows, has_code, has_general)
                    }))
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .filter_map(|handle| handle.join().ok())
                .collect::<Vec<_>>()
        })
    } else {
        // Greedy load-balanced assignment of slabs to threads by live row count.
        let mut sorted = slab_indices.clone();
        sorted.sort_by_key(|&idx| Reverse(cache.slabs[idx].live_len()));
        let mut buckets: Vec<Vec<usize>> = (0..max_threads).map(|_| Vec::new()).collect();
        let mut loads = vec![0_usize; max_threads];
        for slab_idx in sorted {
            let best = loads
                .iter()
                .enumerate()
                .min_by_key(|&(_, &load)| load)
                .map_or(0, |(i, _)| i);
            loads[best] += cache.slabs[slab_idx].live_len();
            buckets[best].push(slab_idx);
        }
        buckets.retain(|b| !b.is_empty());

        std::thread::scope(|scope| {
            let handles = buckets
                .iter()
                .map(|bucket| scope.spawn(|| score_chunk(bucket)))
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .filter_map(|handle| handle.join().ok())
                .collect::<Vec<_>>()
        })
    };

    if partials.is_empty() {
        return score_chunk(&slab_indices);
    }

    let mut merged_heaps = targets
        .iter()
        .map(|_| BinaryHeap::with_capacity(coarse_limit.saturating_add(1)))
        .collect::<Vec<BinaryHeap<Reverse<VectorCandidate>>>>();
    let mut valid_rows = 0_usize;
    let mut has_code = false;
    let mut has_general = false;
    for (heaps, count, code, general) in partials {
        valid_rows += count;
        has_code |= code;
        has_general |= general;
        for (merged, partial) in merged_heaps.iter_mut().zip(heaps) {
            for Reverse(candidate) in partial {
                retain_top_candidate(merged, candidate, coarse_limit);
            }
        }
    }
    (merged_heaps, valid_rows, has_code, has_general)
}

fn normalize_vector(mut values: Vec<f32>) -> Vec<f32> {
    let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 0.0 {
        for value in &mut values {
            *value /= norm;
        }
    }
    values
}

fn normalize_vector_slice(values: &[f32]) -> Vec<f32> {
    normalize_vector(values.to_vec())
}

// --- Rank scoring ---

fn reciprocal_rank_score(rank: usize, k: usize) -> f32 {
    1.0 / (k as f32 + rank as f32 + 1.0)
}

// --- Row mapping ---

fn row_to_drawer(row: &rusqlite::Row<'_>) -> std::result::Result<Drawer, rusqlite::Error> {
    row_to_drawer_offset(row, 0)
}

fn blob_ref<'a>(
    row: &'a rusqlite::Row<'_>,
    col: usize,
) -> std::result::Result<&'a [u8], rusqlite::Error> {
    row.get_ref(col)?.as_blob().map_err(|err| {
        rusqlite::Error::FromSqlConversionFailure(col, rusqlite::types::Type::Blob, Box::new(err))
    })
}

fn str_ref<'a>(
    row: &'a rusqlite::Row<'_>,
    col: usize,
) -> std::result::Result<&'a str, rusqlite::Error> {
    row.get_ref(col)?.as_str().map_err(|err| {
        rusqlite::Error::FromSqlConversionFailure(col, rusqlite::types::Type::Text, Box::new(err))
    })
}

fn placeholders(count: usize) -> String {
    if count == 0 {
        return String::new();
    }
    let mut s = String::with_capacity(count * 2 - 1);
    for i in 0..count {
        if i > 0 {
            s.push(',');
        }
        s.push('?');
    }
    s
}

fn row_to_drawer_offset(
    row: &rusqlite::Row<'_>,
    offset: usize,
) -> std::result::Result<Drawer, rusqlite::Error> {
    Ok(Drawer {
        id: row.get(offset)?,
        content: row.get(offset + 1)?,
        retrieval_text: row.get(offset + 2)?,
        metadata: DrawerMetadata {
            content_kind: ContentKind::from_db_str(str_ref(row, offset + 3)?),
            wing: row.get(offset + 4)?,
            room: row.get(offset + 5)?,
            source_file: row.get(offset + 6)?,
            chunk_index: row.get(offset + 7)?,
            added_by: row.get(offset + 8)?,
            filed_at: row.get(offset + 9)?,
        },
    })
}

// --- Utilities ---

fn embedding_input(
    content: &str,
    retrieval_text: Option<&str>,
    source_file: Option<&str>,
    content_kind: ContentKind,
) -> String {
    const MAX_IDENTIFIER_TOKENS: usize = 48;

    let body = retrieval_text.unwrap_or(content);
    if content_kind != ContentKind::Code {
        return body.to_owned();
    }
    let source = source_file.map(compact_source_path).unwrap_or_default();
    let mut seen = HashSet::new();
    let mut identifiers = Vec::new();
    for token in source_file
        .into_iter()
        .chain(std::iter::once(body))
        .flat_map(identifier_tokens)
    {
        if seen.insert(token.clone()) {
            identifiers.push(token);
            if identifiers.len() == MAX_IDENTIFIER_TOKENS {
                break;
            }
        }
    }

    let mut input = String::with_capacity(body.len().saturating_add(384));
    if !source.is_empty() {
        input.push_str("source: ");
        input.push_str(&source);
        input.push('\n');
    }
    if !identifiers.is_empty() {
        input.push_str("identifiers: ");
        input.push_str(&identifiers.join(" "));
        input.push('\n');
    }
    input.push_str(body);
    input
}

fn compact_source_path(source_file: &str) -> String {
    let mut components = source_file
        .split(['/', '\\'])
        .filter(|component| !component.is_empty())
        .rev()
        .take(6)
        .collect::<Vec<_>>();
    components.reverse();
    components.join("/")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QueryViewTarget {
    All,
    Code,
    General,
}

impl QueryViewTarget {
    fn applies_to(self, content_kind: ContentKind) -> bool {
        match self {
            Self::All => true,
            Self::Code => content_kind == ContentKind::Code,
            Self::General => content_kind != ContentKind::Code,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct QueryView {
    text: String,
    target: QueryViewTarget,
    weight: f32,
}

fn query_embedding_views(query: &str) -> Vec<QueryView> {
    let original_tokens = identifier_tokens(query);
    let mut views = vec![QueryView {
        text: query.to_owned(),
        target: QueryViewTarget::All,
        weight: 1.0,
    }];
    if original_tokens.len() < 2 {
        return views;
    }

    let canonical_tokens = canonical_query_tokens(&original_tokens);
    let concepts = semantic_concept_tokens(&original_tokens);
    push_unique_query_view(
        &mut views,
        canonical_tokens.join(" "),
        QueryViewTarget::Code,
        0.65,
    );

    if concepts.len() >= 2 {
        let mut concept_terms = concepts.clone();
        concept_terms.extend(
            concepts
                .windows(2)
                .map(|pair| format!("{}{}", pair[0], pair[1])),
        );
        push_unique_query_view(
            &mut views,
            concept_terms.join(" "),
            QueryViewTarget::Code,
            0.8,
        );
    }

    let general_tokens = general_query_tokens(&original_tokens);
    push_unique_query_view(
        &mut views,
        general_tokens.join(" "),
        QueryViewTarget::General,
        0.8,
    );
    views
}

fn push_unique_query_view(
    views: &mut Vec<QueryView>,
    text: String,
    target: QueryViewTarget,
    weight: f32,
) {
    if !text.trim().is_empty()
        && !views
            .iter()
            .any(|existing| existing.text == text && existing.target == target)
    {
        views.push(QueryView {
            text,
            target,
            weight,
        });
    }
}

fn general_query_tokens(tokens: &[String]) -> Vec<String> {
    tokens
        .iter()
        .filter(|token| !is_recall_scaffold(token))
        .cloned()
        .collect()
}

fn is_recall_scaffold(token: &str) -> bool {
    matches!(
        token,
        "can"
            | "could"
            | "you"
            | "your"
            | "my"
            | "me"
            | "do"
            | "did"
            | "have"
            | "please"
            | "remind"
            | "remember"
            | "previous"
            | "previously"
            | "conversation"
            | "chat"
            | "again"
            | "before"
            | "exactly"
            | "said"
            | "told"
            | "suggest"
            | "suggested"
            | "recommend"
            | "recommended"
            | "tips"
            | "advice"
    )
}

#[derive(Debug)]
struct RankedRowids {
    rowids: Vec<i64>,
    weight: f32,
}

enum FtsEligibility<'a> {
    Cached {
        cache: &'a VectorIndexCache,
        wing_id: Option<u16>,
        room_id: Option<u16>,
        has_code: bool,
        has_general: bool,
    },
    FilteredMap {
        kinds: &'a HashMap<i64, ContentKind>,
        has_code: bool,
        has_general: bool,
    },
    Sql {
        has_code: bool,
        has_general: bool,
    },
}

#[cfg(test)]
fn fts_ranked_candidates(
    conn: &Connection,
    query: &SearchQuery,
    limit: usize,
) -> Result<Vec<RankedRowids>> {
    let has_code = target_has_candidates(conn, query, QueryViewTarget::Code)?;
    let has_general = target_has_candidates(conn, query, QueryViewTarget::General)?;
    fts_ranked_candidates_with_eligibility(
        conn,
        query,
        limit,
        FtsEligibility::Sql {
            has_code,
            has_general,
        },
    )
}

fn fts_ranked_candidates_with_eligibility(
    conn: &Connection,
    query: &SearchQuery,
    limit: usize,
    eligibility: FtsEligibility<'_>,
) -> Result<Vec<RankedRowids>> {
    const METADATA_BATCH_SIZE: usize = 512;

    let fts_exists: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'drawers_fts')",
        [],
        |row| row.get(0),
    )?;
    if !fts_exists {
        return Ok(Vec::new());
    }

    let (has_code_candidates, has_general_candidates) = match &eligibility {
        FtsEligibility::Cached {
            has_code,
            has_general,
            ..
        }
        | FtsEligibility::FilteredMap {
            has_code,
            has_general,
            ..
        }
        | FtsEligibility::Sql {
            has_code,
            has_general,
        } => (*has_code, *has_general),
    };

    // Keep FTS5's optimized rank traversal independent from the metadata
    // lookup. Joining before ordering makes broad prefix queries pathological,
    // while truncating before filtering can hide every result from a small
    // wing. Streaming ranked rowids and filtering them in memory preserves
    // both the lexical order and the filter contract.
    let mut statement = conn.prepare(
        "SELECT rowid
         FROM drawers_fts
         WHERE drawers_fts MATCH ?1
         ORDER BY rank",
    )?;
    let mut ranked_views = Vec::new();
    for view in fts_query_views(&query.query) {
        let target_exists = match view.target {
            QueryViewTarget::All => true,
            QueryViewTarget::Code => has_code_candidates,
            QueryViewTarget::General => has_general_candidates,
        };
        if !target_exists {
            continue;
        }
        let mut rows = statement.query(params![view.text])?;
        let mut rowids = Vec::with_capacity(limit);
        let mut pending = Vec::with_capacity(METADATA_BATCH_SIZE);
        while let Some(row) = rows.next()? {
            let rowid: i64 = row.get(0)?;
            match &eligibility {
                FtsEligibility::Cached {
                    cache,
                    wing_id,
                    room_id,
                    ..
                } => {
                    if let Some(kind_byte) = cache.lookup_kind(rowid, *wing_id, *room_id)
                        && view.target.applies_to(content_kind_from_u8(kind_byte))
                    {
                        rowids.push(rowid);
                        if rowids.len() == limit {
                            break;
                        }
                    }
                }
                FtsEligibility::FilteredMap { kinds, .. } => {
                    if let Some(&kind) = kinds.get(&rowid)
                        && view.target.applies_to(kind)
                    {
                        rowids.push(rowid);
                        if rowids.len() == limit {
                            break;
                        }
                    }
                }
                FtsEligibility::Sql { .. } => {
                    pending.push(rowid);
                    if pending.len() < METADATA_BATCH_SIZE {
                        continue;
                    }
                    append_eligible_fts_rowids(
                        conn,
                        query,
                        view.target,
                        &pending,
                        limit,
                        &mut rowids,
                    )?;
                    pending.clear();
                    if rowids.len() == limit {
                        break;
                    }
                }
            }
        }
        if matches!(eligibility, FtsEligibility::Sql { .. })
            && rowids.len() < limit
            && !pending.is_empty()
        {
            append_eligible_fts_rowids(conn, query, view.target, &pending, limit, &mut rowids)?;
        }
        ranked_views.push(RankedRowids {
            rowids,
            weight: view.weight,
        });
    }
    Ok(ranked_views)
}

#[cfg(test)]
fn target_has_candidates(
    conn: &Connection,
    query: &SearchQuery,
    target: QueryViewTarget,
) -> Result<bool> {
    let kind_condition = match target {
        QueryViewTarget::All => "1 = 1",
        QueryViewTarget::Code => "content_kind = 'code'",
        QueryViewTarget::General => "content_kind != 'code'",
    };
    let (filter_cond, filter_params) = SqliteMemoryStore::search_filter_parts(query, "");
    let metadata_filter = if filter_cond.is_empty() {
        String::new()
    } else {
        format!("{filter_cond} AND ")
    };
    let sql = format!(
        "SELECT EXISTS(SELECT 1 FROM drawers WHERE {metadata_filter}{kind_condition} LIMIT 1)"
    );
    Ok(conn.query_row(&sql, params_from_iter(filter_params), |row| row.get(0))?)
}

fn append_eligible_fts_rowids(
    conn: &Connection,
    query: &SearchQuery,
    target: QueryViewTarget,
    ranked_batch: &[i64],
    limit: usize,
    output: &mut Vec<i64>,
) -> Result<()> {
    let (filter_cond, filter_params) = SqliteMemoryStore::search_filter_parts(query, "");
    let metadata_filter = if filter_cond.is_empty() {
        String::new()
    } else {
        format!(" AND {filter_cond}")
    };
    let mut eligible = HashSet::new();

    for chunk in ranked_batch.chunks(SQL_IN_CHUNK_SIZE) {
        let ph = placeholders(chunk.len());
        let sql = format!(
            "SELECT rowid, content_kind FROM drawers WHERE rowid IN ({ph}){metadata_filter}"
        );
        let mut bind = Vec::with_capacity(chunk.len() + filter_params.len());
        bind.extend(chunk.iter().copied().map(Value::Integer));
        bind.extend(filter_params.iter().cloned());

        let mut statement = conn.prepare(&sql)?;
        let metadata = statement
            .query_map(params_from_iter(bind), |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    ContentKind::from_db_str(str_ref(row, 1)?),
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        for (rowid, kind) in metadata {
            if target.applies_to(kind) {
                eligible.insert(rowid);
            }
        }
    }

    for rowid in ranked_batch {
        if eligible.contains(rowid) {
            output.push(*rowid);
            if output.len() == limit {
                break;
            }
        }
    }
    Ok(())
}

fn fts_query_views(query: &str) -> Vec<QueryView> {
    let tokens = identifier_tokens(query);
    let mut views = Vec::new();
    if !tokens.is_empty() {
        views.push(QueryView {
            text: tokens
                .iter()
                .map(|token| format!("{token}*"))
                .collect::<Vec<_>>()
                .join(" OR "),
            target: QueryViewTarget::All,
            weight: 0.9,
        });
    }

    if tokens.len() < 2 {
        return views;
    }

    let concepts = semantic_concept_tokens(&tokens);
    if concepts.len() >= 2 {
        let mut terms = concepts
            .iter()
            .map(|token| format!("{token}*"))
            .collect::<Vec<_>>();
        for pair in concepts.windows(2) {
            terms.push(format!("{}{}*", pair[0], pair[1]));
            terms.push(format!("\"{} {}\"", pair[0], pair[1]));
        }
        views.push(QueryView {
            text: terms.join(" OR "),
            target: QueryViewTarget::Code,
            weight: 1.2,
        });
    }

    let general_tokens = general_query_tokens(&tokens);
    if general_tokens.len() >= 2 && general_tokens != tokens {
        views.push(QueryView {
            text: general_tokens
                .iter()
                .map(|token| format!("{token}*"))
                .collect::<Vec<_>>()
                .join(" OR "),
            target: QueryViewTarget::General,
            weight: 1.1,
        });
    }
    views
}

fn canonical_query_tokens(tokens: &[String]) -> Vec<String> {
    tokens
        .iter()
        .map(|token| synonym_canonical(token).unwrap_or(token).to_owned())
        .collect()
}

fn semantic_concept_tokens(tokens: &[String]) -> Vec<String> {
    let mut concepts = Vec::new();
    for token in tokens {
        if let Some(canonical) = synonym_canonical(token)
            && !concepts.iter().any(|concept| concept == canonical)
        {
            concepts.push(canonical.to_owned());
        }
    }
    concepts
}

fn synonym_canonical(token: &str) -> Option<&'static str> {
    const GROUPS: &[(&str, &[&str])] = &[
        (
            "handle",
            &["handle", "process", "execute", "dispatch", "perform", "run"],
        ),
        ("player", &["player", "user", "client", "gamer", "account"]),
        (
            "first",
            &["first", "initial", "initially", "earliest", "new"],
        ),
        (
            "join",
            &[
                "join",
                "login",
                "logon",
                "signin",
                "signon",
                "authenticate",
                "authentication",
                "enter",
                "connect",
                "connection",
            ],
        ),
        ("create", &["create", "add", "insert", "build", "make"]),
        ("delete", &["delete", "remove", "erase", "destroy"]),
        ("fetch", &["fetch", "get", "retrieve", "load", "read"]),
        ("update", &["update", "modify", "change", "edit", "write"]),
        ("error", &["error", "failure", "exception", "fault"]),
        (
            "config",
            &["config", "configuration", "settings", "preferences"],
        ),
    ];

    GROUPS
        .iter()
        .find_map(|(canonical, aliases)| aliases.contains(&token).then_some(*canonical))
}

// --- Reranking ---

struct RerankContext {
    code_tokens: Vec<String>,
    variants: Vec<String>,
    variant_is_compound: Vec<bool>,
    core_tokens: Vec<String>,
    core_bigrams: Vec<(String, String)>,
    preference_intent: bool,
    temporal_target: Option<NaiveDate>,
}

impl RerankContext {
    fn new(query: &SearchQuery) -> Self {
        let query_tokens = identifier_tokens(&query.query);
        let mut code_tokens = query_tokens.clone();
        let concepts = semantic_concept_tokens(&code_tokens);
        if concepts.len() >= 2 {
            for concept in &concepts {
                if !code_tokens.contains(concept) {
                    code_tokens.push(concept.clone());
                }
            }
        }
        let mut variants = Vec::new();
        let mut variant_is_compound = Vec::new();
        let mut push_variants = |items: Vec<(String, bool)>| {
            for (variant, is_compound) in items {
                if let Some(pos) = variants.iter().position(|existing| existing == &variant) {
                    variant_is_compound[pos] |= is_compound;
                } else {
                    variants.push(variant);
                    variant_is_compound.push(is_compound);
                }
            }
        };
        push_variants(identifier_variants_with_compound(&query_tokens));
        if concepts.len() >= 2 {
            push_variants(identifier_variants_with_compound(&concepts));
        }
        let core_tokens = general_query_tokens(&query_tokens);
        let core_bigrams = core_tokens
            .windows(2)
            .map(|pair| {
                (
                    format!("{} {}", pair[0], pair[1]),
                    format!("{}-{}", pair[0], pair[1]),
                )
            })
            .collect();
        let preference_intent = has_preference_intent(&query_tokens);
        let temporal_target = temporal_target_date(&query.query, query.as_of.as_deref());

        Self {
            code_tokens,
            variants,
            variant_is_compound,
            core_tokens,
            core_bigrams,
            preference_intent,
            temporal_target,
        }
    }
}

fn rerank_search_hits(hits: &mut [SearchHit], query: &SearchQuery) {
    let context = RerankContext::new(query);

    for hit in hits.iter_mut() {
        hit.relevance = if hit.drawer.metadata.content_kind == ContentKind::Code {
            boosted_code_score(hit, &context)
        } else {
            boosted_general_score(hit, &context)
        };
    }
    normalize_relevance_scores(hits);

    hits.sort_by(|left, right| {
        right
            .relevance
            .partial_cmp(&left.relevance)
            .unwrap_or(Ordering::Equal)
            .then_with(|| right.score.total_cmp(&left.score))
            .then_with(|| left.drawer.id.cmp(&right.drawer.id))
    });
}

fn normalize_relevance_scores(hits: &mut [SearchHit]) {
    let max_score = hits
        .iter()
        .map(|hit| hit.relevance)
        .filter(|score| score.is_finite())
        .fold(0.0_f32, f32::max);

    if max_score <= 0.0 {
        return;
    }

    for hit in hits {
        hit.relevance = (hit.relevance / max_score).clamp(0.0, 1.0);
    }
}

fn boosted_code_score(hit: &SearchHit, context: &RerankContext) -> f32 {
    let mut score = hit.relevance;
    let content = hit.drawer.content.to_ascii_lowercase();
    let source_file_raw = hit
        .drawer
        .metadata
        .source_file
        .as_deref()
        .unwrap_or_default();
    let source_file = source_file_raw.to_ascii_lowercase();
    let file_name_raw = source_file_raw
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(source_file_raw);
    let file_name = source_file
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(source_file.as_str());

    let content_tokens = identifier_tokens(&hit.drawer.content)
        .into_iter()
        .collect::<HashSet<_>>();
    let path_tokens = identifier_tokens(source_file_raw)
        .into_iter()
        .collect::<HashSet<_>>();
    let file_name_tokens = identifier_tokens(file_name_raw)
        .into_iter()
        .collect::<HashSet<_>>();

    if context
        .variants
        .iter()
        .any(|variant| variant_matches(variant, file_name, &file_name_tokens))
    {
        score += 0.9;
    } else if context
        .variants
        .iter()
        .any(|variant| variant_matches(variant, &source_file, &path_tokens))
    {
        score += 0.6;
    }

    if context
        .variants
        .iter()
        .any(|variant| variant_matches(variant, &content, &content_tokens))
    {
        score += 0.45;
    }
    if context
        .variants
        .iter()
        .zip(&context.variant_is_compound)
        .any(|(variant, &is_compound)| is_compound && content.contains(variant))
    {
        score += 0.2;
    }
    let content_matches = context
        .code_tokens
        .iter()
        .filter(|token| content_tokens.contains(*token))
        .count();
    let path_matches = context
        .code_tokens
        .iter()
        .filter(|token| path_tokens.contains(*token))
        .count();
    if !context.code_tokens.is_empty() {
        score += 0.04 * content_matches.min(6) as f32;
        score += 0.05 * path_matches.min(4) as f32;
        if content_matches >= 2 {
            score += 0.1 * (content_matches as f32 / context.code_tokens.len() as f32);
        }
    }

    if source_file.contains("\\generated\\")
        || source_file.contains("/generated/")
        || source_file.contains("\\target\\")
        || source_file.contains("/target/")
    {
        score -= 0.15;
    }

    score
}

fn boosted_general_score(hit: &SearchHit, context: &RerankContext) -> f32 {
    let mut score = hit.relevance;
    let body = hit
        .drawer
        .retrieval_text
        .as_deref()
        .unwrap_or(&hit.drawer.content);
    let body_lower = body.to_ascii_lowercase();
    let body_tokens = identifier_tokens(body).into_iter().collect::<HashSet<_>>();
    let overlap = context
        .core_tokens
        .iter()
        .filter(|token| body_tokens.contains(*token))
        .count();

    if !context.core_tokens.is_empty() {
        score += 0.035 * overlap.min(8) as f32;
        if overlap >= 2 {
            score += 0.12 * (overlap as f32 / context.core_tokens.len() as f32).min(1.0);
        }
    }

    let phrase_match = context
        .core_bigrams
        .iter()
        .any(|(space, hyphen)| body_lower.contains(space) || body_lower.contains(hyphen));
    if phrase_match {
        score += 0.08;
    }

    if matches!(
        hit.drawer.metadata.content_kind,
        ContentKind::Documentation | ContentKind::Prose
    ) {
        let source = hit
            .drawer
            .metadata
            .source_file
            .as_deref()
            .unwrap_or_default();
        let source_tokens = identifier_tokens(source)
            .into_iter()
            .collect::<HashSet<_>>();
        let source_overlap = context
            .core_tokens
            .iter()
            .filter(|token| source_tokens.contains(*token))
            .count();
        score += 0.04 * source_overlap.min(3) as f32;
    }

    if context.preference_intent && overlap > 0 && contains_preference_span(&body_lower) {
        score += 0.18;
    }

    if let (Some(target), Some(filed_at)) = (
        context.temporal_target,
        hit.drawer.metadata.filed_at.as_deref(),
    ) && let Some(candidate_date) = parse_memory_date(filed_at)
    {
        let distance = (candidate_date - target).num_days().unsigned_abs();
        score += match distance {
            0 => 0.45,
            1 => 0.35,
            2..=3 => 0.2,
            4..=7 => 0.1,
            8..=14 => 0.04,
            _ => 0.0,
        };
    }

    score
}

fn parse_memory_date(value: &str) -> Option<NaiveDate> {
    DateTime::<FixedOffset>::parse_from_rfc3339(value)
        .ok()
        .map(|date_time| date_time.date_naive())
        .or_else(|| {
            value
                .split(" (")
                .next()
                .and_then(|date| NaiveDate::parse_from_str(date, "%Y/%m/%d").ok())
        })
        .or_else(|| {
            value
                .get(..10)
                .and_then(|date| NaiveDate::parse_from_str(date, "%Y-%m-%d").ok())
        })
}

fn temporal_target_date(query: &str, as_of: Option<&str>) -> Option<NaiveDate> {
    let reference = parse_memory_date(as_of?)?;
    let tokens = query
        .to_ascii_lowercase()
        .split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|token| !token.is_empty())
        .map(str::to_owned)
        .collect::<Vec<_>>();

    if tokens.iter().any(|token| token == "yesterday") {
        return Some(reference - Duration::days(1));
    }

    if let Some(index) = tokens.iter().position(|token| token == "last")
        && let Some(weekday) = tokens.get(index + 1).and_then(|token| parse_weekday(token))
    {
        let current = reference.weekday().num_days_from_monday() as i64;
        let desired = weekday.num_days_from_monday() as i64;
        let days_back = match (current - desired).rem_euclid(7) {
            0 => 7,
            days => days,
        };
        return Some(reference - Duration::days(days_back));
    }

    for window in tokens.windows(3) {
        if window[2] != "ago" {
            continue;
        }
        let Some(amount) = parse_count(&window[0]) else {
            continue;
        };
        let days = match window[1].trim_end_matches('s') {
            "day" => amount,
            "week" => amount.saturating_mul(7),
            "month" => amount.saturating_mul(30),
            "year" => amount.saturating_mul(365),
            _ => continue,
        };
        return reference.checked_sub_signed(Duration::try_days(days)?);
    }

    None
}

fn parse_count(value: &str) -> Option<i64> {
    value.parse().ok().or_else(|| {
        Some(match value {
            "one" => 1,
            "two" => 2,
            "three" => 3,
            "four" => 4,
            "five" => 5,
            "six" => 6,
            "seven" => 7,
            "eight" => 8,
            "nine" => 9,
            "ten" => 10,
            "eleven" => 11,
            "twelve" => 12,
            _ => return None,
        })
    })
}

fn parse_weekday(value: &str) -> Option<Weekday> {
    match value {
        "monday" => Some(Weekday::Mon),
        "tuesday" => Some(Weekday::Tue),
        "wednesday" => Some(Weekday::Wed),
        "thursday" => Some(Weekday::Thu),
        "friday" => Some(Weekday::Fri),
        "saturday" => Some(Weekday::Sat),
        "sunday" => Some(Weekday::Sun),
        _ => None,
    }
}

fn has_preference_intent(tokens: &[String]) -> bool {
    tokens.iter().any(|token| {
        matches!(
            token.as_str(),
            "prefer"
                | "preferred"
                | "preference"
                | "favorite"
                | "favourite"
                | "recommend"
                | "recommended"
                | "suggest"
                | "suggested"
                | "advice"
                | "tips"
                | "concern"
        )
    })
}

fn contains_preference_span(body: &str) -> bool {
    [
        "i prefer",
        "i'd prefer",
        "i would prefer",
        "i like",
        "i love",
        "i hate",
        "i avoid",
        "i want",
        "i need",
        "my favorite",
        "my favourite",
        "important to me",
        "my concern",
    ]
    .iter()
    .any(|span| body.contains(span))
}

fn identifier_tokens(text: &str) -> Vec<String> {
    let mut normalized = String::new();
    let mut previous_kind = CharacterKind::Boundary;

    for ch in text.chars() {
        let current_kind = CharacterKind::classify(ch);
        if current_kind == CharacterKind::Boundary {
            if !normalized.ends_with(' ') {
                normalized.push(' ');
            }
            previous_kind = CharacterKind::Boundary;
            continue;
        }

        if previous_kind == CharacterKind::Lower && current_kind == CharacterKind::Upper {
            normalized.push(' ');
        }

        normalized.push(ch.to_ascii_lowercase());
        previous_kind = current_kind;
    }

    normalized
        .split_whitespace()
        .filter(|token| token.len() > 1 && !is_stopword(token))
        .map(str::to_owned)
        .collect::<Vec<_>>()
}

fn variant_matches(variant: &str, text: &str, tokens: &HashSet<String>) -> bool {
    if variant.len() < 4 && !variant.chars().any(|ch| matches!(ch, ' ' | '_' | '-')) {
        tokens.contains(variant)
    } else {
        text.contains(variant)
    }
}

fn identifier_variants_with_compound(tokens: &[String]) -> Vec<(String, bool)> {
    if tokens.is_empty() {
        return Vec::new();
    }

    let mut variants: Vec<(String, bool)> = Vec::new();
    let max_width = tokens.len().min(3);
    let min_width = if tokens.len() == 1 { 1 } else { 2 };
    for width in min_width..=max_width {
        for window in tokens.windows(width) {
            for (variant, is_joined) in [
                (window.join(" "), false),
                (window.join("_"), false),
                (window.join("-"), false),
                (window.join(""), width >= 2),
            ] {
                if variant.is_empty() {
                    continue;
                }
                let is_compound = is_joined && variant.len() >= 6;
                if let Some((_, existing_compound)) = variants
                    .iter_mut()
                    .find(|(existing, _)| existing == &variant)
                {
                    *existing_compound |= is_compound;
                } else {
                    variants.push((variant, is_compound));
                }
            }
        }
    }

    variants
}

#[cfg(test)]
fn identifier_variants(tokens: &[String]) -> Vec<String> {
    identifier_variants_with_compound(tokens)
        .into_iter()
        .map(|(variant, _)| variant)
        .collect()
}

fn is_stopword(token: &str) -> bool {
    matches!(
        token,
        "a" | "an"
            | "the"
            | "and"
            | "or"
            | "of"
            | "to"
            | "for"
            | "from"
            | "in"
            | "on"
            | "at"
            | "by"
            | "with"
            | "without"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "this"
            | "that"
            | "these"
            | "those"
            | "very"
            | "how"
            | "what"
            | "when"
            | "where"
            | "why"
            | "who"
            | "which"
            | "let"
            | "mut"
            | "pub"
            | "fn"
            | "impl"
            | "self"
            | "super"
            | "crate"
            | "use"
            | "mod"
            | "async"
            | "await"
            | "return"
            | "match"
            | "if"
            | "else"
            | "while"
            | "loop"
            | "true"
            | "false"
            | "some"
            | "none"
            | "ok"
            | "err"
    )
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum CharacterKind {
    Lower,
    Upper,
    Digit,
    Boundary,
}

impl CharacterKind {
    fn classify(ch: char) -> Self {
        if ch.is_ascii_lowercase() {
            Self::Lower
        } else if ch.is_ascii_uppercase() {
            Self::Upper
        } else if ch.is_ascii_digit() {
            Self::Digit
        } else if ch.is_alphanumeric() {
            Self::Lower
        } else {
            Self::Boundary
        }
    }
}

// --- Test helpers ---

#[cfg(test)]
fn deterministic_embedding(text: &str, dim: usize) -> Vec<f32> {
    let mut values = vec![0.0; dim];
    for token in text
        .split(|ch: char| !ch.is_alphanumeric())
        .filter(|token| !token.is_empty())
    {
        let token = token.to_ascii_lowercase();
        let index = stable_hash(&token) % dim;
        values[index] += 1.0;
    }
    normalize_vector(values)
}

#[cfg(test)]
fn stable_hash(value: &str) -> usize {
    let mut hash = 1_469_598_103_934_665_603_u64;
    for byte in value.bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(1_099_511_628_211);
    }
    hash as usize
}

// --- Tests ---

#[cfg(test)]
mod tests {
    use rusqlite::params;
    use tempfile::tempdir;

    use super::{
        AgentSessionCheckpoint, AgentSessionCommit, AgentSessionStore,
        CURRENT_EMBEDDING_REPRESENTATION, ContentKind, Drawer, DrawerMetadata,
        EMBEDDING_REPRESENTATION_KEY, MemoryStore, QueryViewTarget, RerankContext, SearchHit,
        SearchQuery, SqliteMemoryStore, embedding_input, fts_query_views, fts_ranked_candidates,
        identifier_tokens, identifier_variants, identifier_variants_with_compound,
        query_embedding_views, rerank_search_hits, stored_embedding_model,
        stored_embedding_representation, temporal_target_date,
    };

    fn drawer(id: &str, content: &str, wing: &str, room: &str) -> Drawer {
        Drawer {
            id: id.to_owned(),
            content: content.to_owned(),
            retrieval_text: None,
            metadata: DrawerMetadata {
                content_kind: ContentKind::Code,
                wing: wing.to_owned(),
                room: room.to_owned(),
                source_file: Some(format!("{id}.txt")),
                chunk_index: 0,
                added_by: "test".to_owned(),
                filed_at: Some("2026-04-08T00:00:00".to_owned()),
            },
        }
    }

    #[tokio::test]
    async fn content_kind_round_trips_through_the_store() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());
        let mut conversation = drawer(
            "conversation",
            "User: I prefer compact status updates.",
            "sessions",
            "2026",
        );
        conversation.metadata.content_kind = ContentKind::Conversation;

        store.add_drawer(conversation).await.unwrap();

        let fetched = store.get_drawer("conversation").await.unwrap().unwrap();
        assert_eq!(fetched.metadata.content_kind, ContentKind::Conversation);
        let listed = store.list_drawers(Some("sessions")).await.unwrap();
        assert_eq!(listed[0].metadata.content_kind, ContentKind::Conversation);
        let searched = store
            .search(SearchQuery::new("compact status updates"))
            .await
            .unwrap();
        assert_eq!(
            searched[0].drawer.metadata.content_kind,
            ContentKind::Conversation
        );
    }

    #[tokio::test]
    async fn general_search_ignores_request_scaffolding() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());
        let mut target = drawer(
            "target",
            "I prefer the ceramic espresso grinder for quiet mornings.",
            "sessions",
            "2026",
        );
        target.metadata.content_kind = ContentKind::Conversation;
        let mut distractor = drawer(
            "distractor",
            "Can you remind me about our previous conversation again?",
            "sessions",
            "2026",
        );
        distractor.metadata.content_kind = ContentKind::Conversation;
        store.add_drawers(vec![distractor, target]).await.unwrap();

        let results = store
            .search(SearchQuery::new(
                "Can you remind me which espresso grinder I preferred before?",
            ))
            .await
            .unwrap();

        assert_eq!(results[0].drawer.id, "target");
    }

    #[tokio::test]
    async fn assistant_recall_can_use_retrieval_text_without_changing_content() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());
        let mut target = drawer(
            "target",
            "User asked for workplace posture resources.",
            "sessions",
            "2026",
        );
        target.metadata.content_kind = ContentKind::Conversation;
        target.retrieval_text = Some(
            "user: workplace posture resources\nassistant: recommended the Mayo Clinic posture video"
                .to_owned(),
        );
        let mut distractor = drawer(
            "distractor",
            "User watched a general travel video.",
            "sessions",
            "2026",
        );
        distractor.metadata.content_kind = ContentKind::Conversation;
        store.add_drawers(vec![distractor, target]).await.unwrap();

        let results = store
            .search(SearchQuery::new(
                "Which Mayo Clinic workplace posture video did you recommend?",
            ))
            .await
            .unwrap();

        assert_eq!(results[0].drawer.id, "target");
        assert_eq!(
            results[0].drawer.content,
            "User asked for workplace posture resources."
        );
    }

    #[tokio::test]
    async fn temporal_search_uses_explicit_reference_time() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());
        let mut target = drawer(
            "target",
            "I bought a countertop ice maker for the kitchen.",
            "sessions",
            "2026",
        );
        target.metadata.content_kind = ContentKind::Conversation;
        target.metadata.filed_at = Some("2026-07-05T12:00:00Z".to_owned());
        let mut distractor = drawer(
            "distractor",
            "Which kitchen appliance should I buy next?",
            "sessions",
            "2026",
        );
        distractor.metadata.content_kind = ContentKind::Conversation;
        distractor.metadata.filed_at = Some("2026-07-15T12:00:00Z".to_owned());
        store.add_drawers(vec![distractor, target]).await.unwrap();

        let mut query = SearchQuery::new("What kitchen appliance did I buy 10 days ago?");
        query.as_of = Some("2026-07-15T18:00:00+08:00".to_owned());
        let results = store.search(query).await.unwrap();

        assert_eq!(results[0].drawer.id, "target");
    }

    #[test]
    fn embedding_representation_is_content_aware() {
        let conversation = embedding_input(
            "User: I prefer compact status updates.",
            None,
            Some("sessions/2026/turn.jsonl"),
            ContentKind::Conversation,
        );
        assert_eq!(conversation, "User: I prefer compact status updates.");

        let code = embedding_input(
            "fn process_first_join() {}",
            None,
            Some("crates/emulator/src/first_join.rs"),
            ContentKind::Code,
        );
        assert!(code.contains("source: crates/emulator/src/first_join.rs"));
        assert!(code.contains("identifiers:"));
        assert!(code.ends_with("fn process_first_join() {}"));

        let unknown = embedding_input(
            "A neutral legacy memory.",
            None,
            Some("legacy/source.rs"),
            ContentKind::Unknown,
        );
        assert_eq!(unknown, "A neutral legacy memory.");
    }

    #[tokio::test]
    async fn legacy_schema_migrates_content_kind_to_unknown() {
        let tmp = tempdir().unwrap();
        let conn = rusqlite::Connection::open(tmp.path().join("store.sqlite3")).unwrap();
        conn.execute_batch(
            "CREATE TABLE drawers (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                retrieval_text TEXT,
                wing TEXT NOT NULL,
                room TEXT NOT NULL,
                source_file TEXT,
                chunk_index INTEGER NOT NULL DEFAULT 0,
                added_by TEXT NOT NULL,
                filed_at TEXT,
                embedding BLOB NOT NULL
             );
             CREATE TABLE store_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO drawers (id, content, wing, room, added_by, embedding)
             VALUES ('legacy', 'old memory', 'old', 'notes', 'test', ?1)",
            params![super::vector_to_blob(&vec![0.0; 128])],
        )
        .unwrap();
        drop(conn);

        let store = SqliteMemoryStore::new_for_tests(tmp.path());

        let legacy = store.get_drawer("legacy").await.unwrap().unwrap();
        assert_eq!(legacy.metadata.content_kind, ContentKind::Unknown);
    }

    #[tokio::test]
    async fn legacy_schema_backfills_recognizable_content_kinds() {
        let tmp = tempdir().unwrap();
        let conn = rusqlite::Connection::open(tmp.path().join("store.sqlite3")).unwrap();
        conn.execute_batch(
            "CREATE TABLE drawers (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                retrieval_text TEXT,
                wing TEXT NOT NULL,
                room TEXT NOT NULL,
                source_file TEXT,
                chunk_index INTEGER NOT NULL DEFAULT 0,
                added_by TEXT NOT NULL,
                filed_at TEXT,
                embedding BLOB NOT NULL
             );
             CREATE TABLE store_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);",
        )
        .unwrap();
        let embedding = super::vector_to_blob(&vec![0.0; 128]);
        conn.execute(
            "INSERT INTO drawers (id, content, wing, room, source_file, added_by, embedding)
             VALUES ('code', 'fn main() {}', 'project', 'src', 'src/main.rs', 'test', ?1)",
            params![&embedding],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO drawers (id, content, wing, room, source_file, added_by, embedding)
             VALUES ('chat', 'user and assistant', 'codex-sessions', '2026',
                     '2026/transcript.md', 'test', ?1)",
            params![&embedding],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO drawers (id, content, wing, room, source_file, added_by, embedding)
             VALUES ('chat-code', 'fn main() {}', 'chat-server', 'session-runtime',
                     'src/main.rs', 'test', ?1)",
            params![&embedding],
        )
        .unwrap();
        drop(conn);

        let store = SqliteMemoryStore::new_for_tests(tmp.path());

        assert_eq!(
            store
                .get_drawer("code")
                .await
                .unwrap()
                .unwrap()
                .metadata
                .content_kind,
            ContentKind::Code
        );
        assert_eq!(
            store
                .get_drawer("chat")
                .await
                .unwrap()
                .unwrap()
                .metadata
                .content_kind,
            ContentKind::Conversation
        );
        assert_eq!(
            store
                .get_drawer("chat-code")
                .await
                .unwrap()
                .unwrap()
                .metadata
                .content_kind,
            ContentKind::Code
        );
    }

    #[test]
    fn temporal_counts_outside_chrono_range_are_ignored() {
        assert_eq!(
            temporal_target_date(
                "what happened 9223372036854775807 days ago",
                Some("2026-07-15"),
            ),
            None
        );
        assert_eq!(
            temporal_target_date("a while ago, specifically 10 days ago", Some("2026-07-15"),),
            chrono::NaiveDate::from_ymd_opt(2026, 7, 5)
        );
    }

    #[tokio::test]
    async fn add_get_delete_and_status_work() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());

        store
            .add_drawer(drawer(
                "drawer_1",
                "JWT tokens and authentication",
                "project",
                "backend",
            ))
            .await
            .unwrap();

        let status = store.status().await.unwrap();
        assert_eq!(status.total_drawers, 1);

        let fetched = store.get_drawer("drawer_1").await.unwrap().unwrap();
        assert_eq!(fetched.metadata.room, "backend");

        let deleted = store.delete_drawer("drawer_1").await.unwrap();
        assert!(deleted);
        assert_eq!(store.status().await.unwrap().total_drawers, 0);
    }

    #[tokio::test]
    async fn search_respects_filters() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());

        store
            .add_drawer(drawer(
                "drawer_1",
                "JWT tokens and authentication",
                "project",
                "backend",
            ))
            .await
            .unwrap();
        store
            .add_drawer(drawer(
                "drawer_2",
                "planning sprint roadmap",
                "notes",
                "planning",
            ))
            .await
            .unwrap();

        let mut query = SearchQuery::new("jwt authentication");
        query.limit = 2;
        query.wing = Some("project".to_owned());

        let results = store.search(query).await.unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].drawer.id, "drawer_1");
    }

    #[tokio::test]
    async fn list_drawers_respects_wing_filter() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());

        store
            .add_drawer(drawer("drawer_1", "backend auth", "project", "backend"))
            .await
            .unwrap();
        store
            .add_drawer(drawer("drawer_2", "planning notes", "notes", "planning"))
            .await
            .unwrap();

        let project_drawers = store.list_drawers(Some("project")).await.unwrap();
        assert_eq!(project_drawers.len(), 1);
        assert_eq!(project_drawers[0].id, "drawer_1");
    }

    #[tokio::test]
    async fn add_drawers_batches_and_collects_source_files() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());

        store
            .add_drawers(vec![
                drawer("drawer_1", "backend auth", "project", "backend"),
                drawer("drawer_2", "frontend ui", "project", "frontend"),
            ])
            .await
            .unwrap();

        let status = store.status().await.unwrap();
        assert_eq!(status.total_drawers, 2);

        let source_files = store.source_files().await.unwrap();
        assert_eq!(source_files.len(), 2);
        assert!(source_files.contains("drawer_1.txt"));
        assert!(source_files.contains("drawer_2.txt"));
    }

    #[tokio::test]
    async fn agent_session_commit_upserts_drawers_and_checkpoint_idempotently() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());
        let source_path = "/tmp/session.jsonl";
        let mut session_drawer = drawer(
            "drawer_session_stable",
            "user: first\nassistant: answer",
            "codex-sessions",
            "demo",
        );
        session_drawer.metadata.content_kind = ContentKind::Conversation;
        session_drawer.metadata.source_file = Some(source_path.to_owned());
        let checkpoint = AgentSessionCheckpoint {
            adapter: "codex".to_owned(),
            source_key: "session-1".to_owned(),
            source_path: source_path.to_owned(),
            file_size: 100,
            modified_ns: 200,
            byte_offset: 100,
            fingerprint: "abc".to_owned(),
            parser_version: 1,
            cursor_json: "{}".to_owned(),
            updated_at: "2026-07-15T00:00:00Z".to_owned(),
        };

        store
            .commit_agent_session_sync(AgentSessionCommit {
                checkpoint: checkpoint.clone(),
                drawers: vec![session_drawer.clone()],
                replace_source: true,
            })
            .await
            .unwrap();
        session_drawer.content = "user: first\nassistant: corrected answer".to_owned();
        store
            .commit_agent_session_sync(AgentSessionCommit {
                checkpoint: checkpoint.clone(),
                drawers: vec![session_drawer],
                replace_source: false,
            })
            .await
            .unwrap();

        let drawers = store.list_drawers(Some("codex-sessions")).await.unwrap();
        assert_eq!(drawers.len(), 1);
        assert!(drawers[0].content.contains("corrected answer"));
        assert_eq!(
            store
                .agent_session_checkpoint("codex", "session-1")
                .await
                .unwrap(),
            Some(checkpoint)
        );
    }

    #[tokio::test]
    async fn failed_agent_session_drawer_write_does_not_advance_checkpoint() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());
        store
            .with_conn(|conn| {
                conn.execute_batch(
                    "CREATE TRIGGER fail_agent_session_drawer
                     BEFORE INSERT ON drawers
                     BEGIN
                         SELECT RAISE(ABORT, 'forced drawer failure');
                     END;",
                )?;
                Ok(())
            })
            .unwrap();
        let mut session_drawer = drawer(
            "drawer_session_failure",
            "user: question\nassistant: answer",
            "codex-sessions",
            "demo",
        );
        session_drawer.metadata.content_kind = ContentKind::Conversation;
        session_drawer.metadata.source_file = Some("/tmp/failure.jsonl".to_owned());
        let checkpoint = AgentSessionCheckpoint {
            adapter: "codex".to_owned(),
            source_key: "failure-session".to_owned(),
            source_path: "/tmp/failure.jsonl".to_owned(),
            file_size: 100,
            modified_ns: 200,
            byte_offset: 100,
            fingerprint: "abc".to_owned(),
            parser_version: 1,
            cursor_json: "{}".to_owned(),
            updated_at: "2026-07-15T00:00:00Z".to_owned(),
        };

        assert!(
            store
                .commit_agent_session_sync(AgentSessionCommit {
                    checkpoint,
                    drawers: vec![session_drawer],
                    replace_source: true,
                })
                .await
                .is_err()
        );
        assert!(
            store
                .list_drawers(Some("codex-sessions"))
                .await
                .unwrap()
                .is_empty()
        );
        assert!(
            store
                .agent_session_checkpoint("codex", "failure-session")
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn commit_agent_session_sync_fenced_rejects_expired_and_stolen_leases() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());
        assert!(
            store
                .try_acquire_agent_session_lease("owner-a", 1_000, 2_000)
                .await
                .unwrap()
        );

        let make_commit = |id: &str| AgentSessionCommit {
            checkpoint: AgentSessionCheckpoint {
                adapter: "codex".to_owned(),
                source_key: "fenced-session".to_owned(),
                source_path: "/tmp/fenced.jsonl".to_owned(),
                file_size: 100,
                modified_ns: 200,
                byte_offset: 100,
                fingerprint: "abc".to_owned(),
                parser_version: 1,
                cursor_json: "{}".to_owned(),
                updated_at: "2026-07-15T00:00:00Z".to_owned(),
            },
            drawers: vec![Drawer {
                id: id.to_owned(),
                content: "user: hi\nassistant: fenced".to_owned(),
                retrieval_text: None,
                metadata: DrawerMetadata {
                    content_kind: ContentKind::Conversation,
                    wing: "codex-sessions".to_owned(),
                    room: "test".to_owned(),
                    source_file: Some("/tmp/fenced.jsonl".to_owned()),
                    chunk_index: 0,
                    added_by: "codex".to_owned(),
                    filed_at: Some("2026-07-15T00:00:00Z".to_owned()),
                },
            }],
            replace_source: true,
        };

        // Expired lease must be rejected without mutating drawers or checkpoints.
        let expired = store
            .commit_agent_session_sync_fenced(make_commit("d_expired"), Some("owner-a"), 2_001)
            .await;
        assert!(expired.is_err());
        assert!(
            store
                .list_drawers(Some("codex-sessions"))
                .await
                .unwrap()
                .is_empty()
        );
        assert!(
            store
                .agent_session_checkpoint("codex", "fenced-session")
                .await
                .unwrap()
                .is_none()
        );

        // Peer acquires expired lease; stale owner must still be rejected.
        assert!(
            store
                .try_acquire_agent_session_lease("owner-b", 2_001, 5_000)
                .await
                .unwrap()
        );
        let stolen = store
            .commit_agent_session_sync_fenced(make_commit("d_stale"), Some("owner-a"), 2_500)
            .await;
        assert!(stolen.is_err());
        assert!(
            store
                .list_drawers(Some("codex-sessions"))
                .await
                .unwrap()
                .is_empty()
        );

        // Current valid owner succeeds.
        let written = store
            .commit_agent_session_sync_fenced(make_commit("d_valid"), Some("owner-b"), 2_500)
            .await
            .unwrap();
        assert_eq!(written, 1);
        assert_eq!(
            store
                .list_drawers(Some("codex-sessions"))
                .await
                .unwrap()
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn agent_session_root_initialization_is_scoped_by_adapter_and_path() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());

        assert!(
            !store
                .agent_session_root_initialized("codex", "/tmp/one")
                .await
                .unwrap()
        );
        store
            .mark_agent_session_root_initialized("codex", "/tmp/one")
            .await
            .unwrap();

        assert!(
            store
                .agent_session_root_initialized("codex", "/tmp/one")
                .await
                .unwrap()
        );
        assert!(
            !store
                .agent_session_root_initialized("codex", "/tmp/two")
                .await
                .unwrap()
        );
        assert!(
            !store
                .agent_session_root_initialized("claude", "/tmp/one")
                .await
                .unwrap()
        );
    }

    #[tokio::test]
    async fn agent_session_lease_excludes_other_owners_until_expiry() {
        let tmp = tempdir().unwrap();
        let first = SqliteMemoryStore::new_for_tests(tmp.path());
        let second = SqliteMemoryStore::new_for_tests(tmp.path());

        assert!(
            first
                .try_acquire_agent_session_lease("owner-a", 100, 200)
                .await
                .unwrap()
        );
        assert!(
            !second
                .try_acquire_agent_session_lease("owner-b", 150, 250)
                .await
                .unwrap()
        );
        assert!(
            first
                .renew_agent_session_lease("owner-a", 400)
                .await
                .unwrap()
        );
        assert!(
            !second
                .try_acquire_agent_session_lease("owner-b", 201, 300)
                .await
                .unwrap()
        );
        assert!(
            second
                .try_acquire_agent_session_lease("owner-b", 401, 500)
                .await
                .unwrap()
        );
        first.release_agent_session_lease("owner-a").await.unwrap();
        assert!(
            !first
                .try_acquire_agent_session_lease("owner-a", 250, 350)
                .await
                .unwrap()
        );
        second.release_agent_session_lease("owner-b").await.unwrap();
        assert!(
            first
                .try_acquire_agent_session_lease("owner-a", 250, 350)
                .await
                .unwrap()
        );
    }

    #[tokio::test]
    async fn search_returns_relevant_results() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());

        store
            .add_drawer(drawer(
                "drawer_1",
                "AAAK is the compressed memory dialect used by MemPalace",
                "project",
                "docs",
            ))
            .await
            .unwrap();

        let mut query = SearchQuery::new("aaak compressed memory");
        query.limit = 5;

        let results = store.search(query).await.unwrap();
        assert!(!results.is_empty());
        assert!(results[0].score > 0.0);
    }

    #[tokio::test]
    async fn search_bridges_natural_language_login_to_first_join_code() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());

        store
            .add_drawers(vec![
                drawer(
                    "first_join_handler",
                    "XtRequest::FirstJoin(_) => emulator_client.first_join(FirstJoinRequest { socket_id: pid }).await",
                    "reforged",
                    "crates",
                ),
                drawer(
                    "player_loop",
                    "for player in players { process player game position and stamina updates }",
                    "reforged",
                    "crates",
                ),
                drawer(
                    "login_mapper",
                    "map the user login location and login status into a database model",
                    "reforged",
                    "crates",
                ),
                drawer(
                    "other_wing_first_join",
                    "XtRequest::FirstJoin(_) => process the initial player connection",
                    "other",
                    "crates",
                ),
            ])
            .await
            .unwrap();

        let mut query = SearchQuery::new("process a player's very first game login");
        query.limit = 1;
        query.wing = Some("reforged".to_owned());
        query.room = Some("crates".to_owned());

        let results = store.search(query).await.unwrap();

        assert_eq!(results[0].drawer.id, "first_join_handler");
    }

    #[test]
    fn fts_filter_does_not_lose_small_wing_after_global_matches() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());

        store
            .with_conn(|conn| {
                let transaction = conn.unchecked_transaction()?;
                {
                    let mut insert = transaction.prepare(
                        "INSERT INTO drawers
                         (id, content, wing, room, added_by, embedding)
                         VALUES (?1, 'first join handler', ?2, 'crates', 'test', ?3)",
                    )?;
                    for index in 0..8_200 {
                        insert.execute(params![
                            format!("other_{index}"),
                            "other",
                            vec![0_u8; 4]
                        ])?;
                    }
                    insert.execute(params!["target", "reforged", vec![0_u8; 4]])?;
                }
                transaction.commit()?;

                let target_rowid: i64 =
                    conn.query_row("SELECT rowid FROM drawers WHERE id = 'target'", [], |row| {
                        row.get(0)
                    })?;
                let mut query = SearchQuery::new("first join");
                query.wing = Some("reforged".to_owned());
                let ranked_views = fts_ranked_candidates(conn, &query, 1)?;

                assert!(!ranked_views.is_empty());
                assert!(
                    ranked_views
                        .iter()
                        .all(|ranked| ranked.rowids.as_slice() == [target_rowid])
                );
                Ok(())
            })
            .unwrap();
    }

    #[tokio::test]
    async fn exact_login_query_still_prefers_literal_login_code() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());
        store
            .add_drawers(vec![
                drawer(
                    "first_join_handler",
                    "XtRequest::FirstJoin(_) => emulator_client.first_join(request).await",
                    "reforged",
                    "crates",
                ),
                drawer(
                    "login_mapper",
                    "map the user login location and login status into a database model",
                    "reforged",
                    "crates",
                ),
            ])
            .await
            .unwrap();

        let mut query = SearchQuery::new("login");
        query.limit = 1;
        query.wing = Some("reforged".to_owned());

        let results = store.search(query).await.unwrap();

        assert_eq!(results[0].drawer.id, "login_mapper");
    }

    #[tokio::test]
    async fn search_embeds_retrieval_text_but_returns_verbatim_content() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());
        let mut target = drawer(
            "semantic_code",
            "XtRequest::FirstJoin(_) => dispatch(request)",
            "reforged",
            "crates",
        );
        target.retrieval_text = Some("nebula quasar semantic bridge".to_owned());
        store
            .add_drawers(vec![
                target,
                drawer(
                    "distractor",
                    "update every player position during the game loop",
                    "reforged",
                    "crates",
                ),
            ])
            .await
            .unwrap();

        let results = store
            .search(SearchQuery::new("nebula quasar semantic bridge"))
            .await
            .unwrap();

        assert_eq!(results[0].drawer.id, "semantic_code");
        assert_eq!(
            results[0].drawer.content,
            "XtRequest::FirstJoin(_) => dispatch(request)"
        );
        assert_eq!(
            store
                .get_drawer("semantic_code")
                .await
                .unwrap()
                .unwrap()
                .retrieval_text
                .as_deref(),
            Some("nebula quasar semantic bridge")
        );
    }

    #[tokio::test]
    async fn semantic_search_reports_lancedb_style_normalized_relevance() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());

        store
            .add_drawers(vec![
                drawer(
                    "relevant",
                    "AAAK is the compressed memory dialect used by MemPalace",
                    "project",
                    "docs",
                ),
                drawer(
                    "distractor",
                    "SQLite transaction tuning and WAL checkpoint behavior",
                    "project",
                    "storage",
                ),
            ])
            .await
            .unwrap();

        let results = store
            .search(SearchQuery::new("aaak compressed memory"))
            .await
            .unwrap();

        assert_eq!(results[0].drawer.id, "relevant");
        assert!(
            (results[0].relevance - 1.0).abs() < f32::EPSILON,
            "top semantic result should be normalized to 1.0, got {}",
            results[0].relevance
        );
        assert!(
            results
                .iter()
                .all(|hit| (0.0..=1.0).contains(&hit.relevance))
        );
        assert!(results.iter().all(|hit| (-1.0..=1.0).contains(&hit.score)));
    }

    #[tokio::test]
    async fn semantic_search_does_not_depend_on_fts() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());
        store
            .add_drawers(vec![
                drawer(
                    "semantic_target",
                    "A player entering the world for the first time",
                    "project",
                    "gameplay",
                ),
                drawer(
                    "distractor",
                    "SQLite transaction tuning and WAL checkpoints",
                    "project",
                    "storage",
                ),
            ])
            .await
            .unwrap();
        store
            .with_conn(|conn| {
                conn.execute_batch(
                    "DROP TRIGGER IF EXISTS drawers_ai;
                     DROP TRIGGER IF EXISTS drawers_ad;
                     DROP TABLE drawers_fts;",
                )?;
                Ok(())
            })
            .unwrap();

        let results = store
            .search(SearchQuery::new("a player's initial game login"))
            .await
            .unwrap();

        assert_eq!(results[0].drawer.id, "semantic_target");
        assert!(results[0].score > 0.0);
        assert_eq!(results[0].relevance, 1.0);
    }

    #[tokio::test]
    async fn search_rejects_embeddings_from_a_different_model() {
        let tmp = tempdir().unwrap();
        let original =
            SqliteMemoryStore::new_for_tests_with_model(tmp.path(), "minishlab/potion-base-32M");
        original
            .add_drawer(drawer(
                "drawer_1",
                "AAAK compressed memory",
                "project",
                "docs",
            ))
            .await
            .unwrap();
        drop(original);

        let incompatible = SqliteMemoryStore::new_for_tests_with_model(
            tmp.path(),
            "minishlab/potion-retrieval-32M",
        );
        let error = incompatible
            .search(SearchQuery::new("aaak memory"))
            .await
            .expect_err("mixed-model search must fail instead of returning degraded results");

        let message = error.to_string();
        assert!(message.contains("potion-base-32M"));
        assert!(message.contains("remine"));

        assert_eq!(incompatible.remine_all(None).await.unwrap(), 1);
        let results = incompatible
            .search(SearchQuery::new("aaak memory"))
            .await
            .unwrap();
        assert_eq!(results[0].drawer.id, "drawer_1");
        assert_eq!(
            incompatible.with_conn(stored_embedding_model).unwrap(),
            Some("minishlab/potion-retrieval-32M".to_owned())
        );
    }

    #[tokio::test]
    async fn legacy_embedding_representation_requires_full_remine() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());
        store
            .add_drawer(drawer(
                "legacy_raw",
                "first join handler",
                "reforged",
                "crates",
            ))
            .await
            .unwrap();
        store
            .with_conn(|conn| {
                conn.execute(
                    "DELETE FROM store_metadata WHERE key = ?1",
                    params![EMBEDDING_REPRESENTATION_KEY],
                )?;
                Ok(())
            })
            .unwrap();

        let error = store
            .search(SearchQuery::new("first join"))
            .await
            .expect_err("raw-content vectors must not mix with enriched vectors");
        assert!(error.to_string().contains("full `mempalace-rs remine`"));

        assert_eq!(store.remine_all(None).await.unwrap(), 1);
        assert_eq!(
            store
                .with_conn(stored_embedding_representation)
                .unwrap()
                .as_deref(),
            Some(CURRENT_EMBEDDING_REPRESENTATION)
        );
        assert_eq!(
            store.search(SearchQuery::new("first join")).await.unwrap()[0]
                .drawer
                .id,
            "legacy_raw"
        );
    }

    #[tokio::test]
    async fn metadata_less_legacy_store_requires_full_remine_for_new_default() {
        let tmp = tempdir().unwrap();
        let conn = rusqlite::Connection::open(tmp.path().join("store.sqlite3")).unwrap();
        conn.execute_batch(super::SCHEMA_DDL).unwrap();
        conn.execute(
            "INSERT INTO drawers (id, content, wing, room, added_by, embedding)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            rusqlite::params![
                "legacy_drawer",
                "legacy MiniLM-compatible content",
                "project",
                "docs",
                "test",
                super::vector_to_blob(&vec![0.0; 512]),
            ],
        )
        .unwrap();
        drop(conn);

        let store = SqliteMemoryStore::new(
            tmp.path(),
            tmp.path().join("models"),
            Some("minishlab/potion-code-16M-v2"),
        )
        .unwrap();
        let error = store
            .search(SearchQuery::new("legacy content"))
            .await
            .expect_err("legacy vectors must not be labeled as the new default model");

        let message = error.to_string();
        assert!(message.contains("potion-base-32M"));
        assert!(message.contains("remine"));
    }

    #[tokio::test]
    async fn concurrent_store_search_sees_drawers_written_by_other_connections() {
        let tmp = tempdir().unwrap();
        let writer_a = SqliteMemoryStore::new_for_tests(tmp.path());
        let writer_b = SqliteMemoryStore::new_for_tests(tmp.path());

        writer_a
            .add_drawer(drawer(
                "shared_target",
                "nebula protocol ownership decision",
                "project",
                "decisions",
            ))
            .await
            .unwrap();
        writer_b
            .add_drawer(drawer(
                "local_distractor",
                "frontend button colors and spacing",
                "project",
                "design",
            ))
            .await
            .unwrap();

        let results = writer_b
            .search(SearchQuery::new("nebula protocol ownership"))
            .await
            .unwrap();

        assert_eq!(results[0].drawer.id, "shared_target");
    }

    #[tokio::test]
    async fn production_startup_is_lazy_and_uses_bounded_sqlite_memory() {
        let tmp = tempdir().unwrap();
        let missing_model = tmp.path().join("missing-model");
        let store = SqliteMemoryStore::new(
            tmp.path(),
            tmp.path().join("models"),
            Some(missing_model.to_str().unwrap()),
        )
        .expect("opening the store must not load the embedding model");

        assert_eq!(store.status().await.unwrap().total_drawers, 0);
        assert_eq!(store.embedding_dim(), None);
        store
            .with_conn(|conn| {
                let mmap_size: i64 = conn.query_row("PRAGMA mmap_size", [], |row| row.get(0))?;
                let cache_size: i64 = conn.query_row("PRAGMA cache_size", [], |row| row.get(0))?;
                assert!(mmap_size <= 67_108_864);
                assert_eq!(cache_size, -16_384);
                Ok(())
            })
            .unwrap();

        let error = store
            .search(SearchQuery::new("load the model now"))
            .await
            .expect_err("the first embedding operation should load the missing model");
        assert!(error.to_string().contains("embedding error"));
    }

    #[test]
    fn identifier_helpers_cover_code_style_variants() {
        let tokens = identifier_tokens("FirstJoin");
        assert_eq!(tokens, vec!["first".to_owned(), "join".to_owned()]);

        assert_eq!(
            identifier_tokens("process a player's very first game login"),
            vec!["process", "player", "first", "game", "login"]
        );

        let variants = identifier_variants(&tokens);
        assert!(variants.contains(&"first join".to_owned()));
        assert!(variants.contains(&"first_join".to_owned()));
        assert!(variants.contains(&"firstjoin".to_owned()));
    }

    #[test]
    fn reranker_boosts_exact_identifier_hits() {
        let query = SearchQuery::new("first join");
        let mut hits = vec![
            SearchHit {
                drawer: Drawer {
                    id: "sql".to_owned(),
                    content: "SELECT first_name FROM users JOIN guilds ON true".to_owned(),
                    retrieval_text: None,
                    metadata: DrawerMetadata {
                        content_kind: ContentKind::Code,
                        wing: "reforged".to_owned(),
                        room: "crates".to_owned(),
                        source_file: Some(
                            r"F:\Dev\reforged\crates\infrastructure\src\repositories\postgres\user\read.rs"
                                .to_owned(),
                        ),
                        chunk_index: 0,
                        added_by: "test".to_owned(),
                        filed_at: None,
                    },
                },
                score: 1.0,
                relevance: 1.0,
            },
            SearchHit {
                drawer: Drawer {
                    id: "code".to_owned(),
                    content:
                        "XtRequest::FirstJoin(_) => { let first_join_request = FirstJoinRequest { socket_id: pid }; }"
                            .to_owned(),
                    retrieval_text: None,
                    metadata: DrawerMetadata {
                        content_kind: ContentKind::Code,
                        wing: "reforged".to_owned(),
                        room: "crates".to_owned(),
                        source_file: Some(
                            r"F:\Dev\reforged\crates\socket\src\connection.rs".to_owned(),
                        ),
                        chunk_index: 0,
                        added_by: "test".to_owned(),
                        filed_at: None,
                    },
                },
                score: 0.95,
                relevance: 0.95,
            },
        ];

        rerank_search_hits(&mut hits, &query);
        assert_eq!(hits[0].drawer.id, "code");
    }

    #[test]
    fn reranker_does_not_promote_unrelated_single_concept_code_over_prose() {
        let query = SearchQuery::new("ubicloud workflow CI release build targets");
        let mut hits = vec![
            SearchHit {
                drawer: Drawer {
                    id: "unrelated_code".to_owned(),
                    content:
                        "export async function createWedding(data) { return db.create(data); }"
                            .to_owned(),
                    retrieval_text: None,
                    metadata: DrawerMetadata {
                        content_kind: ContentKind::Code,
                        wing: "app".to_owned(),
                        room: "weddings".to_owned(),
                        source_file: Some("src/api/wedding.create.ts".to_owned()),
                        chunk_index: 0,
                        added_by: "test".to_owned(),
                        filed_at: None,
                    },
                },
                score: 0.72,
                relevance: 0.72,
            },
            SearchHit {
                drawer: Drawer {
                    id: "release_prose".to_owned(),
                    content:
                        "Ubicloud workflow configures CI release build targets for all platforms."
                            .to_owned(),
                    retrieval_text: None,
                    metadata: DrawerMetadata {
                        content_kind: ContentKind::Prose,
                        wing: "mempalace-rs".to_owned(),
                        room: "docs".to_owned(),
                        source_file: Some(".github/workflows/github-release.yml".to_owned()),
                        chunk_index: 0,
                        added_by: "test".to_owned(),
                        filed_at: None,
                    },
                },
                score: 0.70,
                relevance: 0.70,
            },
        ];

        rerank_search_hits(&mut hits, &query);
        assert_eq!(hits[0].drawer.id, "release_prose");

        // Prose drawers also receive source_file overlap (e.g. .yml workflows).
        let mut prose_hits = vec![
            SearchHit {
                drawer: Drawer {
                    id: "generic_path".to_owned(),
                    content: "notes".to_owned(),
                    retrieval_text: None,
                    metadata: DrawerMetadata {
                        content_kind: ContentKind::Prose,
                        wing: "mempalace-rs".to_owned(),
                        room: "docs".to_owned(),
                        source_file: Some("notes/misc.yml".to_owned()),
                        chunk_index: 0,
                        added_by: "test".to_owned(),
                        filed_at: None,
                    },
                },
                score: 0.80,
                relevance: 0.80,
            },
            SearchHit {
                drawer: Drawer {
                    id: "matching_path".to_owned(),
                    content: "notes".to_owned(),
                    retrieval_text: None,
                    metadata: DrawerMetadata {
                        content_kind: ContentKind::Prose,
                        wing: "mempalace-rs".to_owned(),
                        room: "docs".to_owned(),
                        source_file: Some(".github/workflows/github-release.yml".to_owned()),
                        chunk_index: 0,
                        added_by: "test".to_owned(),
                        filed_at: None,
                    },
                },
                score: 0.78,
                relevance: 0.78,
            },
        ];

        rerank_search_hits(
            &mut prose_hits,
            &SearchQuery::new("github release workflow"),
        );
        assert_eq!(prose_hits[0].drawer.id, "matching_path");
    }

    #[test]
    fn single_concept_query_does_not_emit_bare_concept_views_or_compound_variants() {
        let query_text = "ubicloud workflow CI release build targets";
        let emb_views = query_embedding_views(query_text);
        assert!(
            emb_views
                .iter()
                .all(|v| !(v.target == QueryViewTarget::Code && v.text == "create")),
            "unexpected bare concept embedding view: {emb_views:?}"
        );

        let fts_views = fts_query_views(query_text);
        assert!(
            fts_views
                .iter()
                .all(|v| !(v.target == QueryViewTarget::Code && v.text == "create*")),
            "unexpected bare concept FTS view: {fts_views:?}"
        );

        let context = RerankContext::new(&SearchQuery::new(query_text));
        assert!(
            !context.code_tokens.iter().any(|t| t == "create"),
            "unexpected bare concept in code_tokens: {:?}",
            context.code_tokens
        );
        assert!(
            !context.variants.iter().any(|v| v == "create"),
            "unexpected bare concept variant: {:?}",
            context.variants
        );
        assert!(
            context
                .variants
                .iter()
                .zip(&context.variant_is_compound)
                .all(|(variant, &is_compound)| {
                    if variant.contains([' ', '_', '-']) {
                        !is_compound
                    } else {
                        is_compound
                            == (variant.len() >= 6
                                && !identifier_tokens(query_text).contains(variant))
                    }
                }),
            "unexpected compound flags: {:?}",
            context
                .variants
                .iter()
                .zip(&context.variant_is_compound)
                .collect::<Vec<_>>()
        );

        let single_player = identifier_variants_with_compound(&["player".to_owned()]);
        assert_eq!(single_player, vec![("player".to_owned(), false)]);

        let single_create_ctx = RerankContext::new(&SearchQuery::new("create"));
        assert_eq!(single_create_ctx.variants, vec!["create".to_owned()]);
        assert_eq!(single_create_ctx.variant_is_compound, vec![false]);

        let single_player_fts = fts_query_views("player");
        assert!(
            single_player_fts
                .iter()
                .all(|v| v.target != QueryViewTarget::Code)
        );
        let single_player_emb = query_embedding_views("player");
        assert!(
            single_player_emb
                .iter()
                .all(|v| v.target != QueryViewTarget::Code)
        );

        // Two-concept queries still emit the compound concept view and compound flag.
        let two_concepts =
            identifier_variants_with_compound(&["first".to_owned(), "join".to_owned()]);
        assert!(two_concepts.contains(&("firstjoin".to_owned(), true)));
        assert!(two_concepts.contains(&("first_join".to_owned(), false)));
        let two_concept_emb = query_embedding_views("first player login");
        assert!(
            two_concept_emb
                .iter()
                .any(|v| v.target == QueryViewTarget::Code && v.text.contains("playerjoin"))
        );
        let two_concept_fts = fts_query_views("first player login");
        assert!(
            two_concept_fts
                .iter()
                .any(|v| v.target == QueryViewTarget::Code && v.text.contains("playerjoin*"))
        );
    }

    #[test]
    fn short_single_token_query_does_not_substring_match_unrelated_code_identifiers() {
        let query = SearchQuery::new("ci");
        let mut hits = vec![
            SearchHit {
                drawer: Drawer {
                    id: "decision".to_owned(),
                    content: "fn decide() { let special = true; }".to_owned(),
                    retrieval_text: None,
                    metadata: DrawerMetadata {
                        content_kind: ContentKind::Code,
                        wing: "app".to_owned(),
                        room: "src".to_owned(),
                        source_file: Some("src/decision.rs".to_owned()),
                        chunk_index: 0,
                        added_by: "test".to_owned(),
                        filed_at: None,
                    },
                },
                score: 0.80,
                relevance: 0.80,
            },
            SearchHit {
                drawer: Drawer {
                    id: "ci_file".to_owned(),
                    content: "fn check_pipeline() { let ok = true; }".to_owned(),
                    retrieval_text: None,
                    metadata: DrawerMetadata {
                        content_kind: ContentKind::Code,
                        wing: "app".to_owned(),
                        room: "src".to_owned(),
                        source_file: Some("src/ci.rs".to_owned()),
                        chunk_index: 0,
                        added_by: "test".to_owned(),
                        filed_at: None,
                    },
                },
                score: 0.75,
                relevance: 0.75,
            },
        ];

        rerank_search_hits(&mut hits, &query);
        assert_eq!(hits[0].drawer.id, "ci_file");

        // Also verify short token substring in content does not trigger the +0.45 boost.
        let mut content_hits = vec![
            SearchHit {
                drawer: Drawer {
                    id: "special_only".to_owned(),
                    content: "let special_flag = 1;".to_owned(),
                    retrieval_text: None,
                    metadata: DrawerMetadata {
                        content_kind: ContentKind::Code,
                        wing: "app".to_owned(),
                        room: "src".to_owned(),
                        source_file: Some("src/flags.rs".to_owned()),
                        chunk_index: 0,
                        added_by: "test".to_owned(),
                        filed_at: None,
                    },
                },
                score: 0.80,
                relevance: 0.80,
            },
            SearchHit {
                drawer: Drawer {
                    id: "ci_token".to_owned(),
                    content: "let ci_enabled = 1;".to_owned(),
                    retrieval_text: None,
                    metadata: DrawerMetadata {
                        content_kind: ContentKind::Code,
                        wing: "app".to_owned(),
                        room: "src".to_owned(),
                        source_file: Some("src/pipeline.rs".to_owned()),
                        chunk_index: 0,
                        added_by: "test".to_owned(),
                        filed_at: None,
                    },
                },
                score: 0.75,
                relevance: 0.75,
            },
        ];

        rerank_search_hits(&mut content_hits, &query);
        assert_eq!(content_hits[0].drawer.id, "ci_token");

        // CamelCase filenames preserve word boundaries when matching short tokens.
        let mut camel_hits = vec![
            SearchHit {
                drawer: Drawer {
                    id: "decision_camel".to_owned(),
                    content: "fn decide() {}".to_owned(),
                    retrieval_text: None,
                    metadata: DrawerMetadata {
                        content_kind: ContentKind::Code,
                        wing: "app".to_owned(),
                        room: "src".to_owned(),
                        source_file: Some("src/DecisionMaker.rs".to_owned()),
                        chunk_index: 0,
                        added_by: "test".to_owned(),
                        filed_at: None,
                    },
                },
                score: 0.80,
                relevance: 0.80,
            },
            SearchHit {
                drawer: Drawer {
                    id: "ci_camel".to_owned(),
                    content: "fn run() {}".to_owned(),
                    retrieval_text: None,
                    metadata: DrawerMetadata {
                        content_kind: ContentKind::Code,
                        wing: "app".to_owned(),
                        room: "src".to_owned(),
                        source_file: Some("src/CiWorkflow.rs".to_owned()),
                        chunk_index: 0,
                        added_by: "test".to_owned(),
                        filed_at: None,
                    },
                },
                score: 0.75,
                relevance: 0.75,
            },
        ];

        rerank_search_hits(&mut camel_hits, &query);
        assert_eq!(camel_hits[0].drawer.id, "ci_camel");
    }

    #[tokio::test]
    async fn mixed_dimension_search_health_and_surgical_remine() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());
        store
            .add_drawers(vec![
                drawer(
                    "valid_target",
                    "quantum lattice encryption protocol",
                    "crypto",
                    "specs",
                ),
                drawer("valid_other", "baking sourdough bread", "kitchen", "notes"),
            ])
            .await
            .unwrap();

        // Inject a mismatched-dimension drawer (256 dims instead of 512).
        store
            .with_conn(|conn| {
                conn.execute(
                    "INSERT INTO drawers (id, content, content_kind, wing, room, added_by, embedding)
                     VALUES ('wrong_dim', 'quantum lattice outdated vector', 'code', 'crypto', 'specs', 'test', ?1)",
                    params![super::vector_to_blob(&vec![0.1_f32; 256])],
                )?;
                Ok(())
            })
            .unwrap();

        let health = store.health().await.unwrap();
        assert_eq!(health.embedding_dim, Some(512));
        assert_eq!(health.mismatched_embedding_rows, 1);

        // Search must survive and return the valid match without panicking.
        let results = store
            .search(SearchQuery::new("quantum lattice encryption"))
            .await
            .unwrap();
        assert!(!results.is_empty());
        assert_eq!(results[0].drawer.id, "valid_target");
        assert!(results.iter().all(|h| h.drawer.id != "wrong_dim"));

        // Surgical remine fixes only the mismatched row.
        assert_eq!(store.remine_mismatched(None).await.unwrap(), 1);
        let health_after = store.health().await.unwrap();
        assert_eq!(health_after.mismatched_embedding_rows, 0);

        // Now searching finds both drawers with no error.
        let results_after = store
            .search(SearchQuery::new("quantum lattice"))
            .await
            .unwrap();
        assert!(results_after.iter().any(|h| h.drawer.id == "wrong_dim"));
    }

    #[tokio::test]
    async fn all_mismatched_embeddings_return_error() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());
        store
            .add_drawer(drawer(
                "only_drawer",
                "distributed consensus protocol",
                "sys",
                "notes",
            ))
            .await
            .unwrap();
        store
            .with_conn(|conn| {
                conn.execute(
                    "UPDATE drawers SET embedding = ?1",
                    params![super::vector_to_blob(&vec![0.1_f32; 128])],
                )?;
                Ok(())
            })
            .unwrap();

        let err = store
            .search(SearchQuery::new("distributed consensus"))
            .await
            .expect_err("all mismatched embeddings must fail");
        assert!(err.to_string().contains("remine"));
    }

    #[tokio::test]
    async fn health_detects_majority_mismatch_when_dimension_unknown() {
        let tmp = tempdir().unwrap();
        let missing_model = tmp.path().join("missing-model");
        let conn = rusqlite::Connection::open(tmp.path().join("store.sqlite3")).unwrap();
        conn.execute_batch(super::SCHEMA_DDL).unwrap();
        for i in 0..3 {
            conn.execute(
                "INSERT INTO drawers (id, content, wing, room, added_by, embedding)
                 VALUES (?1, 'ok', 'w', 'r', 't', ?2)",
                params![format!("ok_{i}"), super::vector_to_blob(&vec![0.0_f32; 64])],
            )
            .unwrap();
        }
        conn.execute(
            "INSERT INTO drawers (id, content, wing, room, added_by, embedding)
             VALUES ('bad_0', 'bad', 'w', 'r', 't', ?1)",
            params![super::vector_to_blob(&[0.0_f32; 32])],
        )
        .unwrap();
        drop(conn);

        let store = SqliteMemoryStore::new(
            tmp.path(),
            tmp.path().join("models"),
            Some(missing_model.to_str().unwrap()),
        )
        .unwrap();
        // Force unknown embedding dimension to exercise the majority fallback.
        if let super::EmbeddingBackend::Model2Vec { dimension, .. } = store.embedder.as_ref() {
            dimension.store(0, std::sync::atomic::Ordering::Relaxed);
        }

        let health = store.health().await.unwrap();
        assert_eq!(health.embedding_dim, None);
        assert_eq!(health.mismatched_embedding_rows, 1);
    }

    #[tokio::test]
    async fn concurrent_remine_all_calls_do_not_collide() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());
        let batch = (0..100)
            .map(|i| {
                drawer(
                    &format!("d_{i}"),
                    &format!("concurrent remine payload item {i}"),
                    "perf",
                    "batch",
                )
            })
            .collect::<Vec<_>>();
        store.add_drawers(batch).await.unwrap();

        let store_a = store.clone();
        let store_b = store.clone();
        let (res_a, res_b) = tokio::join!(
            tokio::spawn(async move { store_a.remine_all(None).await }),
            tokio::spawn(async move { store_b.remine_all(None).await }),
        );
        assert_eq!(res_a.unwrap().unwrap(), 100);
        assert_eq!(res_b.unwrap().unwrap(), 100);
    }

    #[tokio::test]
    async fn warm_vector_cache_coherence_across_local_and_external_writes() {
        let tmp = tempdir().unwrap();
        let store_a = SqliteMemoryStore::new_for_tests(tmp.path()).with_vector_cache(true);
        let store_b = SqliteMemoryStore::new_for_tests(tmp.path());

        store_a
            .add_drawer(drawer("initial", "alpha rocket engine", "aero", "prop"))
            .await
            .unwrap();
        let hits = store_a
            .search(SearchQuery::new("alpha rocket"))
            .await
            .unwrap();
        assert_eq!(hits[0].drawer.id, "initial");
        let h1 = store_a.health().await.unwrap();
        assert!(h1.vector_cache_enabled);
        assert_eq!(h1.vector_cache_rows, 1);
        {
            let guard = store_a.vector_cache.read().unwrap();
            let cache = guard.as_ref().unwrap();
            assert_eq!(cache.wings.len(), 1);
            assert_eq!(cache.rooms.len(), 1);
        }

        // Local write invalidates cache via write_epoch.
        store_a
            .add_drawer(drawer("local_new", "beta ion thruster", "aero", "ion"))
            .await
            .unwrap();
        let hits = store_a
            .search(SearchQuery::new("beta ion thruster"))
            .await
            .unwrap();
        assert_eq!(hits[0].drawer.id, "local_new");
        assert_eq!(store_a.health().await.unwrap().vector_cache_rows, 2);

        // External connection write invalidates cache via PRAGMA data_version.
        store_b
            .add_drawer(drawer("external_new", "gamma warp coil", "sci", "ft"))
            .await
            .unwrap();
        let hits = store_a
            .search(SearchQuery::new("gamma warp coil"))
            .await
            .unwrap();
        assert_eq!(hits[0].drawer.id, "external_new");
        assert_eq!(store_a.health().await.unwrap().vector_cache_rows, 3);

        // Missing wing/room filter returns empty immediately without error.
        let mut missing = SearchQuery::new("gamma warp coil");
        missing.wing = Some("does_not_exist".to_owned());
        assert!(store_a.search(missing).await.unwrap().is_empty());

        // Local delete invalidates cache via write_epoch.
        assert!(store_a.delete_drawer("external_new").await.unwrap());
        let hits = store_a
            .search(SearchQuery::new("gamma warp coil"))
            .await
            .unwrap();
        assert!(hits.iter().all(|h| h.drawer.id != "external_new"));
        assert_eq!(store_a.health().await.unwrap().vector_cache_rows, 2);
    }

    #[tokio::test]
    async fn warm_vector_cache_matches_streaming_scan_including_parallel_path() {
        let tmp = tempdir().unwrap();
        let streaming =
            SqliteMemoryStore::new_for_tests_with_dim(tmp.path(), super::DEFAULT_MODEL_REPO, 16)
                .with_vector_cache(false);
        let cached =
            SqliteMemoryStore::new_for_tests_with_dim(tmp.path(), super::DEFAULT_MODEL_REPO, 16)
                .with_vector_cache(true);

        // Seed >= PARALLEL_CACHE_THRESHOLD rows directly for speed.
        let total = super::PARALLEL_CACHE_THRESHOLD + 64;
        streaming
            .with_conn(|conn| {
                let tx = conn.unchecked_transaction()?;
                {
                    let mut stmt = tx.prepare(
                        "INSERT INTO drawers (id, content, content_kind, wing, room, added_by, embedding)
                         VALUES (?1, ?2, ?3, ?4, ?5, 'test', ?6)",
                    )?;
                    for i in 0..total {
                        let content = if i == 123 {
                            "hyperion beacon calibration routine".to_owned()
                        } else if i == 3500 {
                            "hyperion signal relay architecture".to_owned()
                        } else {
                            format!("ordinary archive record number {i}")
                        };
                        let kind = if i % 2 == 0 { "code" } else { "documentation" };
                        let wing = if i % 3 == 0 { "alpha" } else { "beta" };
                        let room = if i % 5 == 0 { "core" } else { "misc" };
                        let vec = super::deterministic_embedding(&content, 16);
                        stmt.execute(params![
                            format!("row_{i:04}"),
                            content,
                            kind,
                            wing,
                            room,
                            super::vector_to_blob(&vec),
                        ])?;
                    }
                }
                tx.commit()?;
                Ok(())
            })
            .unwrap();

        let mut query = SearchQuery::new("hyperion beacon calibration");
        query.limit = 10;
        let s_hits = streaming.search(query.clone()).await.unwrap();
        let c_hits = cached.search(query.clone()).await.unwrap();
        assert_eq!(s_hits.len(), c_hits.len());
        // Distinct target hits must match exactly in rank and score.
        assert_eq!(s_hits[0].drawer.id, "row_0123");
        assert_eq!(c_hits[0].drawer.id, "row_0123");
        assert!((s_hits[0].score - c_hits[0].score).abs() < 1e-5);
        assert!((s_hits[0].relevance - c_hits[0].relevance).abs() < 1e-5);
        // Remaining hits may tie within 1 ULP in dim=16 deterministic hashes; verify scores
        // agree within float tolerance and the same relevance/score envelope holds.
        for (idx, (s, c)) in s_hits.iter().zip(&c_hits).enumerate() {
            assert!(
                (s.score - c.score).abs() < 1e-5,
                "rank {idx}: score mismatch: {} ({}) vs {} ({})",
                s.drawer.id,
                s.score,
                c.drawer.id,
                c.score
            );
            assert!(
                (s.relevance - c.relevance).abs() < 1e-2,
                "rank {idx}: relevance mismatch: {} ({}) vs {} ({})",
                s.drawer.id,
                s.relevance,
                c.drawer.id,
                c.relevance
            );
        }

        query.wing = Some("alpha".to_owned());
        let s_filtered = streaming.search(query.clone()).await.unwrap();
        let c_filtered = cached.search(query).await.unwrap();
        assert_eq!(s_filtered.len(), c_filtered.len());
        assert_eq!(s_filtered[0].drawer.id, "row_0123");
        assert_eq!(c_filtered[0].drawer.id, "row_0123");
        for (idx, (s, c)) in s_filtered.iter().zip(&c_filtered).enumerate() {
            assert!(
                (s.score - c.score).abs() < 1e-5,
                "filtered rank {idx}: score mismatch: {} ({}) vs {} ({})",
                s.drawer.id,
                s.score,
                c.drawer.id,
                c.score
            );
        }
    }

    #[test]
    fn multiview_blob_scorer_matches_dot_product_across_dimensions() {
        for dim in [1, 3, 4, 5, 16, 17, 64, 512] {
            let raw = (0..dim)
                .map(|i| ((i * 37 + 13) % 97) as f32 / 97.0 - 0.5)
                .collect::<Vec<_>>();
            let blob = super::vector_to_blob(&raw);
            let norm_doc = super::normalize_vector(raw);
            let q0 = super::normalize_vector(
                (0..dim)
                    .map(|i| ((i * 19 + 5) % 89) as f32 / 89.0 - 0.5)
                    .collect(),
            );
            let q1 = super::normalize_vector(
                (0..dim)
                    .map(|i| ((i * 29 + 7) % 83) as f32 / 83.0 - 0.5)
                    .collect(),
            );
            let queries = vec![q0.clone(), q1.clone()];
            let active = [true, true];
            let mut out = [0.0_f32; 2];
            super::score_blob_multiview(&blob, &queries, &active, &mut out);

            let exp0 = super::dot_product(&q0, &norm_doc).clamp(-1.0, 1.0);
            let exp1 = super::dot_product(&q1, &norm_doc).clamp(-1.0, 1.0);
            assert!(
                (out[0] - exp0).abs() < 1e-5,
                "dim {dim} view 0: {} vs {exp0}",
                out[0]
            );
            assert!(
                (out[1] - exp1).abs() < 1e-5,
                "dim {dim} view 1: {} vs {exp1}",
                out[1]
            );

            let single = super::cosine_similarity_blob_opt(&q0, true, &blob).unwrap();
            assert!(
                (single - exp0).abs() < 1e-5,
                "dim {dim} single: {single} vs {exp0}"
            );
        }
    }

    #[tokio::test]
    async fn search_handles_special_sql_characters_in_filters() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());
        let special_wing = "o'brien's % wing; DROP TABLE drawers;--";
        let special_room = "room'%;--";
        store
            .add_drawers(vec![
                drawer(
                    "special",
                    "special filter needle",
                    special_wing,
                    special_room,
                ),
                drawer("other", "special filter needle", "normal", "room"),
            ])
            .await
            .unwrap();

        let mut query = SearchQuery::new("special filter needle");
        query.wing = Some(special_wing.to_owned());
        query.room = Some(special_room.to_owned());
        let results = store.search(query).await.unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].drawer.id, "special");
        assert_eq!(store.status().await.unwrap().total_drawers, 2);
    }

    #[tokio::test]
    async fn room_graph_summaries_and_diary_drawers_work() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path());

        let mut d1 = drawer("d1", "entry 1", "w1", "diary");
        d1.metadata.filed_at = Some("2026-01-01T10:00:00Z".to_owned());
        let mut d2 = drawer("d2", "entry 2", "w1", "diary");
        d2.metadata.filed_at = Some("2026-03-15T12:00:00Z".to_owned());
        let mut d3 = drawer("d3", "entry 3", "w1", "diary");
        d3.metadata.filed_at = Some("2026-02-10T08:00:00Z".to_owned());
        let mut general = drawer("g1", "general note", "w1", "general");
        general.metadata.filed_at = Some("2026-04-01T00:00:00Z".to_owned());
        let mut empty = drawer("e1", "empty room", "w1", "");
        empty.metadata.filed_at = Some("2026-04-01T00:00:00Z".to_owned());
        let mut w2_notes = drawer("n1", "notes", "w2", "notes");
        w2_notes.metadata.filed_at = Some("2026-05-09T09:00:00Z".to_owned());
        store
            .add_drawers(vec![d1, d2, d3, general, empty, w2_notes])
            .await
            .unwrap();

        let summaries = store.room_graph_summaries().await.unwrap();
        assert_eq!(summaries.len(), 2);
        assert_eq!(summaries[0].room, "diary");
        assert_eq!(summaries[0].wing, "w1");
        assert_eq!(summaries[0].count, 3);
        assert_eq!(summaries[0].latest_date.as_deref(), Some("2026-03-15"));
        assert_eq!(summaries[1].room, "notes");
        assert_eq!(summaries[1].wing, "w2");
        assert_eq!(summaries[1].count, 1);
        assert_eq!(summaries[1].latest_date.as_deref(), Some("2026-05-09"));

        let (top2, total) = store.diary_drawers("w1", 2).await.unwrap();
        assert_eq!(total, 3);
        assert_eq!(top2.len(), 2);
        assert_eq!(top2[0].id, "d2");
        assert_eq!(top2[1].id, "d3");

        let (zero, total_zero) = store.diary_drawers("w1", 0).await.unwrap();
        assert_eq!(total_zero, 3);
        assert!(zero.is_empty());
    }

    #[test]
    fn sq8_simd_matches_scalar_across_edge_dimensions() {
        for dim in [1, 7, 15, 16, 31, 32, 256, 512, 513] {
            let a = (0..dim)
                .map(|i| (((i * 37 + 13) % 255) - 127) as i8)
                .collect::<Vec<_>>();
            let b = (0..dim)
                .map(|i| (((i * 53 + 29) % 255) - 127) as i8)
                .collect::<Vec<_>>();
            let expected = super::dot_i8_scalar(&a, &b);
            let actual = super::dot_i8(&a, &b);
            assert_eq!(actual, expected, "dim {dim}: dot_i8 mismatch");
        }
        // Extreme values (-127 * -127 and 127 * -127) must match bit-for-bit without overflow.
        let pos = vec![127_i8; 256];
        let neg = vec![-127_i8; 256];
        assert_eq!(super::dot_i8(&pos, &pos), super::dot_i8_scalar(&pos, &pos));
        assert_eq!(super::dot_i8(&pos, &neg), super::dot_i8_scalar(&pos, &neg));
        assert_eq!(super::dot_i8(&neg, &neg), super::dot_i8_scalar(&neg, &neg));
    }

    #[tokio::test]
    async fn incremental_mutation_sync_updates_sq8_cache_in_place() {
        let tmp = tempdir().unwrap();
        let store_a = SqliteMemoryStore::new_for_tests(tmp.path()).with_vector_cache(true);
        let store_b = SqliteMemoryStore::new_for_tests(tmp.path());

        store_a
            .add_drawers(vec![
                drawer("d1", "quantum flux capacitor", "sci", "physics"),
                drawer("d2", "rust async tokio executor", "code", "runtime"),
            ])
            .await
            .unwrap();

        let hits = store_a
            .search(SearchQuery::new("quantum flux"))
            .await
            .unwrap();
        assert_eq!(hits[0].drawer.id, "d1");
        let seq_after_init = store_a
            .vector_cache
            .read()
            .unwrap()
            .as_ref()
            .unwrap()
            .last_mutation_seq;
        assert!(seq_after_init >= 2);

        // External insert via store_b should apply incrementally without resetting last_mutation_seq.
        store_b
            .add_drawer(drawer("d3", "orbital reentry shield", "aero", "thermal"))
            .await
            .unwrap();
        let hits = store_a
            .search(SearchQuery::new("orbital reentry shield"))
            .await
            .unwrap();
        assert_eq!(hits[0].drawer.id, "d3");
        {
            let guard = store_a.vector_cache.read().unwrap();
            let cache = guard.as_ref().unwrap();
            assert_eq!(cache.live_rows, 3);
            assert_eq!(cache.last_mutation_seq, seq_after_init + 1);
            assert!(
                super::VectorIndexCache::estimate_bytes(1_000_000, 256).unwrap()
                    <= 256 * 1024 * 1024 + 16 * 1024 * 1024
            );
        }

        // In-place move to a new wing/room updates slab membership cleanly.
        store_b
            .with_conn(|conn| {
                conn.execute(
                    "UPDATE drawers SET wing = 'mission', room = 'entry' WHERE id = 'd3'",
                    [],
                )?;
                Ok(())
            })
            .unwrap();
        let mut q = SearchQuery::new("orbital reentry shield");
        q.wing = Some("mission".to_owned());
        q.room = Some("entry".to_owned());
        let moved = store_a.search(q).await.unwrap();
        assert_eq!(moved.len(), 1);
        assert_eq!(moved[0].drawer.id, "d3");

        // Old wing should no longer match d3.
        let mut q_old = SearchQuery::new("orbital reentry shield");
        q_old.wing = Some("aero".to_owned());
        assert!(store_a.search(q_old).await.unwrap().is_empty());

        // Delete removes d3 logically via tombstone.
        assert!(store_a.delete_drawer("d3").await.unwrap());
        let hits = store_a
            .search(SearchQuery::new("orbital reentry shield"))
            .await
            .unwrap();
        assert!(hits.iter().all(|h| h.drawer.id != "d3"));
        assert_eq!(store_a.health().await.unwrap().vector_cache_rows, 2);
    }

    #[tokio::test]
    async fn concurrent_wal_readers_operate_alongside_writer() {
        let tmp = tempdir().unwrap();
        let store = SqliteMemoryStore::new_for_tests(tmp.path()).with_vector_cache(true);
        store
            .add_drawer(drawer("seed", "wal reader pool seed", "sys", "db"))
            .await
            .unwrap();

        let writer = store.clone();
        let reader_a = store.clone();
        let reader_b = store.clone();
        let write_task = tokio::spawn(async move {
            for i in 0..20 {
                writer
                    .add_drawer(drawer(
                        &format!("w_{i}"),
                        &format!("writer payload {i}"),
                        "sys",
                        "db",
                    ))
                    .await
                    .unwrap();
            }
        });
        let read_a = tokio::spawn(async move {
            for _ in 0..20 {
                let status = reader_a.status().await.unwrap();
                assert!(status.total_drawers >= 1);
                let health = reader_a.health().await.unwrap();
                assert_eq!(health.mismatched_embedding_rows, 0);
            }
        });
        let read_b = tokio::spawn(async move {
            for _ in 0..10 {
                let hits = reader_b
                    .search(SearchQuery::new("wal reader pool"))
                    .await
                    .unwrap();
                assert!(!hits.is_empty());
            }
        });
        let (w, a, b) = tokio::join!(write_task, read_a, read_b);
        w.unwrap();
        a.unwrap();
        b.unwrap();
        assert_eq!(store.status().await.unwrap().total_drawers, 21);
    }

    #[test]
    #[ignore = "synthetic 1M-row SQ8 benchmark; run with --release -- --ignored --nocapture"]
    fn bench_1m_sq8_stage1_scan() {
        let dim = 256_usize;
        let slabs_count = 16_usize;
        let per_slab = 62_500_usize; // 1,000,000 total rows
        let total = slabs_count * per_slab;
        let mut slabs = Vec::with_capacity(slabs_count);
        let mut wing_room_slab = std::collections::HashMap::new();
        let mut wing_to_slabs = vec![Vec::new(); 4];
        let mut room_to_slabs = vec![Vec::new(); 4];

        let base_row = (0..dim)
            .map(|i| (((i * 37 + 13) % 255) as i32 - 127) as i8)
            .collect::<Vec<_>>();
        for s in 0..slabs_count {
            let wid = (s / 4) as u16;
            let rid = (s % 4) as u16;
            let mut slab = super::RoomSlab::new();
            slab.vectors_i8 = Vec::with_capacity(per_slab * dim);
            slab.scales = vec![1.0_f32 / 127.0; per_slab];
            slab.rowids = ((s * per_slab) as i64..((s + 1) * per_slab) as i64).collect();
            slab.kinds = vec![0_u8; per_slab];
            for _ in 0..per_slab {
                slab.vectors_i8.extend_from_slice(&base_row);
            }
            let idx = slabs.len();
            slabs.push(slab);
            wing_to_slabs[wid as usize].push(idx);
            room_to_slabs[rid as usize].push(idx);
            wing_room_slab.insert((wid, rid), idx);
        }

        let cache = super::VectorIndexCache {
            data_version: 1,
            write_epoch: 0,
            last_mutation_seq: 0,
            dim,
            slabs,
            wings: (0..4).map(|i| format!("w{i}")).collect(),
            rooms: (0..4).map(|i| format!("r{i}")).collect(),
            wing_map: (0..4).map(|i| (format!("w{i}"), i as u16)).collect(),
            room_map: (0..4).map(|i| (format!("r{i}"), i as u16)).collect(),
            wing_to_slabs,
            room_to_slabs,
            wing_room_slab,
            live_rows: total,
            mismatched_rows: 0,
            mismatched_rowids: std::collections::HashSet::new(),
        };
        let q = vec![super::normalize_vector(
            (0..dim).map(|i| (i as f32).sin()).collect(),
        )];
        let targets = [super::QueryViewTarget::All];
        let nonzero = [true];
        let est_mb =
            super::VectorIndexCache::estimate_bytes(total, dim).unwrap() as f64 / (1024.0 * 1024.0);

        let sw = std::time::Instant::now();
        let (heaps, valid, _, _) =
            super::score_cache_sq8(&cache, &q, &targets, &nonzero, None, None, 1536);
        let unfiltered_ms = sw.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(valid, total);
        assert_eq!(heaps[0].len(), 1536);

        let sw_f = std::time::Instant::now();
        let (heaps_f, valid_f, _, _) =
            super::score_cache_sq8(&cache, &q, &targets, &nonzero, Some(0), Some(0), 1536);
        let filtered_ms = sw_f.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(valid_f, per_slab);
        assert_eq!(heaps_f[0].len(), 1536);

        println!(
            "1M x 256 SQ8 estimated={est_mb:.1} MiB | unfiltered_scan={unfiltered_ms:.2} ms | filtered_slab(62.5k)={filtered_ms:.2} ms"
        );
    }
}

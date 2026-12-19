use std::{
    fmt, fs, io,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard},
    time::Duration,
};

use chrono::Utc;
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params, types::ToSql};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{MempalaceError, Result};

const BUSY_TIMEOUT: Duration = Duration::from_secs(5);

pub const DEFAULT_KG_FILENAME: &str = "knowledge_graph.sqlite3";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EntityRecord {
    pub id: String,
    pub name: String,
    pub entity_type: String,
    pub properties_json: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RelationshipRecord {
    pub direction: String,
    pub subject: String,
    pub predicate: String,
    pub object: String,
    pub valid_from: Option<String>,
    pub valid_to: Option<String>,
    pub confidence: f64,
    pub source_closet: Option<String>,
    pub current: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FactRecord {
    pub subject: String,
    pub predicate: String,
    pub object: String,
    pub valid_from: Option<String>,
    pub valid_to: Option<String>,
    pub current: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct KnowledgeGraphStats {
    pub entities: usize,
    pub triples: usize,
    pub current_facts: usize,
    pub expired_facts: usize,
    pub relationship_types: Vec<String>,
}

#[derive(Clone)]
pub struct KnowledgeGraph {
    db_path: PathBuf,
    conn: Arc<Mutex<Connection>>,
}

impl fmt::Debug for KnowledgeGraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KnowledgeGraph")
            .field("db_path", &self.db_path)
            .finish_non_exhaustive()
    }
}

impl KnowledgeGraph {
    pub fn new(db_path: impl Into<PathBuf>) -> Result<Self> {
        let db_path = db_path.into();
        let Some(parent) = db_path.parent() else {
            return Err(MempalaceError::MissingParent(db_path));
        };

        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }

        let conn = Connection::open(&db_path)?;
        conn.busy_timeout(BUSY_TIMEOUT)?;
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA foreign_keys = ON;
            ",
        )?;

        let graph = Self {
            db_path,
            conn: Arc::new(Mutex::new(conn)),
        };
        graph.init_db()?;
        Ok(graph)
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub fn add_entity(
        &self,
        name: &str,
        entity_type: &str,
        properties_json: Option<&str>,
    ) -> Result<String> {
        Self::validate_non_empty(name, "entity name")?;
        let entity_id = Self::entity_id(name);
        let properties_json = properties_json.unwrap_or("{}");
        let conn = self.lock_connection()?;

        conn.execute(
            "INSERT INTO entities (id, name, type, properties) VALUES (?1, ?2, ?3, ?4) \
             ON CONFLICT(id) DO UPDATE SET \
             name = excluded.name, \
             type = excluded.type, \
             properties = excluded.properties",
            params![entity_id, name, entity_type, properties_json],
        )?;

        Ok(entity_id)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_triple(
        &self,
        subject: &str,
        predicate: &str,
        object: &str,
        valid_from: Option<&str>,
        valid_to: Option<&str>,
        confidence: f64,
        source_closet: Option<&str>,
        source_file: Option<&str>,
    ) -> Result<String> {
        Self::validate_non_empty(subject, "subject")?;
        Self::validate_non_empty(predicate, "predicate")?;
        Self::validate_non_empty(object, "object")?;

        let subject_id = Self::entity_id(subject);
        let object_id = Self::entity_id(object);
        let predicate = Self::normalize_predicate(predicate);

        let mut conn = self.lock_connection()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT OR IGNORE INTO entities (id, name) VALUES (?1, ?2)",
            params![subject_id, subject],
        )?;
        tx.execute(
            "INSERT OR IGNORE INTO entities (id, name) VALUES (?1, ?2)",
            params![object_id, object],
        )?;

        let existing = tx
            .query_row(
                "SELECT id FROM triples WHERE subject = ?1 AND predicate = ?2 AND object = ?3 AND valid_to IS NULL",
                params![subject_id, predicate, object_id],
                |row| row.get::<_, String>(0),
            )
            .optional()?;

        if let Some(existing_id) = existing {
            tx.commit()?;
            return Ok(existing_id);
        }

        let triple_id = format!(
            "t_{}_{}_{}_{}",
            subject_id,
            predicate,
            object_id,
            Uuid::now_v7().simple()
        );

        tx.execute(
            "INSERT INTO triples (id, subject, predicate, object, valid_from, valid_to, confidence, source_closet, source_file) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                triple_id,
                subject_id,
                predicate,
                object_id,
                valid_from,
                valid_to,
                confidence,
                source_closet,
                source_file
            ],
        )?;
        tx.commit()?;

        Ok(triple_id)
    }

    pub fn invalidate(
        &self,
        subject: &str,
        predicate: &str,
        object: &str,
        ended: Option<&str>,
    ) -> Result<()> {
        let ended = ended
            .map(str::to_owned)
            .unwrap_or_else(|| Utc::now().date_naive().to_string());

        let conn = self.lock_connection()?;
        conn.execute(
            "UPDATE triples SET valid_to = ?1 WHERE subject = ?2 AND predicate = ?3 AND object = ?4 AND valid_to IS NULL",
            params![
                ended,
                Self::entity_id(subject),
                Self::normalize_predicate(predicate),
                Self::entity_id(object)
            ],
        )?;

        Ok(())
    }

    pub fn query_entity(
        &self,
        name: &str,
        as_of: Option<&str>,
        direction: &str,
    ) -> Result<Vec<RelationshipRecord>> {
        let entity_id = Self::entity_id(name);
        let conn = self.lock_connection()?;
        let mut results = Vec::new();
        let temporal_filter = if as_of.is_some() {
            " AND (t.valid_from IS NULL OR t.valid_from <= ?2) AND (t.valid_to IS NULL OR t.valid_to >= ?2)"
        } else {
            ""
        };
        let query_params: Vec<&dyn ToSql> = match &as_of {
            Some(date) => vec![&entity_id, date],
            None => vec![&entity_id],
        };

        if matches!(direction, "outgoing" | "both") {
            let sql = format!(
                "SELECT t.predicate, o.name, t.valid_from, t.valid_to, t.confidence, t.source_closet \
                 FROM triples t JOIN entities o ON t.object = o.id WHERE t.subject = ?1{temporal_filter}"
            );
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query(query_params.as_slice())?;
            while let Some(row) = rows.next()? {
                let valid_to: Option<String> = row.get(3)?;
                results.push(RelationshipRecord {
                    direction: "outgoing".to_owned(),
                    subject: name.to_owned(),
                    predicate: row.get(0)?,
                    object: row.get(1)?,
                    valid_from: row.get(2)?,
                    current: valid_to.is_none(),
                    valid_to,
                    confidence: row.get(4)?,
                    source_closet: row.get(5)?,
                });
            }
        }

        if matches!(direction, "incoming" | "both") {
            let sql = format!(
                "SELECT t.predicate, s.name, t.valid_from, t.valid_to, t.confidence, t.source_closet \
                 FROM triples t JOIN entities s ON t.subject = s.id WHERE t.object = ?1{temporal_filter}"
            );
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query(query_params.as_slice())?;
            while let Some(row) = rows.next()? {
                let valid_to: Option<String> = row.get(3)?;
                results.push(RelationshipRecord {
                    direction: "incoming".to_owned(),
                    subject: row.get(1)?,
                    predicate: row.get(0)?,
                    object: name.to_owned(),
                    valid_from: row.get(2)?,
                    current: valid_to.is_none(),
                    valid_to,
                    confidence: row.get(4)?,
                    source_closet: row.get(5)?,
                });
            }
        }

        Ok(results)
    }

    pub fn query_relationship(
        &self,
        predicate: &str,
        as_of: Option<&str>,
    ) -> Result<Vec<FactRecord>> {
        let conn = self.lock_connection()?;
        let predicate = Self::normalize_predicate(predicate);
        let temporal_filter = if as_of.is_some() {
            " AND (t.valid_from IS NULL OR t.valid_from <= ?2) AND (t.valid_to IS NULL OR t.valid_to >= ?2)"
        } else {
            ""
        };
        let sql = format!(
            "SELECT s.name, o.name, t.valid_from, t.valid_to \
             FROM triples t JOIN entities s ON t.subject = s.id JOIN entities o ON t.object = o.id \
             WHERE t.predicate = ?1{temporal_filter}"
        );
        let query_params: Vec<&dyn ToSql> = match &as_of {
            Some(date) => vec![&predicate, date],
            None => vec![&predicate],
        };

        let mut facts = Vec::new();
        let mut stmt = conn.prepare(&sql)?;
        let mut rows = stmt.query(query_params.as_slice())?;
        while let Some(row) = rows.next()? {
            let valid_to: Option<String> = row.get(3)?;
            facts.push(FactRecord {
                subject: row.get(0)?,
                predicate: predicate.clone(),
                object: row.get(1)?,
                valid_from: row.get(2)?,
                current: valid_to.is_none(),
                valid_to,
            });
        }

        Ok(facts)
    }

    pub fn timeline(&self, entity_name: Option<&str>) -> Result<Vec<FactRecord>> {
        let conn = self.lock_connection()?;
        let entity_id = entity_name.map(Self::entity_id);
        let where_clause = if entity_id.is_some() {
            " WHERE t.subject = ?1 OR t.object = ?1"
        } else {
            ""
        };
        let sql = format!(
            "SELECT s.name, t.predicate, o.name, t.valid_from, t.valid_to \
             FROM triples t JOIN entities s ON t.subject = s.id JOIN entities o ON t.object = o.id\
             {where_clause} ORDER BY t.valid_from IS NULL, t.valid_from ASC LIMIT 100"
        );
        let query_params: Vec<&dyn ToSql> = match &entity_id {
            Some(id) => vec![id],
            None => Vec::new(),
        };

        let mut facts = Vec::new();
        let mut stmt = conn.prepare(&sql)?;
        let mut rows = stmt.query(query_params.as_slice())?;
        while let Some(row) = rows.next()? {
            let valid_to: Option<String> = row.get(4)?;
            facts.push(FactRecord {
                subject: row.get(0)?,
                predicate: row.get(1)?,
                object: row.get(2)?,
                valid_from: row.get(3)?,
                current: valid_to.is_none(),
                valid_to,
            });
        }

        Ok(facts)
    }

    pub fn stats(&self) -> Result<KnowledgeGraphStats> {
        let conn = self.lock_connection()?;

        let entities = conn.query_row("SELECT COUNT(*) FROM entities", [], |row| {
            row.get::<_, i64>(0)
        })? as usize;
        let (triples, current_facts) = conn.query_row(
            "SELECT COUNT(*), COALESCE(SUM(CASE WHEN valid_to IS NULL THEN 1 ELSE 0 END), 0) FROM triples",
            [],
            |row| Ok((row.get::<_, i64>(0)? as usize, row.get::<_, i64>(1)? as usize)),
        )?;

        let relationship_types = {
            let mut stmt =
                conn.prepare("SELECT DISTINCT predicate FROM triples ORDER BY predicate")?;
            let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
            let mut predicates = Vec::new();
            for row in rows {
                predicates.push(row?);
            }
            predicates
        };

        Ok(KnowledgeGraphStats {
            entities,
            triples,
            current_facts,
            expired_facts: triples.saturating_sub(current_facts),
            relationship_types,
        })
    }

    fn init_db(&self) -> Result<()> {
        let conn = self.lock_connection()?;
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS entities (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                type TEXT DEFAULT 'unknown',
                properties TEXT DEFAULT '{}',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS triples (
                id TEXT PRIMARY KEY,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                object TEXT NOT NULL,
                valid_from TEXT,
                valid_to TEXT,
                confidence REAL DEFAULT 1.0,
                source_closet TEXT,
                source_file TEXT,
                extracted_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (subject) REFERENCES entities(id),
                FOREIGN KEY (object) REFERENCES entities(id)
            );

            CREATE INDEX IF NOT EXISTS idx_triples_subject ON triples(subject);
            CREATE INDEX IF NOT EXISTS idx_triples_object ON triples(object);
            CREATE INDEX IF NOT EXISTS idx_triples_predicate ON triples(predicate);
            CREATE INDEX IF NOT EXISTS idx_triples_valid ON triples(valid_from, valid_to);
            CREATE INDEX IF NOT EXISTS idx_triples_spo_active ON triples(subject, predicate, object) WHERE valid_to IS NULL;
            ",
        )?;
        Ok(())
    }

    fn lock_connection(&self) -> Result<MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|_| MempalaceError::LockPoisoned("knowledge_graph_connection"))
    }

    fn validate_non_empty(value: &str, field: &str) -> Result<()> {
        if value.trim().is_empty() {
            return Err(MempalaceError::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{field} must not be empty or whitespace"),
            )));
        }
        Ok(())
    }

    pub fn entity_id(name: &str) -> String {
        name.to_lowercase().replace(' ', "_").replace('\'', "")
    }

    fn normalize_predicate(predicate: &str) -> String {
        predicate.to_lowercase().replace(' ', "_")
    }
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;
    use uuid::Uuid;

    use super::KnowledgeGraph;

    fn seeded_graph() -> KnowledgeGraph {
        let graph = KnowledgeGraph::new(
            std::env::temp_dir().join(format!("mempalace-test-{}.sqlite3", Uuid::now_v7())),
        )
        .unwrap();
        graph
            .add_triple(
                "Alice",
                "parent_of",
                "Max",
                Some("2015-04-01"),
                None,
                1.0,
                None,
                None,
            )
            .unwrap();
        graph
            .add_triple(
                "Max",
                "does",
                "swimming",
                Some("2025-01-01"),
                None,
                1.0,
                None,
                None,
            )
            .unwrap();
        graph
            .add_triple(
                "Max",
                "does",
                "chess",
                Some("2024-06-01"),
                None,
                1.0,
                None,
                None,
            )
            .unwrap();
        graph
            .add_triple(
                "Alice",
                "works_at",
                "Acme Corp",
                Some("2020-01-01"),
                Some("2024-12-31"),
                1.0,
                None,
                None,
            )
            .unwrap();
        graph
            .add_triple(
                "Alice",
                "works_at",
                "NewCo",
                Some("2025-01-01"),
                None,
                1.0,
                None,
                None,
            )
            .unwrap();
        graph
    }

    #[test]
    fn add_entity_normalizes_id() {
        let tmp = tempdir().unwrap();
        let graph = KnowledgeGraph::new(tmp.path().join("kg.sqlite3")).unwrap();
        let id = graph.add_entity("Dr. Chen", "person", None).unwrap();
        assert_eq!(id, "dr._chen");
    }

    #[test]
    fn duplicate_triple_returns_existing_id() {
        let tmp = tempdir().unwrap();
        let graph = KnowledgeGraph::new(tmp.path().join("kg.sqlite3")).unwrap();

        let first = graph
            .add_triple("Alice", "knows", "Bob", None, None, 1.0, None, None)
            .unwrap();
        let second = graph
            .add_triple("Alice", "knows", "Bob", None, None, 1.0, None, None)
            .unwrap();

        assert_eq!(first, second);
    }

    #[test]
    fn query_and_invalidate_work() {
        let graph = seeded_graph();
        let current = graph
            .query_entity("Alice", Some("2025-06-01"), "outgoing")
            .unwrap();
        let employers: Vec<_> = current
            .iter()
            .filter(|fact| fact.predicate == "works_at")
            .map(|fact| fact.object.clone())
            .collect();

        assert_eq!(employers, vec!["NewCo"]);

        graph
            .invalidate("Max", "does", "chess", Some("2026-01-01"))
            .unwrap();
        let max_facts = graph.query_entity("Max", None, "outgoing").unwrap();
        let chess = max_facts
            .iter()
            .find(|fact| fact.object == "chess")
            .expect("chess fact should exist");

        assert_eq!(chess.valid_to.as_deref(), Some("2026-01-01"));
        assert!(!chess.current);
    }

    #[test]
    fn timeline_is_limited() {
        let tmp = tempdir().unwrap();
        let graph = KnowledgeGraph::new(tmp.path().join("kg.sqlite3")).unwrap();

        for i in 0..105 {
            graph
                .add_triple(
                    "hub",
                    "connects_to",
                    &format!("spoke_{i}"),
                    Some("2025-01-01"),
                    None,
                    1.0,
                    None,
                    None,
                )
                .unwrap();
        }

        let timeline = graph.timeline(Some("hub")).unwrap();
        assert_eq!(timeline.len(), 100);
    }

    #[test]
    fn concurrent_add_triple_deduplicates_active_facts() {
        let tmp = tempdir().unwrap();
        let db_path = tmp.path().join("kg.sqlite3");
        let graph = KnowledgeGraph::new(&db_path).unwrap();

        let handles: Vec<_> = (0..8)
            .map(|i| {
                let g = if i % 2 == 0 {
                    graph.clone()
                } else {
                    KnowledgeGraph::new(&db_path).unwrap()
                };
                std::thread::spawn(move || {
                    g.add_triple("Alice", "knows", "Bob", None, None, 1.0, None, None)
                        .unwrap()
                })
            })
            .collect();

        let ids: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert!(ids.iter().all(|id| id == &ids[0]));

        let stats = graph.stats().unwrap();
        assert_eq!(stats.triples, 1);
        assert_eq!(stats.current_facts, 1);
        assert_eq!(stats.expired_facts, 0);
    }

    #[test]
    fn add_entity_update_preserves_triples_and_created_at_with_foreign_keys() {
        let tmp = tempdir().unwrap();
        let graph = KnowledgeGraph::new(tmp.path().join("kg.sqlite3")).unwrap();

        let entity_id = graph
            .add_entity("Alice", "person", Some(r#"{"role":"engineer"}"#))
            .unwrap();
        graph
            .add_triple("Alice", "knows", "Bob", None, None, 1.0, None, None)
            .unwrap();

        let created_before: String = {
            let conn = graph.lock_connection().unwrap();
            let fk_enabled: i64 = conn
                .query_row("PRAGMA foreign_keys", [], |row| row.get(0))
                .unwrap();
            assert_eq!(fk_enabled, 1);
            conn.query_row(
                "SELECT created_at FROM entities WHERE id = ?1",
                [&entity_id],
                |row| row.get(0),
            )
            .unwrap()
        };

        graph
            .add_entity("Alice", "staff_engineer", Some(r#"{"team":"core"}"#))
            .unwrap();

        let (created_after, entity_type, props): (String, String, String) = {
            let conn = graph.lock_connection().unwrap();
            conn.query_row(
                "SELECT created_at, type, properties FROM entities WHERE id = ?1",
                [&entity_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap()
        };
        assert_eq!(created_after, created_before);
        assert_eq!(entity_type, "staff_engineer");
        assert_eq!(props, r#"{"team":"core"}"#);

        let relations = graph.query_entity("Alice", None, "outgoing").unwrap();
        assert_eq!(relations.len(), 1);
        assert_eq!(relations[0].object, "Bob");
    }

    #[test]
    fn as_of_temporal_boundaries_are_inclusive() {
        let tmp = tempdir().unwrap();
        let graph = KnowledgeGraph::new(tmp.path().join("kg.sqlite3")).unwrap();
        graph
            .add_triple(
                "Alice",
                "works_at",
                "Acme",
                Some("2024-01-10"),
                Some("2024-12-20"),
                1.0,
                None,
                None,
            )
            .unwrap();

        for (date, expected_len) in [
            ("2024-01-09", 0),
            ("2024-01-10", 1),
            ("2024-06-15", 1),
            ("2024-12-20", 1),
            ("2024-12-21", 0),
        ] {
            assert_eq!(
                graph
                    .query_entity("Alice", Some(date), "outgoing")
                    .unwrap()
                    .len(),
                expected_len,
                "outgoing query_entity as_of={date}"
            );
            assert_eq!(
                graph
                    .query_entity("Acme", Some(date), "incoming")
                    .unwrap()
                    .len(),
                expected_len,
                "incoming query_entity as_of={date}"
            );
            assert_eq!(
                graph
                    .query_relationship("works_at", Some(date))
                    .unwrap()
                    .len(),
                expected_len,
                "query_relationship as_of={date}"
            );
        }
    }

    #[test]
    fn rejects_empty_or_whitespace_names_and_predicates() {
        let tmp = tempdir().unwrap();
        let graph = KnowledgeGraph::new(tmp.path().join("kg.sqlite3")).unwrap();

        assert!(graph.add_entity("", "person", None).is_err());
        assert!(graph.add_entity("   ", "person", None).is_err());
        assert!(
            graph
                .add_triple("", "knows", "Bob", None, None, 1.0, None, None)
                .is_err()
        );
        assert!(
            graph
                .add_triple("Alice", "  \t ", "Bob", None, None, 1.0, None, None)
                .is_err()
        );
        assert!(
            graph
                .add_triple("Alice", "knows", "", None, None, 1.0, None, None)
                .is_err()
        );
    }

    #[test]
    fn partial_active_index_and_wal_are_configured() {
        let tmp = tempdir().unwrap();
        let graph = KnowledgeGraph::new(tmp.path().join("kg.sqlite3")).unwrap();
        let conn = graph.lock_connection().unwrap();

        let journal_mode: String = conn
            .query_row("PRAGMA journal_mode", [], |row| row.get(0))
            .unwrap();
        assert_eq!(journal_mode.to_lowercase(), "wal");

        let index_exists: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = 'idx_triples_spo_active'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(index_exists, 1);
    }
}

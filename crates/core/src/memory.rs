use std::{
    collections::{BTreeMap, HashSet},
    fmt,
    str::FromStr,
};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::Result;

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ContentKind {
    Code,
    Conversation,
    Documentation,
    Diary,
    Prose,
    #[default]
    #[serde(other)]
    Unknown,
}

impl fmt::Display for ContentKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Code => "code",
            Self::Conversation => "conversation",
            Self::Documentation => "documentation",
            Self::Diary => "diary",
            Self::Prose => "prose",
            Self::Unknown => "unknown",
        })
    }
}

impl ContentKind {
    /// Parses a stored database label without allocating in the lowercase fast path.
    #[must_use]
    pub fn from_db_str(value: &str) -> Self {
        match value {
            "code" => Self::Code,
            "conversation" => Self::Conversation,
            "documentation" => Self::Documentation,
            "diary" => Self::Diary,
            "prose" => Self::Prose,
            "unknown" => Self::Unknown,
            _ => value.parse().unwrap_or(Self::Unknown),
        }
    }
}

impl FromStr for ContentKind {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "code" => return Ok(Self::Code),
            "conversation" => return Ok(Self::Conversation),
            "documentation" => return Ok(Self::Documentation),
            "diary" => return Ok(Self::Diary),
            "prose" => return Ok(Self::Prose),
            "unknown" => return Ok(Self::Unknown),
            _ => {}
        }
        let trimmed = value.trim();
        if trimmed.eq_ignore_ascii_case("code") {
            Ok(Self::Code)
        } else if trimmed.eq_ignore_ascii_case("conversation") {
            Ok(Self::Conversation)
        } else if trimmed.eq_ignore_ascii_case("documentation") {
            Ok(Self::Documentation)
        } else if trimmed.eq_ignore_ascii_case("diary") {
            Ok(Self::Diary)
        } else if trimmed.eq_ignore_ascii_case("prose") {
            Ok(Self::Prose)
        } else if trimmed.eq_ignore_ascii_case("unknown") {
            Ok(Self::Unknown)
        } else {
            Err(format!(
                "invalid content kind {value:?}; expected code, conversation, documentation, diary, prose, or unknown"
            ))
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DrawerMetadata {
    #[serde(default)]
    pub content_kind: ContentKind,
    pub wing: String,
    pub room: String,
    pub source_file: Option<String>,
    pub chunk_index: i64,
    pub added_by: String,
    pub filed_at: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::{ContentKind, DrawerMetadata};

    #[test]
    fn legacy_metadata_defaults_content_kind_to_unknown() {
        let metadata: DrawerMetadata = serde_json::from_str(
            r#"{"wing":"legacy","room":"notes","source_file":null,"chunk_index":0,"added_by":"test","filed_at":null}"#,
        )
        .unwrap();

        assert_eq!(metadata.content_kind, ContentKind::Unknown);
    }

    #[test]
    fn future_serialized_content_kind_falls_back_to_unknown() {
        let metadata: DrawerMetadata = serde_json::from_str(
            r#"{"content_kind":"spreadsheet","wing":"legacy","room":"notes","source_file":null,"chunk_index":0,"added_by":"test","filed_at":null}"#,
        )
        .unwrap();

        assert_eq!(metadata.content_kind, ContentKind::Unknown);
    }

    #[test]
    fn content_kind_from_db_str_and_from_str_handle_fast_path_and_fallbacks() {
        for (input, expected) in [
            ("code", ContentKind::Code),
            ("conversation", ContentKind::Conversation),
            ("documentation", ContentKind::Documentation),
            ("diary", ContentKind::Diary),
            ("prose", ContentKind::Prose),
            ("unknown", ContentKind::Unknown),
            ("  CODE  ", ContentKind::Code),
            ("Documentation", ContentKind::Documentation),
            ("DiArY\n", ContentKind::Diary),
            ("spreadsheet", ContentKind::Unknown),
            ("", ContentKind::Unknown),
        ] {
            assert_eq!(ContentKind::from_db_str(input), expected, "input {input:?}");
        }

        assert_eq!("code".parse::<ContentKind>().unwrap(), ContentKind::Code);
        assert_eq!(
            "  PrOsE ".parse::<ContentKind>().unwrap(),
            ContentKind::Prose
        );
        assert!("spreadsheet".parse::<ContentKind>().is_err());
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Drawer {
    pub id: String,
    pub content: String,
    /// Optional enriched representation used only for embedding and retrieval.
    /// User-facing APIs must continue to return `content` as the verbatim source.
    #[serde(default, skip_serializing)]
    pub retrieval_text: Option<String>,
    pub metadata: DrawerMetadata,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SearchHit {
    pub drawer: Drawer,
    /// Exact cosine similarity used by duplicate checks and score thresholds.
    pub score: f32,
    /// Normalized hybrid ranking relevance used to order user-facing results.
    #[serde(default)]
    pub relevance: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SearchQuery {
    pub query: String,
    pub limit: usize,
    pub wing: Option<String>,
    pub room: Option<String>,
    pub min_score: Option<f32>,
    /// Optional reference time used to resolve relative temporal phrases.
    #[serde(default)]
    pub as_of: Option<String>,
}

impl SearchQuery {
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            limit: 5,
            wing: None,
            room: None,
            min_score: None,
            as_of: None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct StoreStatus {
    pub total_drawers: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct StoreHealth {
    pub embedding_model: Option<String>,
    pub configured_model: String,
    pub embedding_dim: Option<usize>,
    pub embedding_representation: Option<String>,
    pub mismatched_embedding_rows: usize,
    pub vector_cache_enabled: bool,
    pub vector_cache_rows: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RoomGraphSummary {
    pub room: String,
    pub wing: String,
    pub count: usize,
    pub latest_date: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RoomStatus {
    pub wing: String,
    pub room: String,
    pub total_drawers: usize,
}

fn date_prefix(value: &str) -> Option<&str> {
    let prefix = value.get(..10)?;
    let bytes = prefix.as_bytes();
    let is_ymd = bytes[4] == b'-'
        && bytes[7] == b'-'
        && bytes[..4].iter().all(u8::is_ascii_digit)
        && bytes[5..7].iter().all(u8::is_ascii_digit)
        && bytes[8..10].iter().all(u8::is_ascii_digit);
    is_ymd.then_some(prefix)
}

#[async_trait]
pub trait MemoryStore: Send + Sync {
    async fn add_drawer(&self, drawer: Drawer) -> Result<()>;
    async fn add_drawers(&self, drawers: Vec<Drawer>) -> Result<()> {
        for drawer in drawers {
            self.add_drawer(drawer).await?;
        }
        Ok(())
    }
    async fn get_drawer(&self, drawer_id: &str) -> Result<Option<Drawer>>;
    async fn delete_drawer(&self, drawer_id: &str) -> Result<bool>;
    async fn delete_source_file(&self, source_file: &str) -> Result<usize> {
        let mut deleted = 0usize;
        for drawer in self.list_drawers(None).await? {
            if drawer.metadata.source_file.as_deref() == Some(source_file)
                && self.delete_drawer(&drawer.id).await?
            {
                deleted += 1;
            }
        }
        Ok(deleted)
    }
    async fn list_drawers(&self, wing: Option<&str>) -> Result<Vec<Drawer>>;
    async fn search(&self, query: SearchQuery) -> Result<Vec<SearchHit>>;
    async fn status(&self) -> Result<StoreStatus>;
    async fn has_source_file(&self, source_file: &str) -> Result<bool>;
    async fn source_files(&self) -> Result<HashSet<String>> {
        let mut files = HashSet::new();
        for drawer in self.list_drawers(None).await? {
            if let Some(source_file) = drawer.metadata.source_file {
                files.insert(source_file);
            }
        }
        Ok(files)
    }
    async fn room_counts(&self) -> Result<Vec<RoomStatus>>;
    async fn room_graph_summaries(&self) -> Result<Vec<RoomGraphSummary>> {
        let mut grouped: BTreeMap<(String, String), (usize, Option<String>)> = BTreeMap::new();
        for drawer in self.list_drawers(None).await? {
            let room = drawer.metadata.room;
            if room.is_empty() || room == "general" {
                continue;
            }
            let entry = grouped
                .entry((room, drawer.metadata.wing))
                .or_insert((0, None));
            entry.0 += 1;
            if let Some(date) = drawer.metadata.filed_at.as_deref().and_then(date_prefix)
                && entry.1.as_deref().is_none_or(|current| date > current)
            {
                entry.1 = Some(date.to_owned());
            }
        }
        Ok(grouped
            .into_iter()
            .map(|((room, wing), (count, latest_date))| RoomGraphSummary {
                room,
                wing,
                count,
                latest_date,
            })
            .collect())
    }
    async fn diary_drawers(&self, wing: &str, limit: usize) -> Result<(Vec<Drawer>, usize)> {
        let mut entries = self
            .list_drawers(Some(wing))
            .await?
            .into_iter()
            .filter(|drawer| drawer.metadata.room == "diary")
            .collect::<Vec<_>>();
        let total = entries.len();
        entries.sort_by(|left, right| right.metadata.filed_at.cmp(&left.metadata.filed_at));
        entries.truncate(limit);
        Ok((entries, total))
    }
}

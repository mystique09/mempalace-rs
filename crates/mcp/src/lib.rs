use std::{
    collections::{BTreeMap, BTreeSet, HashSet, VecDeque},
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use chrono::Utc;
use mempalace_core::{
    AgentSessionSelection, AgentSessionSyncOptions, AgentSessionsConfig, ContentKind, Drawer,
    DrawerMetadata, KnowledgeGraph, MemoryStore, MempalaceConfig, RetrievalContext,
    RoomGraphSummary, SearchQuery, StoreHealth, retrieval_text_for_content,
    sync_agent_sessions_cancellable,
};
use mempalace_store::SqliteMemoryStore;
use rmcp::{
    ErrorData, Json, ServerHandler, ServiceExt,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{Implementation, ServerCapabilities, ServerConfig},
    tool, tool_handler, tool_router,
    transport::stdio,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::Notify;
use uuid::Uuid;

const PALACE_PROTOCOL: &str = r#"IMPORTANT - MemPalace Memory Protocol:
1. ON WAKE-UP: Call mempalace_status to load palace overview + AAAK spec.
2. BEFORE RESPONDING about any person, project, or past event: call mempalace_kg_query or mempalace_search FIRST. Never guess - verify.
3. IF UNSURE about a fact (name, gender, age, relationship): say "let me check" and query the palace. Wrong is worse than slow.
4. AFTER EACH SESSION: call mempalace_diary_write to record what happened, what you learned, what matters.
5. WHEN FACTS CHANGE: call mempalace_kg_invalidate on the old fact, mempalace_kg_add for the new one.

This protocol ensures the AI KNOWS before it speaks. Storage is not memory - but storage + this protocol = memory."#;

const AAAK_SPEC: &str = r#"AAAK is a compressed memory dialect that MemPalace uses for efficient storage.
It is designed to be readable by both humans and LLMs without decoding.

FORMAT:
  ENTITIES: 3-letter uppercase codes. ALC=Alice, JOR=Jordan, RIL=Riley, MAX=Max, BEN=Ben.
  EMOTIONS: *action markers* before/during text. *warm*=joy, *fierce*=determined, *raw*=vulnerable, *bloom*=tenderness.
  STRUCTURE: Pipe-separated fields. FAM: family | PROJ: projects | WARN: warnings/reminders.
  DATES: ISO format (2026-03-31). COUNTS: Nx = N mentions (e.g. 570x).
  IMPORTANCE: 1-5 stars.
  HALLS: hall_facts, hall_events, hall_discoveries, hall_preferences, hall_advice.
  WINGS: wing_user, wing_agent, wing_team, wing_code, wing_myproject, wing_hardware, wing_ue5, wing_ai_research.
  ROOMS: Hyphenated slugs representing named ideas (e.g. chromadb-setup, gpu-pricing).

EXAMPLE:
  FAM: ALC->JOR | 2D(kids): RIL(18,sports) MAX(11,chess+swimming) | BEN(contributor)

Read AAAK naturally - expand codes mentally, treat *markers* as emotional context.
When WRITING AAAK: use entity codes, mark emotions, keep structure tight."#;

type McpResult = Result<Json<Value>, ErrorData>;

#[derive(Clone)]
struct AppContext {
    palace_root: PathBuf,
    store: SqliteMemoryStore,
    graph: KnowledgeGraph,
    agent_sessions: AgentSessionsConfig,
}

#[derive(Default, Clone)]
struct GraphNode {
    wings: BTreeSet<String>,
    halls: BTreeSet<String>,
    latest_date: Option<String>,
    count: usize,
}

struct BackgroundSyncHandle {
    cancel: Arc<AtomicBool>,
    notify: Arc<Notify>,
    task: tokio::task::JoinHandle<()>,
}

impl BackgroundSyncHandle {
    async fn shutdown(self, timeout: Duration) {
        self.cancel.store(true, Ordering::Release);
        self.notify.notify_one();
        let abort_handle = self.task.abort_handle();
        if tokio::time::timeout(timeout, self.task).await.is_err() {
            abort_handle.abort();
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
struct ListRoomsRequest {
    wing: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct SearchRequest {
    query: String,
    limit: Option<usize>,
    wing: Option<String>,
    room: Option<String>,
    /// Reference time for relative phrases such as "10 days ago".
    as_of: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct CheckDuplicateRequest {
    content: String,
    threshold: Option<f32>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct AddDrawerRequest {
    wing: String,
    room: String,
    content: String,
    source_file: Option<String>,
    added_by: Option<String>,
    /// One of: code, conversation, documentation, diary, prose, unknown.
    content_kind: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct DeleteDrawerRequest {
    drawer_id: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct DeleteWingRequest {
    wing: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct KgQueryRequest {
    entity: String,
    as_of: Option<String>,
    direction: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct KgAddRequest {
    subject: String,
    predicate: String,
    object: String,
    valid_from: Option<String>,
    source_closet: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct KgInvalidateRequest {
    subject: String,
    predicate: String,
    object: String,
    ended: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct KgTimelineRequest {
    entity: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct DiaryWriteRequest {
    agent_name: String,
    entry: String,
    topic: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct DiaryReadRequest {
    agent_name: String,
    last_n: Option<usize>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct TraverseRequest {
    start_room: String,
    max_hops: Option<usize>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct FindTunnelsRequest {
    wing_a: Option<String>,
    wing_b: Option<String>,
}

#[derive(Clone)]
pub struct McpServer {
    app: AppContext,
    tool_router: ToolRouter<Self>,
}

impl McpServer {
    pub async fn open() -> Result<Self, Box<dyn std::error::Error>> {
        Self::open_with_palace(None).await
    }

    pub async fn open_with_palace(
        palace_override: Option<PathBuf>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::open_with_palace_and_model(palace_override, None).await
    }

    pub async fn open_with_palace_and_model(
        palace_override: Option<PathBuf>,
        model_override: Option<String>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let config = MempalaceConfig::load()?;
        config.init()?;

        let knowledge_graph_path = palace_override
            .as_deref()
            .map(MempalaceConfig::knowledge_graph_path_for_palace)
            .unwrap_or_else(|| config.knowledge_graph_path());
        let palace_root = palace_override.unwrap_or_else(|| config.palace_path());
        let store_path = MempalaceConfig::resolve_store_path(&palace_root);
        let model_cache_path = config.model_cache_path();
        let agent_sessions = config.agent_sessions().clone();

        fs::create_dir_all(&palace_root)?;
        fs::create_dir_all(&store_path)?;
        fs::create_dir_all(&model_cache_path)?;

        let store =
            SqliteMemoryStore::new(&palace_root, &model_cache_path, model_override.as_deref())?
                .with_vector_cache(true);
        let graph = KnowledgeGraph::new(knowledge_graph_path)?;

        Ok(Self {
            app: AppContext {
                palace_root,
                store,
                graph,
                agent_sessions,
            },
            tool_router: Self::tool_router(),
        })
    }

    pub async fn run_stdio() -> Result<(), Box<dyn std::error::Error>> {
        let server = Self::open().await?;
        let background_server = server.clone();
        let service = server.serve(stdio()).await?;
        let background = background_server.spawn_background_session_sync();
        service.waiting().await?;
        if let Some(background) = background {
            background.shutdown(Duration::from_secs(2)).await;
        }
        Ok(())
    }

    fn spawn_background_session_sync(&self) -> Option<BackgroundSyncHandle> {
        if !background_session_sync_enabled(&self.app.agent_sessions) {
            return None;
        }

        let store = self.app.store.clone();
        let config = self.app.agent_sessions.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let notify = Arc::new(Notify::new());
        let task_cancel = Arc::clone(&cancel);
        let task_notify = Arc::clone(&notify);
        let task = tokio::spawn(async move {
            let mut backfill_notice_emitted = false;
            if config.sync_on_start && !task_cancel.load(Ordering::Acquire) {
                backfill_notice_emitted = run_background_session_sync(
                    &store,
                    &config,
                    backfill_notice_emitted,
                    &task_cancel,
                )
                .await;
            }
            if config.interval_seconds == 0 || task_cancel.load(Ordering::Acquire) {
                return;
            }
            let interval = Duration::from_secs(config.interval_seconds.max(1));
            loop {
                if task_cancel.load(Ordering::Acquire) {
                    break;
                }
                tokio::select! {
                    () = tokio::time::sleep(interval) => {}
                    () = task_notify.notified() => {
                        if task_cancel.load(Ordering::Acquire) {
                            break;
                        }
                    }
                }
                if task_cancel.load(Ordering::Acquire) {
                    break;
                }
                backfill_notice_emitted |= run_background_session_sync(
                    &store,
                    &config,
                    backfill_notice_emitted,
                    &task_cancel,
                )
                .await;
            }
        });
        Some(BackgroundSyncHandle {
            cancel,
            notify,
            task,
        })
    }

    pub async fn tool_status(&self) -> Result<Value, String> {
        let status = self
            .app
            .store
            .status()
            .await
            .map_err(|error| error.to_string())?;
        let health = self
            .app
            .store
            .health()
            .await
            .map_err(|error| error.to_string())?;
        let room_counts = self
            .app
            .store
            .room_counts()
            .await
            .map_err(|error| error.to_string())?;

        let mut wings = BTreeMap::<String, usize>::new();
        let mut rooms = BTreeMap::<String, usize>::new();
        for room in room_counts {
            *wings.entry(room.wing.clone()).or_insert(0) += room.total_drawers;
            *rooms.entry(room.room).or_insert(0) += room.total_drawers;
        }

        Ok(status_response(
            status.total_drawers,
            wings,
            rooms,
            &self.app.palace_root,
            health,
        ))
    }

    pub async fn tool_list_wings(&self) -> Result<Value, String> {
        let room_counts = self
            .app
            .store
            .room_counts()
            .await
            .map_err(|error| error.to_string())?;
        let mut wings = BTreeMap::<String, usize>::new();
        for room in room_counts {
            *wings.entry(room.wing).or_insert(0) += room.total_drawers;
        }
        Ok(json!({ "wings": wings }))
    }

    pub async fn tool_list_rooms(&self, wing: Option<String>) -> Result<Value, String> {
        let room_counts = self
            .app
            .store
            .room_counts()
            .await
            .map_err(|error| error.to_string())?;
        let mut rooms = BTreeMap::<String, usize>::new();
        for room in room_counts {
            if wing.as_ref().is_none_or(|selected| selected == &room.wing) {
                *rooms.entry(room.room).or_insert(0) += room.total_drawers;
            }
        }
        Ok(json!({ "wing": wing.unwrap_or_else(|| "all".to_owned()), "rooms": rooms }))
    }

    pub async fn tool_get_taxonomy(&self) -> Result<Value, String> {
        let room_counts = self
            .app
            .store
            .room_counts()
            .await
            .map_err(|error| error.to_string())?;
        let mut taxonomy = BTreeMap::<String, BTreeMap<String, usize>>::new();
        for room in room_counts {
            taxonomy
                .entry(room.wing)
                .or_default()
                .insert(room.room, room.total_drawers);
        }
        Ok(json!({ "taxonomy": taxonomy }))
    }

    pub fn tool_get_aaak_spec(&self) -> Value {
        json!({ "aaak_spec": AAAK_SPEC })
    }

    pub async fn tool_search(
        &self,
        query: String,
        limit: usize,
        wing: Option<String>,
        room: Option<String>,
        as_of: Option<String>,
    ) -> Result<Value, String> {
        let mut search = SearchQuery::new(query.clone());
        search.limit = limit;
        search.wing = wing.clone();
        search.room = room.clone();
        search.as_of = as_of.clone();
        let hits = self
            .app
            .store
            .search(search)
            .await
            .map_err(|error| error.to_string())?;

        let results = hits
            .into_iter()
            .map(|hit| {
                json!({
                    "text": hit.drawer.content,
                    "wing": hit.drawer.metadata.wing,
                    "room": hit.drawer.metadata.room,
                    "content_kind": hit.drawer.metadata.content_kind.to_string(),
                    "source_file": hit.drawer.metadata.source_file.as_deref().and_then(file_name).unwrap_or("?"),
                    "relevance": round3(hit.relevance),
                    "similarity": round3(hit.score),
                })
            })
            .collect::<Vec<_>>();

        Ok(json!({
            "query": query,
            "filters": {"wing": wing, "room": room, "as_of": as_of},
            "results": results,
        }))
    }

    pub async fn tool_check_duplicate(
        &self,
        content: String,
        threshold: f32,
    ) -> Result<Value, String> {
        let mut query = SearchQuery::new(content.clone());
        query.limit = 5;
        let hits = self
            .app
            .store
            .search(query)
            .await
            .map_err(|error| error.to_string())?;

        let matches = hits
            .into_iter()
            .filter(|hit| hit.score >= threshold)
            .map(|hit| {
                json!({
                    "id": hit.drawer.id,
                    "wing": hit.drawer.metadata.wing,
                    "room": hit.drawer.metadata.room,
                    "similarity": round3(hit.score),
                    "content": excerpt(&hit.drawer.content, 200),
                })
            })
            .collect::<Vec<_>>();

        Ok(json!({
            "is_duplicate": !matches.is_empty(),
            "matches": matches,
        }))
    }

    pub async fn tool_add_drawer(
        &self,
        wing: String,
        room: String,
        content: String,
        source_file: Option<String>,
        added_by: String,
        content_kind: ContentKind,
    ) -> Result<Value, String> {
        let duplicate = self.tool_check_duplicate(content.clone(), 0.9).await?;
        if duplicate
            .get("is_duplicate")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Ok(json!({
                "success": false,
                "reason": "duplicate",
                "matches": duplicate.get("matches").cloned().unwrap_or_else(|| json!([])),
            }));
        }

        let drawer_id = format!("drawer_{}_{}_{}", wing, room, Uuid::now_v7().simple());
        let filed_at = Utc::now().to_rfc3339();
        let retrieval_text = retrieval_text_for_content(
            content_kind,
            RetrievalContext {
                path: source_file.as_deref(),
                wing: &wing,
                room: &room,
                agent: &added_by,
                filed_at: Some(&filed_at),
            },
            &content,
            &content,
        );
        let drawer = Drawer {
            id: drawer_id.clone(),
            content,
            retrieval_text,
            metadata: DrawerMetadata {
                content_kind,
                wing: wing.clone(),
                room: room.clone(),
                source_file,
                chunk_index: 0,
                added_by,
                filed_at: Some(filed_at),
            },
        };
        self.app
            .store
            .add_drawer(drawer)
            .await
            .map_err(|error| error.to_string())?;

        Ok(json!({
            "success": true,
            "drawer_id": drawer_id,
            "wing": wing,
            "room": room,
            "content_kind": content_kind.to_string(),
        }))
    }

    pub async fn tool_delete_drawer(&self, drawer_id: String) -> Result<Value, String> {
        let deleted = self
            .app
            .store
            .delete_drawer(&drawer_id)
            .await
            .map_err(|error| error.to_string())?;

        if deleted {
            Ok(json!({"success": true, "drawer_id": drawer_id}))
        } else {
            Ok(json!({"success": false, "error": format!("Drawer not found: {drawer_id}")}))
        }
    }

    pub async fn tool_delete_wing(&self, wing: String) -> Result<Value, String> {
        let count = self
            .app
            .store
            .delete_wing(&wing)
            .await
            .map_err(|error| error.to_string())?;

        Ok(json!({
            "success": true,
            "wing": wing,
            "deleted_drawers": count,
        }))
    }

    async fn run_graph_blocking<T, F>(&self, operation: F) -> Result<T, String>
    where
        T: Send + 'static,
        F: FnOnce(KnowledgeGraph) -> mempalace_core::Result<T> + Send + 'static,
    {
        let graph = self.app.graph.clone();
        tokio::task::spawn_blocking(move || operation(graph))
            .await
            .map_err(|error| format!("knowledge graph task failed: {error}"))?
            .map_err(|error| error.to_string())
    }

    pub async fn tool_kg_query(
        &self,
        entity: String,
        as_of: Option<String>,
        direction: String,
    ) -> Result<Value, String> {
        let direction = normalize_direction(&direction);
        let query_entity = entity.clone();
        let query_as_of = as_of.clone();
        let facts = self
            .run_graph_blocking(move |graph| {
                graph.query_entity(&query_entity, query_as_of.as_deref(), &direction)
            })
            .await?;
        let count = facts.len();
        Ok(json!({
            "entity": entity,
            "as_of": as_of,
            "facts": facts,
            "count": count,
        }))
    }

    pub async fn tool_kg_add(
        &self,
        subject: String,
        predicate: String,
        object: String,
        valid_from: Option<String>,
        source_closet: Option<String>,
    ) -> Result<Value, String> {
        let fact = format!("{subject} -> {predicate} -> {object}");
        let triple_id = self
            .run_graph_blocking(move |graph| {
                graph.add_triple(
                    &subject,
                    &predicate,
                    &object,
                    valid_from.as_deref(),
                    None,
                    1.0,
                    source_closet.as_deref(),
                    None,
                )
            })
            .await?;

        Ok(json!({
            "success": true,
            "triple_id": triple_id,
            "fact": fact,
        }))
    }

    pub async fn tool_kg_invalidate(
        &self,
        subject: String,
        predicate: String,
        object: String,
        ended: Option<String>,
    ) -> Result<Value, String> {
        let fact = format!("{subject} -> {predicate} -> {object}");
        let ended_label = ended.clone().unwrap_or_else(|| "today".to_owned());
        self.run_graph_blocking(move |graph| {
            graph.invalidate(&subject, &predicate, &object, ended.as_deref())
        })
        .await?;
        Ok(json!({
            "success": true,
            "fact": fact,
            "ended": ended_label,
        }))
    }

    pub async fn tool_kg_timeline(&self, entity: Option<String>) -> Result<Value, String> {
        let entity_label = entity.clone().unwrap_or_else(|| "all".to_owned());
        let timeline = self
            .run_graph_blocking(move |graph| graph.timeline(entity.as_deref()))
            .await?;
        let count = timeline.len();
        Ok(json!({
            "entity": entity_label,
            "timeline": timeline,
            "count": count,
        }))
    }

    pub async fn tool_kg_stats(&self) -> Result<Value, String> {
        let stats = self.run_graph_blocking(|graph| graph.stats()).await?;
        serde_json::to_value(stats).map_err(|error| error.to_string())
    }

    pub async fn tool_diary_write(
        &self,
        agent_name: String,
        entry: String,
        topic: String,
    ) -> Result<Value, String> {
        let wing = format!("wing_{}", slugify(&agent_name));
        let now = Utc::now();
        let entry_id = format!("diary_{}_{}", wing, Uuid::now_v7().simple());
        let source_file = format!("diary/{topic}");
        let filed_at = now.to_rfc3339();
        let retrieval_text = retrieval_text_for_content(
            ContentKind::Diary,
            RetrievalContext {
                path: Some(&source_file),
                wing: &wing,
                room: &topic,
                agent: &agent_name,
                filed_at: Some(&filed_at),
            },
            &entry,
            &entry,
        );
        let drawer = Drawer {
            id: entry_id.clone(),
            content: entry,
            retrieval_text,
            metadata: DrawerMetadata {
                content_kind: ContentKind::Diary,
                wing: wing.clone(),
                room: "diary".to_owned(),
                source_file: Some(source_file),
                chunk_index: 0,
                added_by: agent_name.clone(),
                filed_at: Some(filed_at),
            },
        };
        self.app
            .store
            .add_drawer(drawer)
            .await
            .map_err(|error| error.to_string())?;

        Ok(json!({
            "success": true,
            "entry_id": entry_id,
            "agent": agent_name,
            "topic": topic,
            "timestamp": now.to_rfc3339(),
        }))
    }

    pub async fn tool_diary_read(
        &self,
        agent_name: String,
        last_n: usize,
    ) -> Result<Value, String> {
        let wing = format!("wing_{}", slugify(&agent_name));
        let (drawers, total) = self
            .app
            .store
            .diary_drawers(&wing, last_n)
            .await
            .map_err(|error| error.to_string())?;
        Ok(diary_read_response(agent_name, drawers, total))
    }

    pub async fn tool_traverse(
        &self,
        start_room: String,
        max_hops: usize,
    ) -> Result<Value, String> {
        let (nodes, _) = self.build_graph().await?;
        Ok(traverse_graph(&nodes, &start_room, max_hops))
    }

    pub async fn tool_find_tunnels(
        &self,
        wing_a: Option<String>,
        wing_b: Option<String>,
    ) -> Result<Value, String> {
        let (nodes, _) = self.build_graph().await?;
        Ok(find_tunnels_in_graph(
            nodes,
            wing_a.as_deref(),
            wing_b.as_deref(),
        ))
    }

    pub async fn tool_graph_stats(&self) -> Result<Value, String> {
        let (nodes, total_edges) = self.build_graph().await?;
        Ok(graph_stats_from_graph(&nodes, total_edges))
    }

    async fn build_graph(&self) -> Result<(BTreeMap<String, GraphNode>, usize), String> {
        let summaries = self
            .app
            .store
            .room_graph_summaries()
            .await
            .map_err(|error| error.to_string())?;
        Ok(build_graph_from_summaries(summaries))
    }
}

fn status_response(
    total_drawers: usize,
    wings: BTreeMap<String, usize>,
    rooms: BTreeMap<String, usize>,
    palace_root: &Path,
    health: StoreHealth,
) -> Value {
    let mut payload = json!({
        "total_drawers": total_drawers,
        "wings": wings,
        "rooms": rooms,
        "palace_path": palace_root.display().to_string(),
        "protocol": PALACE_PROTOCOL,
        "aaak_dialect": AAAK_SPEC,
        "embedding_model": health.embedding_model,
        "configured_model": health.configured_model,
        "embedding_dim": health.embedding_dim,
        "embedding_representation": health.embedding_representation,
        "mismatched_embedding_rows": health.mismatched_embedding_rows,
        "vector_cache_enabled": health.vector_cache_enabled,
        "vector_cache_rows": health.vector_cache_rows,
    });
    if health.mismatched_embedding_rows > 0
        && let Some(object) = payload.as_object_mut()
    {
        object.insert(
            "warning".to_owned(),
            json!(format!(
                "{} drawer(s) have mismatched embedding dimensions; run `mempalace-rs remine --mismatched` to repair them.",
                health.mismatched_embedding_rows
            )),
        );
    }
    payload
}

fn diary_read_response(agent_name: String, drawers: Vec<Drawer>, total: usize) -> Value {
    let entries = drawers
        .into_iter()
        .map(|drawer| {
            json!({
                "date": drawer.metadata.filed_at.as_deref().map(short_date).unwrap_or_default(),
                "timestamp": drawer.metadata.filed_at,
                "topic": drawer.metadata.source_file.as_deref().and_then(diary_topic).unwrap_or("general"),
                "content": drawer.content,
            })
        })
        .collect::<Vec<_>>();
    let showing = entries.len();

    json!({
        "agent": agent_name,
        "entries": entries,
        "total": total,
        "showing": showing,
    })
}

fn build_graph_from_summaries(
    summaries: Vec<RoomGraphSummary>,
) -> (BTreeMap<String, GraphNode>, usize) {
    let mut nodes = BTreeMap::<String, GraphNode>::new();

    for summary in summaries {
        if summary.room.is_empty() || summary.room == "general" {
            continue;
        }
        let node = nodes.entry(summary.room).or_default();
        node.wings.insert(summary.wing);
        if let Some(date) = summary.latest_date.as_deref() {
            let short = short_date(date);
            if !short.is_empty()
                && node
                    .latest_date
                    .as_deref()
                    .is_none_or(|current| short.as_str() > current)
            {
                node.latest_date = Some(short);
            }
        }
        node.count += summary.count;
    }

    let mut total_edges = 0usize;
    for data in nodes.values() {
        let wings = data.wings.len();
        if wings >= 2 {
            total_edges += wings * (wings - 1) / 2;
        }
    }

    (nodes, total_edges)
}

fn traverse_graph(nodes: &BTreeMap<String, GraphNode>, start_room: &str, max_hops: usize) -> Value {
    let Some(start) = nodes.get(start_room) else {
        return json!({
            "error": format!("Room '{start_room}' not found"),
            "suggestions": fuzzy_match(start_room, nodes),
        });
    };

    let mut wing_to_rooms = BTreeMap::<&str, Vec<&str>>::new();
    for (room, data) in nodes {
        for wing in &data.wings {
            wing_to_rooms
                .entry(wing.as_str())
                .or_default()
                .push(room.as_str());
        }
    }

    let mut visited = HashSet::from([start_room]);
    let mut results = vec![json!({
        "room": start_room,
        "wings": start.wings.iter().cloned().collect::<Vec<_>>(),
        "halls": start.halls.iter().cloned().collect::<Vec<_>>(),
        "count": start.count,
        "hop": 0,
    })];

    let mut frontier = VecDeque::from([(start_room, 0usize)]);
    while let Some((current_room, depth)) = frontier.pop_front() {
        if depth >= max_hops {
            continue;
        }

        let Some(current) = nodes.get(current_room) else {
            continue;
        };
        let mut neighbor_shared = BTreeMap::<&str, Vec<&str>>::new();
        for wing in &current.wings {
            let Some(neighbors) = wing_to_rooms.get(wing.as_str()) else {
                continue;
            };
            for &room in neighbors {
                if visited.contains(room) {
                    continue;
                }
                neighbor_shared.entry(room).or_default().push(wing.as_str());
            }
        }

        for (room, shared) in neighbor_shared {
            let Some(data) = nodes.get(room) else {
                continue;
            };
            visited.insert(room);
            results.push(json!({
                "room": room,
                "wings": data.wings.iter().cloned().collect::<Vec<_>>(),
                "halls": data.halls.iter().cloned().collect::<Vec<_>>(),
                "count": data.count,
                "hop": depth + 1,
                "connected_via": shared,
            }));
            if depth + 1 < max_hops {
                frontier.push_back((room, depth + 1));
            }
        }
    }

    results.sort_by_key(|value| {
        (
            value.get("hop").and_then(Value::as_u64).unwrap_or(0),
            std::cmp::Reverse(value.get("count").and_then(Value::as_u64).unwrap_or(0)),
        )
    });
    json!(results)
}

fn find_tunnels_in_graph(
    nodes: BTreeMap<String, GraphNode>,
    wing_a: Option<&str>,
    wing_b: Option<&str>,
) -> Value {
    let mut tunnels = Vec::new();

    for (room, data) in nodes {
        if data.wings.len() < 2 {
            continue;
        }
        if wing_a.is_some_and(|wing| !data.wings.contains(wing)) {
            continue;
        }
        if wing_b.is_some_and(|wing| !data.wings.contains(wing)) {
            continue;
        }

        tunnels.push(json!({
            "room": room,
            "wings": data.wings.into_iter().collect::<Vec<_>>(),
            "halls": data.halls.into_iter().collect::<Vec<_>>(),
            "count": data.count,
            "recent": data.latest_date.unwrap_or_default(),
        }));
    }

    tunnels.sort_by_key(|value| {
        std::cmp::Reverse(value.get("count").and_then(Value::as_u64).unwrap_or(0))
    });
    tunnels.truncate(50);
    json!(tunnels)
}

fn graph_stats_from_graph(nodes: &BTreeMap<String, GraphNode>, total_edges: usize) -> Value {
    let tunnel_rooms = nodes.values().filter(|data| data.wings.len() >= 2).count();
    let mut rooms_per_wing = BTreeMap::<String, usize>::new();
    let mut top_tunnels = Vec::new();

    for (room, data) in nodes {
        for wing in &data.wings {
            *rooms_per_wing.entry(wing.clone()).or_insert(0) += 1;
        }
        if data.wings.len() >= 2 {
            top_tunnels.push(json!({
                "room": room,
                "wings": data.wings.iter().cloned().collect::<Vec<_>>(),
                "count": data.count,
            }));
        }
    }

    top_tunnels.sort_by_key(|value| {
        std::cmp::Reverse(
            value
                .get("wings")
                .and_then(Value::as_array)
                .map(|wings| wings.len())
                .unwrap_or(0),
        )
    });
    top_tunnels.truncate(10);

    json!({
        "total_rooms": nodes.len(),
        "tunnel_rooms": tunnel_rooms,
        "total_edges": total_edges,
        "rooms_per_wing": rooms_per_wing,
        "top_tunnels": top_tunnels,
    })
}

fn background_session_sync_enabled(config: &AgentSessionsConfig) -> bool {
    config.sources.codex.enabled || config.sources.claude.enabled
}

async fn run_background_session_sync(
    store: &SqliteMemoryStore,
    config: &AgentSessionsConfig,
    backfill_notice_emitted: bool,
    cancel: &Arc<AtomicBool>,
) -> bool {
    match sync_agent_sessions_cancellable(
        store,
        config,
        AgentSessionSyncOptions {
            selection: AgentSessionSelection::All,
            dry_run: false,
            allow_initial_backfill: false,
        },
        Some(Arc::clone(cancel)),
    )
    .await
    {
        Ok(report) if report.lease_contended => false,
        Ok(report) if report.sources_needing_backfill > 0 => {
            if !backfill_notice_emitted {
                eprintln!(
                    "mempalace: {} agent-session source(s) need an initial `mempalace-rs sync agent-sessions` backfill",
                    report.sources_needing_backfill
                );
            }
            true
        }
        Ok(report)
            if report.drawers_written > 0
                || report.files_reconciled > 0
                || report.malformed_records > 0 =>
        {
            eprintln!(
                "mempalace: agent-session sync wrote {} drawers ({} appended, {} reconciled, {} malformed)",
                report.drawers_written,
                report.files_appended,
                report.files_reconciled,
                report.malformed_records
            );
            false
        }
        Ok(_) => false,
        Err(error) => {
            eprintln!("mempalace: agent-session background sync failed: {error}");
            false
        }
    }
}

#[tool_router]
impl McpServer {
    #[tool(description = "Palace overview - total drawers, wing and room counts")]
    async fn mempalace_status(&self) -> McpResult {
        self.tool_status().await.map(Json).map_err(internal_error)
    }

    #[tool(description = "List all wings with drawer counts")]
    async fn mempalace_list_wings(&self) -> McpResult {
        self.tool_list_wings()
            .await
            .map(Json)
            .map_err(internal_error)
    }

    #[tool(description = "List rooms within a wing (or all rooms if no wing given)")]
    async fn mempalace_list_rooms(
        &self,
        Parameters(request): Parameters<ListRoomsRequest>,
    ) -> McpResult {
        self.tool_list_rooms(request.wing)
            .await
            .map(Json)
            .map_err(internal_error)
    }

    #[tool(description = "Full taxonomy: wing -> room -> drawer count")]
    async fn mempalace_get_taxonomy(&self) -> McpResult {
        self.tool_get_taxonomy()
            .await
            .map(Json)
            .map_err(internal_error)
    }

    #[tool(
        description = "Get the AAAK dialect specification - the compressed memory format MemPalace uses."
    )]
    async fn mempalace_get_aaak_spec(&self) -> McpResult {
        Ok(Json(self.tool_get_aaak_spec()))
    }

    #[tool(
        description = "Content-aware hybrid semantic search using dense embeddings, bounded query views, optional temporal reference time, and indexed FTS5 ranking. Returns verbatim drawer content, content kind, fused relevance, and original-query cosine similarity."
    )]
    async fn mempalace_search(&self, Parameters(request): Parameters<SearchRequest>) -> McpResult {
        self.tool_search(
            request.query,
            request.limit.unwrap_or(5),
            request.wing,
            request.room,
            request.as_of,
        )
        .await
        .map(Json)
        .map_err(internal_error)
    }

    #[tool(description = "Check if content already exists in the palace before filing")]
    async fn mempalace_check_duplicate(
        &self,
        Parameters(request): Parameters<CheckDuplicateRequest>,
    ) -> McpResult {
        self.tool_check_duplicate(request.content, request.threshold.unwrap_or(0.9))
            .await
            .map(Json)
            .map_err(internal_error)
    }

    #[tool(description = "File verbatim content into the palace. Checks for duplicates first.")]
    async fn mempalace_add_drawer(
        &self,
        Parameters(request): Parameters<AddDrawerRequest>,
    ) -> McpResult {
        let content_kind = request
            .content_kind
            .as_deref()
            .unwrap_or("unknown")
            .parse::<ContentKind>()
            .map_err(invalid_params)?;
        self.tool_add_drawer(
            request.wing,
            request.room,
            request.content,
            request.source_file,
            request.added_by.unwrap_or_else(|| "mcp".to_owned()),
            content_kind,
        )
        .await
        .map(Json)
        .map_err(internal_error)
    }

    #[tool(description = "Delete a drawer by ID. Irreversible.")]
    async fn mempalace_delete_drawer(
        &self,
        Parameters(request): Parameters<DeleteDrawerRequest>,
    ) -> McpResult {
        self.tool_delete_drawer(request.drawer_id)
            .await
            .map(Json)
            .map_err(internal_error)
    }

    #[tool(description = "Delete an entire wing and all its drawers. Irreversible.")]
    async fn mempalace_delete_wing(
        &self,
        Parameters(request): Parameters<DeleteWingRequest>,
    ) -> McpResult {
        self.tool_delete_wing(request.wing)
            .await
            .map(Json)
            .map_err(internal_error)
    }

    #[tool(description = "Query the knowledge graph for an entity's relationships.")]
    async fn mempalace_kg_query(
        &self,
        Parameters(request): Parameters<KgQueryRequest>,
    ) -> McpResult {
        self.tool_kg_query(
            request.entity,
            request.as_of,
            request.direction.unwrap_or_else(|| "both".to_owned()),
        )
        .await
        .map(Json)
        .map_err(internal_error)
    }

    #[tool(description = "Add a fact to the knowledge graph.")]
    async fn mempalace_kg_add(&self, Parameters(request): Parameters<KgAddRequest>) -> McpResult {
        self.tool_kg_add(
            request.subject,
            request.predicate,
            request.object,
            request.valid_from,
            request.source_closet,
        )
        .await
        .map(Json)
        .map_err(internal_error)
    }

    #[tool(description = "Mark a fact as no longer true.")]
    async fn mempalace_kg_invalidate(
        &self,
        Parameters(request): Parameters<KgInvalidateRequest>,
    ) -> McpResult {
        self.tool_kg_invalidate(
            request.subject,
            request.predicate,
            request.object,
            request.ended,
        )
        .await
        .map(Json)
        .map_err(internal_error)
    }

    #[tool(description = "Chronological timeline of facts.")]
    async fn mempalace_kg_timeline(
        &self,
        Parameters(request): Parameters<KgTimelineRequest>,
    ) -> McpResult {
        self.tool_kg_timeline(request.entity)
            .await
            .map(Json)
            .map_err(internal_error)
    }

    #[tool(description = "Knowledge graph overview.")]
    async fn mempalace_kg_stats(&self) -> McpResult {
        self.tool_kg_stats().await.map(Json).map_err(internal_error)
    }

    #[tool(description = "Write to your personal agent diary in AAAK format.")]
    async fn mempalace_diary_write(
        &self,
        Parameters(request): Parameters<DiaryWriteRequest>,
    ) -> McpResult {
        self.tool_diary_write(
            request.agent_name,
            request.entry,
            request.topic.unwrap_or_else(|| "general".to_owned()),
        )
        .await
        .map(Json)
        .map_err(internal_error)
    }

    #[tool(description = "Read your recent diary entries (in AAAK).")]
    async fn mempalace_diary_read(
        &self,
        Parameters(request): Parameters<DiaryReadRequest>,
    ) -> McpResult {
        self.tool_diary_read(request.agent_name, request.last_n.unwrap_or(10))
            .await
            .map(Json)
            .map_err(internal_error)
    }

    #[tool(description = "Walk the palace graph from a room.")]
    async fn mempalace_traverse(
        &self,
        Parameters(request): Parameters<TraverseRequest>,
    ) -> McpResult {
        self.tool_traverse(request.start_room, request.max_hops.unwrap_or(2))
            .await
            .map(Json)
            .map_err(internal_error)
    }

    #[tool(description = "Find rooms that bridge two wings.")]
    async fn mempalace_find_tunnels(
        &self,
        Parameters(request): Parameters<FindTunnelsRequest>,
    ) -> McpResult {
        self.tool_find_tunnels(request.wing_a, request.wing_b)
            .await
            .map(Json)
            .map_err(internal_error)
    }

    #[tool(description = "Palace graph overview.")]
    async fn mempalace_graph_stats(&self) -> McpResult {
        self.tool_graph_stats()
            .await
            .map(Json)
            .map_err(internal_error)
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for McpServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_instructions(PALACE_PROTOCOL)
            .with_server_info(Implementation::new("mempalace", env!("CARGO_PKG_VERSION")))
    }
}

fn internal_error(message: impl ToString) -> ErrorData {
    ErrorData::internal_error(message.to_string(), None)
}

fn invalid_params(message: impl ToString) -> ErrorData {
    ErrorData::invalid_params(message.to_string(), None)
}

fn file_name(path: &str) -> Option<&str> {
    Path::new(path).file_name().and_then(|name| name.to_str())
}

fn normalize_direction(direction: &str) -> String {
    match direction {
        "outgoing" | "incoming" | "both" => direction.to_owned(),
        _ => "both".to_owned(),
    }
}

fn short_date(value: &str) -> String {
    value.chars().take(10).collect()
}

fn diary_topic(path: &str) -> Option<&str> {
    path.strip_prefix("diary/").or(Some(path))
}

fn excerpt(content: &str, max_chars: usize) -> String {
    let compact = content.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.chars().count() <= max_chars {
        compact
    } else {
        format!("{}...", compact.chars().take(max_chars).collect::<String>())
    }
}

fn round3(value: f32) -> f32 {
    (value * 1000.0).round() / 1000.0
}

fn slugify(value: &str) -> String {
    value
        .to_lowercase()
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
        .collect::<String>()
        .trim_matches('_')
        .to_owned()
}

fn fuzzy_match(query: &str, nodes: &BTreeMap<String, GraphNode>) -> Vec<String> {
    let query = query.to_lowercase();
    let mut matches = nodes
        .keys()
        .filter_map(|room| {
            if room.contains(&query) {
                Some((room.clone(), 1.0f32))
            } else if query
                .split('-')
                .any(|word| !word.is_empty() && room.contains(word))
            {
                Some((room.clone(), 0.5))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    matches.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    matches.into_iter().take(5).map(|(room, _)| room).collect()
}

#[cfg(test)]
mod tests {
    use super::{
        GraphNode, McpServer, background_session_sync_enabled, build_graph_from_summaries,
        diary_read_response, diary_topic, excerpt, find_tunnels_in_graph, fuzzy_match,
        graph_stats_from_graph, slugify, status_response, traverse_graph,
    };
    use mempalace_core::{
        AgentSessionsConfig, ContentKind, Drawer, DrawerMetadata, RoomGraphSummary, StoreHealth,
    };
    use serde_json::json;
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::Path;
    use std::time::Duration;
    use tempfile::tempdir;

    #[test]
    fn slugify_normalizes_agent_names() {
        assert_eq!(slugify("Codex Agent"), "codex_agent");
    }

    #[test]
    fn background_session_sync_requires_an_enabled_source() {
        let mut config = AgentSessionsConfig::default();
        assert!(!background_session_sync_enabled(&config));

        config.sources.codex.enabled = true;
        assert!(background_session_sync_enabled(&config));
    }

    #[tokio::test]
    async fn background_session_sync_runs_after_construction_and_can_finish_once() {
        let tmp = tempdir().unwrap();
        let palace = tmp.path().join("palace");
        let mut server = McpServer::open_with_palace_and_model(
            Some(palace),
            Some(
                tmp.path()
                    .join("missing-model")
                    .to_string_lossy()
                    .to_string(),
            ),
        )
        .await
        .unwrap();
        server.app.agent_sessions.sources.codex.enabled = true;
        server.app.agent_sessions.sources.codex.path = Some(tmp.path().join("missing-sessions"));
        server.app.agent_sessions.sync_on_start = true;
        server.app.agent_sessions.interval_seconds = 0;

        let handle = server
            .spawn_background_session_sync()
            .expect("enabled source should create a background task");
        tokio::time::timeout(Duration::from_secs(1), handle.task)
            .await
            .expect("run-once background sync must not block the server")
            .unwrap();
    }

    #[tokio::test]
    async fn background_session_sync_stops_cooperatively_on_shutdown() {
        let tmp = tempdir().unwrap();
        let palace = tmp.path().join("palace");
        let mut server = McpServer::open_with_palace_and_model(
            Some(palace),
            Some(
                tmp.path()
                    .join("missing-model")
                    .to_string_lossy()
                    .to_string(),
            ),
        )
        .await
        .unwrap();
        server.app.agent_sessions.sources.codex.enabled = true;
        server.app.agent_sessions.sources.codex.path = Some(tmp.path().join("missing-sessions"));
        server.app.agent_sessions.sync_on_start = false;
        server.app.agent_sessions.interval_seconds = 3600;

        let handle = server
            .spawn_background_session_sync()
            .expect("enabled source should create a background task");
        let start = std::time::Instant::now();
        handle.shutdown(Duration::from_secs(2)).await;
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "cooperative shutdown should wake and finish immediately"
        );
    }

    #[tokio::test]
    async fn tool_status_reports_health_fields_on_empty_store() {
        let tmp = tempdir().unwrap();
        let palace = tmp.path().join("palace");
        let server =
            McpServer::open_with_palace_and_model(Some(palace), Some("custom-model".to_owned()))
                .await
                .unwrap();

        let status = server.tool_status().await.unwrap();
        assert_eq!(status["total_drawers"], 0);
        assert_eq!(status["configured_model"], "custom-model");
        assert_eq!(status["mismatched_embedding_rows"], 0);
        assert_eq!(status["vector_cache_enabled"], true);
        assert_eq!(status["vector_cache_rows"], 0);
        assert!(status.get("embedding_model").is_some());
        assert!(status.get("embedding_dim").is_some());
        assert!(status.get("embedding_representation").is_some());
        assert!(status.get("warning").is_none());
    }

    #[test]
    fn status_response_emits_warning_when_mismatched_rows_exist() {
        let health = StoreHealth {
            embedding_model: Some("model-a".to_owned()),
            configured_model: "model-a".to_owned(),
            embedding_dim: Some(256),
            embedding_representation: Some("content-kind-v3".to_owned()),
            mismatched_embedding_rows: 3,
            vector_cache_enabled: true,
            vector_cache_rows: 12,
        };
        let payload = status_response(
            15,
            BTreeMap::from([("proj".to_owned(), 15)]),
            BTreeMap::from([("src".to_owned(), 15)]),
            Path::new("/tmp/palace"),
            health,
        );
        assert_eq!(payload["embedding_model"], "model-a");
        assert_eq!(payload["configured_model"], "model-a");
        assert_eq!(payload["embedding_dim"], 256);
        assert_eq!(payload["embedding_representation"], "content-kind-v3");
        assert_eq!(payload["mismatched_embedding_rows"], 3);
        assert_eq!(payload["vector_cache_enabled"], true);
        assert_eq!(payload["vector_cache_rows"], 12);
        let warning = payload["warning"].as_str().unwrap();
        assert!(warning.contains("remine --mismatched"));
        assert!(warning.contains("3"));
    }

    #[test]
    fn graph_helpers_handle_bfs_hops_tunnels_and_stats() {
        let summaries = vec![
            RoomGraphSummary {
                room: "general".to_owned(),
                wing: "w1".to_owned(),
                count: 99,
                latest_date: Some("2026-04-01".to_owned()),
            },
            RoomGraphSummary {
                room: "auth".to_owned(),
                wing: "w1".to_owned(),
                count: 4,
                latest_date: Some("2026-02-01T10:00:00Z".to_owned()),
            },
            RoomGraphSummary {
                room: "bridge".to_owned(),
                wing: "w1".to_owned(),
                count: 2,
                latest_date: Some("2026-01-15".to_owned()),
            },
            RoomGraphSummary {
                room: "bridge".to_owned(),
                wing: "w2".to_owned(),
                count: 3,
                latest_date: Some("2026-03-10T12:00:00Z".to_owned()),
            },
            RoomGraphSummary {
                room: "billing".to_owned(),
                wing: "w2".to_owned(),
                count: 5,
                latest_date: Some("2026-03-01".to_owned()),
            },
            RoomGraphSummary {
                room: "bridge".to_owned(),
                wing: "w3".to_owned(),
                count: 1,
                latest_date: Some("2026-02-20".to_owned()),
            },
        ];

        let (nodes, total_edges) = build_graph_from_summaries(summaries);
        assert_eq!(nodes.len(), 3);
        assert_eq!(total_edges, 3); // bridge spans w1, w2, w3 => 3 * 2 / 2

        let traversed = traverse_graph(&nodes, "auth", 2);
        assert_eq!(
            traversed,
            json!([
                {
                    "room": "auth",
                    "wings": ["w1"],
                    "halls": [],
                    "count": 4,
                    "hop": 0,
                },
                {
                    "room": "bridge",
                    "wings": ["w1", "w2", "w3"],
                    "halls": [],
                    "count": 6,
                    "hop": 1,
                    "connected_via": ["w1"],
                },
                {
                    "room": "billing",
                    "wings": ["w2"],
                    "halls": [],
                    "count": 5,
                    "hop": 2,
                    "connected_via": ["w2"],
                },
            ])
        );

        let missing = traverse_graph(&nodes, "bri", 2);
        assert!(missing["error"].as_str().unwrap().contains("not found"));
        assert_eq!(missing["suggestions"], json!(["bridge"]));

        let stats = graph_stats_from_graph(&nodes, total_edges);
        assert_eq!(stats["total_rooms"], 3);
        assert_eq!(stats["tunnel_rooms"], 1);
        assert_eq!(stats["total_edges"], 3);
        assert_eq!(stats["rooms_per_wing"], json!({"w1": 2, "w2": 2, "w3": 1}));

        let tunnels = find_tunnels_in_graph(nodes, Some("w1"), Some("w2"));
        assert_eq!(tunnels.as_array().unwrap().len(), 1);
        assert_eq!(tunnels[0]["room"], "bridge");
        assert_eq!(tunnels[0]["count"], 6);
        assert_eq!(tunnels[0]["recent"], "2026-03-10");
    }

    #[test]
    fn diary_read_response_formats_entries_and_total() {
        let drawers = vec![Drawer {
            id: "d2".to_owned(),
            content: "newest".to_owned(),
            retrieval_text: None,
            metadata: DrawerMetadata {
                content_kind: ContentKind::Diary,
                wing: "wing_codex".to_owned(),
                room: "diary".to_owned(),
                source_file: Some("diary/release".to_owned()),
                chunk_index: 0,
                added_by: "codex".to_owned(),
                filed_at: Some("2026-04-02T08:00:00Z".to_owned()),
            },
        }];

        let response = diary_read_response("codex".to_owned(), drawers, 5);
        assert_eq!(response["agent"], "codex");
        assert_eq!(response["total"], 5);
        assert_eq!(response["showing"], 1);
        assert_eq!(response["entries"][0]["date"], "2026-04-02");
        assert_eq!(response["entries"][0]["topic"], "release");
        assert_eq!(response["entries"][0]["content"], "newest");
    }

    #[tokio::test]
    async fn tool_kg_operations_run_via_spawn_blocking() {
        let tmp = tempdir().unwrap();
        let palace = tmp.path().join("palace");
        let server =
            McpServer::open_with_palace_and_model(Some(palace), Some("missing-model".to_owned()))
                .await
                .unwrap();

        let added = server
            .tool_kg_add(
                "Alice".to_owned(),
                "works_on".to_owned(),
                "MemPalace".to_owned(),
                Some("2026-01-01".to_owned()),
                None,
            )
            .await
            .unwrap();
        assert_eq!(added["success"], true);

        let queried = server
            .tool_kg_query(
                "Alice".to_owned(),
                Some("2026-02-01".to_owned()),
                "both".to_owned(),
            )
            .await
            .unwrap();
        assert_eq!(queried["count"], 1);

        let timeline = server
            .tool_kg_timeline(Some("Alice".to_owned()))
            .await
            .unwrap();
        assert_eq!(timeline["count"], 1);

        let stats = server.tool_kg_stats().await.unwrap();
        assert_eq!(stats["current_facts"], 1);

        let invalidated = server
            .tool_kg_invalidate(
                "Alice".to_owned(),
                "works_on".to_owned(),
                "MemPalace".to_owned(),
                Some("2026-03-01".to_owned()),
            )
            .await
            .unwrap();
        assert_eq!(invalidated["success"], true);
        assert_eq!(invalidated["ended"], "2026-03-01");

        let stats_after = server.tool_kg_stats().await.unwrap();
        assert_eq!(stats_after["current_facts"], 0);
        assert_eq!(stats_after["expired_facts"], 1);
    }

    #[test]
    fn fuzzy_match_prefers_substrings() {
        let mut nodes = BTreeMap::new();
        nodes.insert(
            "chromadb-setup".to_owned(),
            GraphNode {
                wings: BTreeSet::new(),
                halls: BTreeSet::new(),
                latest_date: None,
                count: 1,
            },
        );
        assert_eq!(
            fuzzy_match("chroma", &nodes),
            vec!["chromadb-setup".to_owned()]
        );
    }

    #[test]
    fn helper_functions_trim_diary_and_excerpt() {
        assert_eq!(diary_topic("diary/general"), Some("general"));
        assert!(excerpt("a b c d e f", 3).ends_with("..."));
    }

    #[test]
    fn exported_tool_names_keep_mempalace_prefix() {
        let tools = McpServer::tool_router().list_all();
        let names = tools
            .iter()
            .map(|tool| tool.name.as_ref())
            .collect::<Vec<_>>();

        assert_eq!(
            names,
            vec![
                "mempalace_add_drawer",
                "mempalace_check_duplicate",
                "mempalace_delete_drawer",
                "mempalace_delete_wing",
                "mempalace_diary_read",
                "mempalace_diary_write",
                "mempalace_find_tunnels",
                "mempalace_get_aaak_spec",
                "mempalace_get_taxonomy",
                "mempalace_graph_stats",
                "mempalace_kg_add",
                "mempalace_kg_invalidate",
                "mempalace_kg_query",
                "mempalace_kg_stats",
                "mempalace_kg_timeline",
                "mempalace_list_rooms",
                "mempalace_list_wings",
                "mempalace_search",
                "mempalace_status",
                "mempalace_traverse",
            ]
        );
    }
}

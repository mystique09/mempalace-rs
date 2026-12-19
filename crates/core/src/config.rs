use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::{
    error::{MempalaceError, Result},
    knowledge_graph::DEFAULT_KG_FILENAME,
};

pub const DEFAULT_COLLECTION_NAME: &str = "mempalace_drawers";
pub const DEFAULT_PALACE_PATH_SUFFIX: &str = ".mempalace/palace";

fn default_true() -> bool {
    true
}

fn default_sync_interval_seconds() -> u64 {
    60
}

fn default_codex_wing() -> String {
    "codex-sessions".to_owned()
}

fn default_claude_wing() -> String {
    "claude-sessions".to_owned()
}

fn default_claude_memory_wing() -> String {
    "claude-memory".to_owned()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodexSessionSourceConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub path: Option<PathBuf>,
    #[serde(default = "default_codex_wing")]
    pub wing: String,
}

impl Default for CodexSessionSourceConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            path: None,
            wing: default_codex_wing(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClaudeSessionSourceConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub path: Option<PathBuf>,
    #[serde(default = "default_claude_wing")]
    pub wing: String,
    #[serde(default = "default_true")]
    pub include_memory: bool,
    #[serde(default = "default_claude_memory_wing")]
    pub memory_wing: String,
}

impl Default for ClaudeSessionSourceConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            path: None,
            wing: default_claude_wing(),
            include_memory: true,
            memory_wing: default_claude_memory_wing(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AgentSessionSourcesConfig {
    #[serde(default)]
    pub codex: CodexSessionSourceConfig,
    #[serde(default)]
    pub claude: ClaudeSessionSourceConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentSessionsConfig {
    #[serde(default = "default_true")]
    pub sync_on_start: bool,
    #[serde(default = "default_sync_interval_seconds")]
    pub interval_seconds: u64,
    #[serde(default)]
    pub sources: AgentSessionSourcesConfig,
}

impl Default for AgentSessionsConfig {
    fn default() -> Self {
        Self {
            sync_on_start: true,
            interval_seconds: default_sync_interval_seconds(),
            sources: AgentSessionSourcesConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct FileConfig {
    #[serde(default)]
    palace_path: Option<PathBuf>,
    #[serde(default)]
    collection_name: Option<String>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    topic_wings: Vec<String>,
    #[serde(default)]
    projects: Vec<String>,
    #[serde(default)]
    people_map: BTreeMap<String, String>,
    #[serde(default)]
    agent_sessions: AgentSessionsConfig,
}

#[derive(Debug, Clone)]
pub struct MempalaceConfig {
    config_dir: PathBuf,
    file_config: FileConfig,
}

impl MempalaceConfig {
    pub fn load() -> Result<Self> {
        Self::load_with_dir(Self::default_config_dir()?)
    }

    pub fn load_with_dir(config_dir: impl Into<PathBuf>) -> Result<Self> {
        let config_dir = config_dir.into();
        let config_path = config_dir.join("config.json");
        let mut file_config = match fs::read_to_string(&config_path) {
            Ok(raw) => serde_json::from_str(&raw)?,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => FileConfig::default(),
            Err(err) => return Err(err.into()),
        };

        let people_map_path = config_dir.join("people_map.json");
        match fs::read_to_string(&people_map_path) {
            Ok(raw) => file_config.people_map = serde_json::from_str(&raw)?,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }

        Ok(Self {
            config_dir,
            file_config,
        })
    }

    pub fn config_dir(&self) -> &Path {
        &self.config_dir
    }

    pub fn config_path(&self) -> PathBuf {
        self.config_dir.join("config.json")
    }

    pub fn people_map_path(&self) -> PathBuf {
        self.config_dir.join("people_map.json")
    }

    pub fn model_cache_path(&self) -> PathBuf {
        self.config_dir.join("models")
    }

    pub fn palace_path(&self) -> PathBuf {
        std::env::var_os("MEMPALACE_PALACE_PATH")
            .filter(|value| !value.is_empty())
            .or_else(|| std::env::var_os("MEMPAL_PALACE_PATH").filter(|value| !value.is_empty()))
            .map(PathBuf::from)
            .or_else(|| self.file_config.palace_path.clone())
            .unwrap_or_else(|| self.config_dir.join("palace"))
    }

    pub fn store_path(&self) -> PathBuf {
        Self::resolve_store_path(self.palace_path())
    }

    pub fn collection_name(&self) -> &str {
        self.file_config
            .collection_name
            .as_deref()
            .unwrap_or(DEFAULT_COLLECTION_NAME)
    }

    pub fn mode(&self) -> Option<&str> {
        self.file_config.mode.as_deref()
    }

    pub fn topic_wings(&self) -> &[String] {
        &self.file_config.topic_wings
    }

    pub fn projects(&self) -> &[String] {
        &self.file_config.projects
    }

    pub fn people_map(&self) -> &BTreeMap<String, String> {
        &self.file_config.people_map
    }

    pub fn agent_sessions(&self) -> &AgentSessionsConfig {
        &self.file_config.agent_sessions
    }

    pub fn knowledge_graph_path(&self) -> PathBuf {
        self.config_dir.join(DEFAULT_KG_FILENAME)
    }

    pub fn knowledge_graph_path_for_palace(palace_path: impl AsRef<Path>) -> PathBuf {
        palace_path.as_ref().join(DEFAULT_KG_FILENAME)
    }

    pub fn aaak_entities_path(&self) -> PathBuf {
        self.config_dir.join("aaak_entities.md")
    }

    pub fn critical_facts_path(&self) -> PathBuf {
        self.config_dir.join("critical_facts.md")
    }

    pub fn entity_registry_path(&self) -> PathBuf {
        self.config_dir.join("entity_registry.json")
    }

    pub fn init(&self) -> Result<PathBuf> {
        fs::create_dir_all(&self.config_dir)?;
        fs::create_dir_all(self.palace_path())?;
        fs::create_dir_all(self.store_path())?;
        fs::create_dir_all(self.model_cache_path())?;

        let config_path = self.config_path();
        if !config_path.exists() {
            let default_config = FileConfig {
                palace_path: Some(self.palace_path()),
                collection_name: Some(self.collection_name().to_owned()),
                mode: None,
                topic_wings: Vec::new(),
                projects: Vec::new(),
                people_map: BTreeMap::new(),
                agent_sessions: AgentSessionsConfig::default(),
            };

            let raw = serde_json::to_string_pretty(&default_config)?;
            fs::write(&config_path, raw)?;
        }

        Ok(config_path)
    }

    pub fn save_onboarding(
        &mut self,
        mode: String,
        topic_wings: Vec<String>,
        projects: Vec<String>,
    ) -> Result<PathBuf> {
        self.file_config.mode = Some(mode);
        self.file_config.topic_wings = topic_wings;
        self.file_config.projects = projects;

        fs::create_dir_all(&self.config_dir)?;
        let config_path = self.config_path();
        let raw = serde_json::to_string_pretty(&self.file_config)?;
        fs::write(&config_path, raw)?;
        Ok(config_path)
    }

    pub fn save_people_map(&mut self, people_map: BTreeMap<String, String>) -> Result<PathBuf> {
        self.file_config.people_map = people_map;
        fs::create_dir_all(&self.config_dir)?;
        let people_map_path = self.people_map_path();
        let raw = serde_json::to_string_pretty(&self.file_config.people_map)?;
        fs::write(&people_map_path, raw)?;
        Ok(people_map_path)
    }

    fn default_config_dir() -> Result<PathBuf> {
        dirs::home_dir()
            .map(|home| home.join(".mempalace"))
            .ok_or(MempalaceError::MissingHomeDirectory)
    }

    pub fn resolve_store_path(palace_path: impl Into<PathBuf>) -> PathBuf {
        palace_path.into()
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, sync::Mutex};

    use tempfile::tempdir;

    use super::{DEFAULT_KG_FILENAME, MempalaceConfig};

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn init_writes_default_config() {
        let _guard = ENV_LOCK.lock().unwrap();
        let tmp = tempdir().unwrap();
        let config_dir = tmp.path().join(".mempalace");
        let config = MempalaceConfig::load_with_dir(&config_dir).unwrap();

        let path = config.init().unwrap();

        assert!(path.exists());
        assert_eq!(config.palace_path(), config_dir.join("palace"));
        assert!(config.palace_path().exists());
        assert_eq!(config.model_cache_path(), config_dir.join("models"));
    }

    #[test]
    fn env_override_wins_and_ignores_empty_values() {
        let _guard = ENV_LOCK.lock().unwrap();
        let tmp = tempdir().unwrap();
        let env_path = tmp.path().join("from_env");
        let config_dir = tmp.path().join(".mempalace");
        let config = MempalaceConfig::load_with_dir(&config_dir).unwrap();

        unsafe {
            std::env::set_var("MEMPALACE_PALACE_PATH", "");
        }
        assert_eq!(config.palace_path(), config_dir.join("palace"));

        unsafe {
            std::env::set_var("MEMPALACE_PALACE_PATH", &env_path);
        }
        assert_eq!(config.palace_path(), env_path);

        unsafe {
            std::env::remove_var("MEMPALACE_PALACE_PATH");
        }
    }

    #[test]
    fn save_people_map_round_trips() {
        let tmp = tempdir().unwrap();
        let config_dir = tmp.path().join(".mempalace");
        let mut config = MempalaceConfig::load_with_dir(&config_dir).unwrap();

        let mut people_map = BTreeMap::new();
        people_map.insert("benji".to_owned(), "Benji".to_owned());
        config.save_people_map(people_map.clone()).unwrap();

        let loaded = MempalaceConfig::load_with_dir(config_dir).unwrap();
        assert_eq!(loaded.people_map(), &people_map);
        assert!(loaded.people_map_path().exists());
    }

    #[test]
    fn load_reads_legacy_people_map_file() {
        let tmp = tempdir().unwrap();
        let config_dir = tmp.path().join(".mempalace");
        std::fs::create_dir_all(&config_dir).unwrap();
        std::fs::write(
            config_dir.join("config.json"),
            r#"{"palace_path":"C:\\Users\\benji\\.mempalace\\palace","collection_name":"mempalace_drawers","topic_wings":["legacy"]}"#,
        )
        .unwrap();
        std::fs::write(config_dir.join("people_map.json"), r#"{"benji":"Benji"}"#).unwrap();

        let loaded = MempalaceConfig::load_with_dir(config_dir).unwrap();
        assert_eq!(loaded.people_map().get("benji"), Some(&"Benji".to_owned()));
    }

    #[test]
    fn resolve_store_path_returns_palace_path() {
        let tmp = tempdir().unwrap();
        let palace_path = tmp.path().join("palace");

        assert_eq!(
            MempalaceConfig::resolve_store_path(&palace_path),
            palace_path
        );
    }

    #[test]
    fn model_cache_lives_under_config_dir() {
        let tmp = tempdir().unwrap();
        let config_dir = tmp.path().join(".mempalace");
        let config = MempalaceConfig::load_with_dir(&config_dir).unwrap();

        assert_eq!(config.model_cache_path(), config_dir.join("models"));
    }

    #[test]
    fn knowledge_graph_path_for_palace_override_lives_under_palace_root() {
        let tmp = tempdir().unwrap();
        let palace_path = tmp.path().join("alternate-palace");

        assert_eq!(
            MempalaceConfig::knowledge_graph_path_for_palace(&palace_path),
            palace_path.join(DEFAULT_KG_FILENAME)
        );
    }

    #[test]
    fn save_onboarding_round_trips() {
        let tmp = tempdir().unwrap();
        let config_dir = tmp.path().join(".mempalace");
        let mut config = MempalaceConfig::load_with_dir(&config_dir).unwrap();

        config
            .save_onboarding(
                "combo".to_owned(),
                vec!["family".to_owned(), "projects".to_owned()],
                vec!["mempalace-rs".to_owned()],
            )
            .unwrap();

        let loaded = MempalaceConfig::load_with_dir(config_dir).unwrap();
        assert_eq!(loaded.mode(), Some("combo"));
        assert_eq!(loaded.topic_wings(), ["family", "projects"]);
        assert_eq!(loaded.projects(), ["mempalace-rs"]);
    }

    #[test]
    fn legacy_config_keeps_agent_session_sources_disabled() {
        let tmp = tempdir().unwrap();
        let config_dir = tmp.path().join(".mempalace");
        std::fs::create_dir_all(&config_dir).unwrap();
        std::fs::write(config_dir.join("config.json"), r#"{"mode":"combo"}"#).unwrap();

        let loaded = MempalaceConfig::load_with_dir(config_dir).unwrap();
        let sessions = loaded.agent_sessions();

        assert!(sessions.sync_on_start);
        assert_eq!(sessions.interval_seconds, 60);
        assert!(!sessions.sources.codex.enabled);
        assert!(!sessions.sources.claude.enabled);
    }

    #[test]
    fn configured_agent_session_sources_round_trip() {
        let tmp = tempdir().unwrap();
        let config_dir = tmp.path().join(".mempalace");
        std::fs::create_dir_all(&config_dir).unwrap();
        std::fs::write(
            config_dir.join("config.json"),
            r#"{
              "agent_sessions": {
                "sync_on_start": false,
                "interval_seconds": 30,
                "sources": {
                  "codex": {
                    "enabled": true,
                    "path": "/tmp/codex-sessions",
                    "wing": "codex-history"
                  },
                  "claude": {
                    "enabled": true,
                    "path": "/tmp/claude-projects",
                    "wing": "claude-history",
                    "include_memory": true,
                    "memory_wing": "claude-notes"
                  }
                }
              }
            }"#,
        )
        .unwrap();

        let loaded = MempalaceConfig::load_with_dir(config_dir).unwrap();
        let sessions = loaded.agent_sessions();

        assert!(!sessions.sync_on_start);
        assert_eq!(sessions.interval_seconds, 30);
        assert!(sessions.sources.codex.enabled);
        assert_eq!(
            sessions.sources.codex.path.as_deref(),
            Some(std::path::Path::new("/tmp/codex-sessions"))
        );
        assert_eq!(sessions.sources.codex.wing, "codex-history");
        assert!(sessions.sources.claude.enabled);
        assert!(sessions.sources.claude.include_memory);
        assert_eq!(sessions.sources.claude.memory_wing, "claude-notes");
    }
}

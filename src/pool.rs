use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::Context;
use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use yomichan_rs::anki::{KnowledgeState, LemmaKnowledge};
use yomichan_rs::{Yomichan, YomichanError};

use crate::analyzer::pick_best_entry_in_context;
use crate::srt::{clean_cues, parse_srt_file, CleanOptions, Cue};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HygieneStatus {
    Ok,
    Flagged,
}

impl HygieneStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            HygieneStatus::Ok => "ok",
            HygieneStatus::Flagged => "flagged",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LemmaOverrideKind {
    Recognized,
    NeverTarget,
}

impl LemmaOverrideKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            LemmaOverrideKind::Recognized => "recognized",
            LemmaOverrideKind::NeverTarget => "never_target",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "recognized" => Some(Self::Recognized),
            "never_target" => Some(Self::NeverTarget),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PooledLemma {
    pub position: usize,
    pub surface: String,
    pub lemma: String,
    pub lemma_lower: String,
    pub pos: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PooledSentence {
    pub id: i64,
    pub content_hash: String,
    pub raw_text: String,
    pub clean_text: String,
    pub duration_ms: u64,
    pub hygiene_status: HygieneStatus,
    pub hygiene_reason: Option<String>,
    pub occurrence_id: i64,
    pub episode_name: String,
    pub video_path: Option<String>,
    pub cue_index: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub lemmas: Vec<PooledLemma>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodeSummary {
    pub id: i64,
    pub name: String,
    pub srt_path: String,
    pub video_path: Option<String>,
    pub imported_at: String,
    pub occurrence_count: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolSummary {
    pub episode_count: usize,
    pub sentence_count: usize,
    pub flagged_count: usize,
    pub kept_count: usize,
    pub skipped_count: usize,
    pub exported_count: usize,
    pub override_recognized: usize,
    pub override_never_target: usize,
    pub anki_mature: usize,
    pub anki_review: usize,
    pub anki_learning: usize,
    pub anki_new: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct IngestStats {
    pub episode_name: String,
    pub raw_cues: usize,
    pub cleaned_cues: usize,
    pub new_sentences: usize,
    pub reused_sentences: usize,
    pub occurrences_recorded: usize,
    pub flagged_sentences: usize,
}

/// Non-destructive SQLite sentence pool storing episodes, deduplicated sentences,
/// per-episode occurrences, extracted lemmas, Anki knowledge snapshots, overrides, and exports.
pub struct SentencePool {
    conn: Connection,
}

impl SentencePool {
    /// Opens or creates a SQLite sentence pool at `path`.
    pub fn open(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let conn = Connection::open(path)
            .with_context(|| format!("Failed to open sentence pool {}", path.display()))?;
        let pool = Self { conn };
        pool.init_schema()?;
        Ok(pool)
    }

    /// Creates an in-memory pool (useful for tests).
    pub fn open_in_memory() -> anyhow::Result<Self> {
        let conn = Connection::open_in_memory()?;
        let pool = Self { conn };
        pool.init_schema()?;
        Ok(pool)
    }

    fn init_schema(&self) -> anyhow::Result<()> {
        self.conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA foreign_keys = ON;
            PRAGMA busy_timeout = 5000;

            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                srt_path TEXT NOT NULL,
                video_path TEXT,
                imported_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sentences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content_hash TEXT UNIQUE NOT NULL,
                raw_text TEXT NOT NULL,
                clean_text TEXT NOT NULL,
                duration_ms INTEGER NOT NULL,
                hygiene_status TEXT NOT NULL DEFAULT 'ok',
                hygiene_reason TEXT,
                asr_status TEXT NOT NULL DEFAULT 'unchecked'
            );

            CREATE TABLE IF NOT EXISTS occurrences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sentence_id INTEGER NOT NULL REFERENCES sentences(id) ON DELETE CASCADE,
                episode_id INTEGER NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
                cue_index INTEGER NOT NULL,
                start_ms INTEGER NOT NULL,
                end_ms INTEGER NOT NULL,
                UNIQUE(episode_id, cue_index)
            );
            CREATE INDEX IF NOT EXISTS idx_occurrences_sentence ON occurrences(sentence_id);

            CREATE TABLE IF NOT EXISTS sentence_lemmas (
                sentence_id INTEGER NOT NULL REFERENCES sentences(id) ON DELETE CASCADE,
                position INTEGER NOT NULL,
                surface TEXT NOT NULL,
                lemma TEXT NOT NULL,
                lemma_lower TEXT NOT NULL,
                pos TEXT NOT NULL,
                PRIMARY KEY(sentence_id, position)
            );
            CREATE INDEX IF NOT EXISTS idx_sentence_lemmas_lower ON sentence_lemmas(lemma_lower);

            CREATE TABLE IF NOT EXISTS anki_knowledge (
                lemma_lower TEXT PRIMARY KEY,
                state TEXT NOT NULL,
                interval INTEGER NOT NULL,
                reps INTEGER NOT NULL,
                lapses INTEGER NOT NULL,
                card_count INTEGER NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS lemma_overrides (
                lemma_lower TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sentence_exclusions (
                sentence_id INTEGER PRIMARY KEY REFERENCES sentences(id) ON DELETE CASCADE,
                reason TEXT,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS candidate_decisions (
                sentence_id INTEGER NOT NULL REFERENCES sentences(id) ON DELETE CASCADE,
                lemma_lower TEXT NOT NULL,
                decision TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(sentence_id, lemma_lower)
            );

            CREATE TABLE IF NOT EXISTS exports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sentence_id INTEGER NOT NULL REFERENCES sentences(id) ON DELETE CASCADE,
                lemma_lower TEXT NOT NULL,
                anki_note_id INTEGER NOT NULL,
                exported_at TEXT NOT NULL,
                UNIQUE(sentence_id, lemma_lower)
            );
            CREATE INDEX IF NOT EXISTS idx_exports_lemma ON exports(lemma_lower);
            ",
        )?;
        Ok(())
    }

    /// Ingests an SRT episode (and optional video path), storing deduplicated sentences,
    /// episode occurrences, and `yomichan_rs` lemmas non-destructively.
    pub fn ingest_episode(
        &mut self,
        ycd: &Yomichan,
        srt_path: &Path,
        video_path: Option<&Path>,
        episode_name: &str,
        clean_opts: &CleanOptions,
    ) -> anyhow::Result<IngestStats> {
        let raw_cues = parse_srt_file(srt_path)?;
        let raw_count = raw_cues.len();
        let cleaned = clean_cues(raw_cues, clean_opts);
        let lang = ycd.language().unwrap_or_default();

        let mut prepared: Vec<(Cue, String, Vec<PooledLemma>, HygieneStatus, Option<String>)> =
            Vec::with_capacity(cleaned.len());

        for cue in cleaned {
            let clean_text = normalize_whitespace(&cue.text);
            let hash = content_hash(&clean_text);
            let lemmas = extract_lemmas_for_sentence(ycd, &clean_text, &lang)?;
            let (hygiene_status, hygiene_reason) = check_sentence_hygiene(&clean_text, &lemmas);
            prepared.push((cue, hash, lemmas, hygiene_status, hygiene_reason));
        }

        let now = Utc::now().to_rfc3339();
        let tx = self.conn.transaction()?;

        tx.execute(
            "INSERT INTO episodes (name, srt_path, video_path, imported_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(name) DO UPDATE SET
               srt_path = excluded.srt_path,
               video_path = COALESCE(excluded.video_path, episodes.video_path),
               imported_at = excluded.imported_at",
            params![
                episode_name,
                srt_path.display().to_string(),
                video_path.map(|p| p.display().to_string()),
                now,
            ],
        )?;
        let episode_id: i64 = tx.query_row(
            "SELECT id FROM episodes WHERE name = ?1",
            params![episode_name],
            |r| r.get(0),
        )?;

        let mut stats = IngestStats {
            episode_name: episode_name.to_string(),
            raw_cues: raw_count,
            cleaned_cues: prepared.len(),
            ..Default::default()
        };

        for (cue, hash, lemmas, hygiene_status, hygiene_reason) in prepared {
            let existing_id: Option<i64> = tx
                .query_row(
                    "SELECT id FROM sentences WHERE content_hash = ?1",
                    params![hash],
                    |r| r.get(0),
                )
                .optional()?;

            let sentence_id = if let Some(id) = existing_id {
                stats.reused_sentences += 1;
                id
            } else {
                tx.execute(
                    "INSERT INTO sentences (content_hash, raw_text, clean_text, duration_ms, hygiene_status, hygiene_reason)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    params![
                        hash,
                        cue.text,
                        normalize_whitespace(&cue.text),
                        cue.duration_ms() as i64,
                        hygiene_status.as_str(),
                        hygiene_reason,
                    ],
                )?;
                let id = tx.last_insert_rowid();
                for l in &lemmas {
                    tx.execute(
                        "INSERT OR REPLACE INTO sentence_lemmas (sentence_id, position, surface, lemma, lemma_lower, pos)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                        params![id, l.position as i64, l.surface, l.lemma, l.lemma_lower, l.pos],
                    )?;
                }
                stats.new_sentences += 1;
                if hygiene_status == HygieneStatus::Flagged {
                    stats.flagged_sentences += 1;
                }
                id
            };

            tx.execute(
                "INSERT INTO occurrences (sentence_id, episode_id, cue_index, start_ms, end_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(episode_id, cue_index) DO UPDATE SET
                   sentence_id = excluded.sentence_id,
                   start_ms = excluded.start_ms,
                   end_ms = excluded.end_ms",
                params![
                    sentence_id,
                    episode_id,
                    cue.index as i64,
                    cue.start_ms as i64,
                    cue.end_ms as i64,
                ],
            )?;
            stats.occurrences_recorded += 1;
        }

        tx.commit()?;
        Ok(stats)
    }

    /// Replaces the cached Anki knowledge snapshot in SQLite with the latest AnkiConnect map.
    pub fn sync_anki_knowledge(
        &mut self,
        knowledge: &HashMap<String, LemmaKnowledge>,
    ) -> anyhow::Result<usize> {
        let now = Utc::now().to_rfc3339();
        let tx = self.conn.transaction()?;
        tx.execute("DELETE FROM anki_knowledge", [])?;
        for (lemma_lower, k) in knowledge {
            let state_str = match k.state {
                KnowledgeState::Mature => "mature",
                KnowledgeState::Review => "review",
                KnowledgeState::Learning => "learning",
                KnowledgeState::New => "new",
                KnowledgeState::Unknown => "unknown",
            };
            tx.execute(
                "INSERT INTO anki_knowledge (lemma_lower, state, interval, reps, lapses, card_count, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    lemma_lower,
                    state_str,
                    k.interval,
                    k.reps,
                    k.lapses,
                    k.card_count as i64,
                    now
                ],
            )?;
        }
        tx.commit()?;
        Ok(knowledge.len())
    }

    pub fn load_anki_knowledge(&self) -> anyhow::Result<HashMap<String, LemmaKnowledge>> {
        let mut stmt = self.conn.prepare(
            "SELECT lemma_lower, state, interval, reps, lapses, card_count FROM anki_knowledge",
        )?;
        let rows = stmt.query_map([], |r| {
            let lemma: String = r.get(0)?;
            let state_str: String = r.get(1)?;
            let state = match state_str.as_str() {
                "mature" => KnowledgeState::Mature,
                "review" => KnowledgeState::Review,
                "learning" => KnowledgeState::Learning,
                "new" => KnowledgeState::New,
                _ => KnowledgeState::Unknown,
            };
            Ok((
                lemma,
                LemmaKnowledge {
                    state,
                    interval: r.get(2)?,
                    reps: r.get(3)?,
                    lapses: r.get(4)?,
                    card_count: r.get::<_, i64>(5)?.max(0) as usize,
                },
            ))
        })?;
        let mut map = HashMap::new();
        for row in rows {
            let (k, v) = row?;
            map.insert(k, v);
        }
        Ok(map)
    }

    pub fn set_lemma_override(
        &self,
        lemma: &str,
        kind: LemmaOverrideKind,
    ) -> anyhow::Result<()> {
        let key = lemma.trim().to_lowercase();
        if key.is_empty() {
            return Ok(());
        }
        let now = Utc::now().to_rfc3339();
        self.conn.execute(
            "INSERT INTO lemma_overrides (lemma_lower, kind, updated_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(lemma_lower) DO UPDATE SET kind = excluded.kind, updated_at = excluded.updated_at",
            params![key, kind.as_str(), now],
        )?;
        Ok(())
    }

    pub fn get_lemma_override(&self, lemma: &str) -> anyhow::Result<Option<LemmaOverrideKind>> {
        let key = lemma.trim().to_lowercase();
        let raw: Option<String> = self
            .conn
            .query_row(
                "SELECT kind FROM lemma_overrides WHERE lemma_lower = ?1",
                params![key],
                |r| r.get(0),
            )
            .optional()?;
        Ok(raw.and_then(|s| LemmaOverrideKind::from_str(&s)))
    }

    pub fn remove_lemma_override(&self, lemma: &str) -> anyhow::Result<()> {
        let key = lemma.trim().to_lowercase();
        self.conn.execute(
            "DELETE FROM lemma_overrides WHERE lemma_lower = ?1",
            params![key],
        )?;
        Ok(())
    }

    pub fn load_lemma_overrides(&self) -> anyhow::Result<HashMap<String, LemmaOverrideKind>> {
        let mut stmt = self
            .conn
            .prepare("SELECT lemma_lower, kind FROM lemma_overrides")?;
        let rows = stmt.query_map([], |r| {
            let k: String = r.get(0)?;
            let kind: String = r.get(1)?;
            Ok((k, kind))
        })?;
        let mut map = HashMap::new();
        for row in rows {
            let (k, kind_str) = row?;
            if let Some(kind) = LemmaOverrideKind::from_str(&kind_str) {
                map.insert(k, kind);
            }
        }
        Ok(map)
    }

    pub fn exclude_sentence(&self, sentence_id: i64, reason: Option<&str>) -> anyhow::Result<()> {
        let now = Utc::now().to_rfc3339();
        self.conn.execute(
            "INSERT INTO sentence_exclusions (sentence_id, reason, updated_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(sentence_id) DO UPDATE SET reason = excluded.reason, updated_at = excluded.updated_at",
            params![sentence_id, reason, now],
        )?;
        Ok(())
    }

    pub fn unexclude_sentence(&self, sentence_id: i64) -> anyhow::Result<()> {
        self.conn.execute(
            "DELETE FROM sentence_exclusions WHERE sentence_id = ?1",
            params![sentence_id],
        )?;
        Ok(())
    }

    pub fn set_candidate_decision(
        &self,
        sentence_id: i64,
        lemma_lower: &str,
        decision: &str,
    ) -> anyhow::Result<()> {
        let now = Utc::now().to_rfc3339();
        self.conn.execute(
            "INSERT INTO candidate_decisions (sentence_id, lemma_lower, decision, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(sentence_id, lemma_lower) DO UPDATE SET decision = excluded.decision, updated_at = excluded.updated_at",
            params![sentence_id, lemma_lower, decision, now],
        )?;
        Ok(())
    }

    pub fn get_candidate_decision(
        &self,
        sentence_id: i64,
        lemma_lower: &str,
    ) -> anyhow::Result<Option<String>> {
        let raw: Option<String> = self
            .conn
            .query_row(
                "SELECT decision FROM candidate_decisions WHERE sentence_id = ?1 AND lemma_lower = ?2",
                params![sentence_id, lemma_lower],
                |r| r.get(0),
            )
            .optional()?;
        Ok(raw)
    }

    pub fn remove_candidate_decision(
        &self,
        sentence_id: i64,
        lemma_lower: &str,
    ) -> anyhow::Result<()> {
        self.conn.execute(
            "DELETE FROM candidate_decisions WHERE sentence_id = ?1 AND lemma_lower = ?2",
            params![sentence_id, lemma_lower],
        )?;
        Ok(())
    }

    pub fn load_candidate_decisions(&self) -> anyhow::Result<HashMap<(i64, String), String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT sentence_id, lemma_lower, decision FROM candidate_decisions")?;
        let rows = stmt.query_map([], |r| {
            Ok(((r.get::<_, i64>(0)?, r.get::<_, String>(1)?), r.get::<_, String>(2)?))
        })?;
        let mut map = HashMap::new();
        for row in rows {
            let (k, v) = row?;
            map.insert(k, v);
        }
        Ok(map)
    }

    /// Records a confirmed Anki export (must only be called after AnkiConnect returns `note_id`).
    pub fn record_export(
        &self,
        sentence_id: i64,
        lemma_lower: &str,
        anki_note_id: i64,
    ) -> anyhow::Result<()> {
        let now = Utc::now().to_rfc3339();
        self.conn.execute(
            "INSERT OR IGNORE INTO exports (sentence_id, lemma_lower, anki_note_id, exported_at)
             VALUES (?1, ?2, ?3, ?4)",
            params![sentence_id, lemma_lower, anki_note_id, now],
        )?;
        Ok(())
    }

    pub fn load_exported_lemmas(&self) -> anyhow::Result<HashSet<String>> {
        let mut stmt = self.conn.prepare("SELECT DISTINCT lemma_lower FROM exports")?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        let mut set = HashSet::new();
        for row in rows {
            set.insert(row?);
        }
        Ok(set)
    }

    pub fn load_exported_pairs(&self) -> anyhow::Result<HashSet<(i64, String)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT sentence_id, lemma_lower FROM exports")?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))?;
        let mut set = HashSet::new();
        for row in rows {
            set.insert(row?);
        }
        Ok(set)
    }

    /// Returns `(distinct_sentence_count, total_token_occurrence_count)` per `lemma_lower`
    /// across the entire ingested media corpus (preserving repeated episode occurrences).
    pub fn personal_corpus_counts(&self) -> anyhow::Result<HashMap<String, (usize, usize)>> {
        let mut stmt = self.conn.prepare(
            "SELECT sl.lemma_lower,
                    COUNT(DISTINCT sl.sentence_id) AS sent_count,
                    COUNT(*) AS tok_count
             FROM sentence_lemmas sl
             JOIN occurrences o ON o.sentence_id = sl.sentence_id
             GROUP BY sl.lemma_lower",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                (
                    r.get::<_, i64>(1)?.max(0) as usize,
                    r.get::<_, i64>(2)?.max(0) as usize,
                ),
            ))
        })?;
        let mut map = HashMap::new();
        for row in rows {
            let (k, v) = row?;
            map.insert(k, v);
        }
        Ok(map)
    }

    /// Loads all non-excluded sentences along with their earliest occurrence metadata and lemmas.
    pub fn load_active_sentences(&self, include_flagged: bool) -> anyhow::Result<Vec<PooledSentence>> {
        let hygiene_clause = if include_flagged {
            ""
        } else {
            "AND s.hygiene_status = 'ok'"
        };
        let query = format!(
            "SELECT s.id, s.content_hash, s.raw_text, s.clean_text, s.duration_ms,
                    s.hygiene_status, s.hygiene_reason,
                    o.id, e.name, e.video_path, o.cue_index, o.start_ms, o.end_ms
             FROM sentences s
             JOIN occurrences o ON o.id = (
                 SELECT o2.id FROM occurrences o2
                 WHERE o2.sentence_id = s.id
                 ORDER BY o2.id ASC LIMIT 1
             )
             JOIN episodes e ON e.id = o.episode_id
             LEFT JOIN sentence_exclusions ex ON ex.sentence_id = s.id
             WHERE ex.sentence_id IS NULL {hygiene_clause}
             ORDER BY s.id ASC"
        );

        let mut stmt = self.conn.prepare(&query)?;
        let rows = stmt.query_map([], |r| {
            let status_str: String = r.get(5)?;
            let hygiene_status = if status_str == "ok" {
                HygieneStatus::Ok
            } else {
                HygieneStatus::Flagged
            };
            Ok(PooledSentence {
                id: r.get(0)?,
                content_hash: r.get(1)?,
                raw_text: r.get(2)?,
                clean_text: r.get(3)?,
                duration_ms: r.get::<_, i64>(4)?.max(0) as u64,
                hygiene_status,
                hygiene_reason: r.get(6)?,
                occurrence_id: r.get(7)?,
                episode_name: r.get(8)?,
                video_path: r.get(9)?,
                cue_index: r.get::<_, i64>(10)?.max(0) as usize,
                start_ms: r.get::<_, i64>(11)?.max(0) as u64,
                end_ms: r.get::<_, i64>(12)?.max(0) as u64,
                lemmas: Vec::new(),
            })
        })?;

        let mut sentences = Vec::new();
        for row in rows {
            sentences.push(row?);
        }

        let mut lemma_stmt = self.conn.prepare(
            "SELECT sentence_id, position, surface, lemma, lemma_lower, pos
             FROM sentence_lemmas
             ORDER BY sentence_id ASC, position ASC",
        )?;
        let mut by_sentence: HashMap<i64, Vec<PooledLemma>> = HashMap::new();
        let lemma_rows = lemma_stmt.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                PooledLemma {
                    position: r.get::<_, i64>(1)?.max(0) as usize,
                    surface: r.get(2)?,
                    lemma: r.get(3)?,
                    lemma_lower: r.get(4)?,
                    pos: r.get(5)?,
                },
            ))
        })?;
        for row in lemma_rows {
            let (sid, lemma) = row?;
            by_sentence.entry(sid).or_default().push(lemma);
        }

        for s in &mut sentences {
            if let Some(lemmas) = by_sentence.remove(&s.id) {
                s.lemmas = lemmas;
            }
        }

        Ok(sentences)
    }

    /// Lists all ingested episodes along with their recorded occurrence counts.
    pub fn list_episodes(&self) -> anyhow::Result<Vec<EpisodeSummary>> {
        let mut stmt = self.conn.prepare(
            "SELECT e.id, e.name, e.srt_path, e.video_path, e.imported_at,
                    (SELECT COUNT(*) FROM occurrences o WHERE o.episode_id = e.id) AS occ_count
             FROM episodes e
             ORDER BY e.imported_at DESC, e.id DESC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(EpisodeSummary {
                id: r.get(0)?,
                name: r.get(1)?,
                srt_path: r.get(2)?,
                video_path: r.get(3)?,
                imported_at: r.get(4)?,
                occurrence_count: r.get::<_, i64>(5)?.max(0) as usize,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Returns aggregate counts for episodes, sentences, review decisions, overrides, and Anki states.
    pub fn summary(&self) -> anyhow::Result<PoolSummary> {
        let count_one = |sql: &str| -> anyhow::Result<usize> {
            let v: i64 = self.conn.query_row(sql, [], |r| r.get(0))?;
            Ok(v.max(0) as usize)
        };
        Ok(PoolSummary {
            episode_count: count_one("SELECT COUNT(*) FROM episodes")?,
            sentence_count: count_one("SELECT COUNT(*) FROM sentences")?,
            flagged_count: count_one(
                "SELECT COUNT(*) FROM sentences WHERE hygiene_status = 'flagged'",
            )?,
            kept_count: count_one(
                "SELECT COUNT(*) FROM candidate_decisions WHERE decision = 'keep'",
            )?,
            skipped_count: count_one(
                "SELECT COUNT(*) FROM candidate_decisions WHERE decision = 'skip'",
            )?,
            exported_count: count_one("SELECT COUNT(*) FROM exports")?,
            override_recognized: count_one(
                "SELECT COUNT(*) FROM lemma_overrides WHERE kind = 'recognized'",
            )?,
            override_never_target: count_one(
                "SELECT COUNT(*) FROM lemma_overrides WHERE kind = 'never_target'",
            )?,
            anki_mature: count_one(
                "SELECT COUNT(*) FROM anki_knowledge WHERE state = 'mature'",
            )?,
            anki_review: count_one(
                "SELECT COUNT(*) FROM anki_knowledge WHERE state = 'review'",
            )?,
            anki_learning: count_one(
                "SELECT COUNT(*) FROM anki_knowledge WHERE state = 'learning'",
            )?,
            anki_new: count_one("SELECT COUNT(*) FROM anki_knowledge WHERE state = 'new'")?,
        })
    }
}

fn normalize_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Deterministic 64-bit FNV-1a content hash of normalized lowercase sentence text.
pub fn content_hash(clean_text: &str) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in clean_text.trim().to_lowercase().as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{hash:016x}")
}

fn is_valid_token_for_language(surface: &str, lemma: &str, lang: &str) -> bool {
    if !surface.chars().any(|c| c.is_alphabetic()) {
        return false;
    }
    if lemma.chars().count() == 1 {
        let lower = lemma.to_lowercase();
        return match lang {
            "ja" | "zh" | "yue" | "ko" => true,
            "en" => matches!(lower.as_str(), "a" | "i"),
            "es" => matches!(lower.as_str(), "a" | "y" | "o" | "e" | "u"),
            "fr" => matches!(lower.as_str(), "a" | "à" | "y"),
            "it" => matches!(lower.as_str(), "a" | "e" | "è" | "i" | "o"),
            _ => false,
        };
    }
    true
}

fn extract_lemmas_for_sentence(
    ycd: &Yomichan,
    text: &str,
    lang: &str,
) -> anyhow::Result<Vec<PooledLemma>> {
    let search_res = match ycd.search(text) {
        Ok(r) => r,
        Err(YomichanError::Search(_)) => return Ok(Vec::new()),
        Err(e) => return Err(e.into()),
    };

    let mut out = Vec::new();
    let mut pos_idx = 0usize;
    let mut at_sentence_start = true;
    for seg in &search_res.segments {
        let seg_trimmed = seg.text.trim();
        let has_alpha = seg_trimmed.chars().any(|c| c.is_alphabetic());
        if !seg.entries.is_empty() {
            if let Some(entry) =
                pick_best_entry_in_context(&seg.entries, &seg.text, at_sentence_start)
            {
                if let Some(hw) = entry.headwords.iter().find(|h| !h.term.trim().is_empty()) {
                    let lemma = hw.term.trim().to_string();
                    if is_valid_token_for_language(&seg.text, &lemma, lang) {
                        let pos = hw.word_classes.join(",");
                        out.push(PooledLemma {
                            position: pos_idx,
                            surface: seg.text.clone(),
                            lemma_lower: lemma.to_lowercase(),
                            lemma,
                            pos,
                        });
                        pos_idx += 1;
                    }
                }
            }
        }
        if seg_trimmed.ends_with(['.', '!', '?', '…']) {
            at_sentence_start = true;
        } else if has_alpha {
            at_sentence_start = false;
        }
    }
    Ok(out)
}

fn check_sentence_hygiene(
    clean_text: &str,
    lemmas: &[PooledLemma],
) -> (HygieneStatus, Option<String>) {
    let trimmed = clean_text.trim();
    if trimmed.starts_with([',', ';', ':']) {
        return (
            HygieneStatus::Flagged,
            Some("leading punctuation fragment".to_string()),
        );
    }
    if trimmed.ends_with("...") || trimmed.ends_with('…') {
        return (
            HygieneStatus::Flagged,
            Some("trailing ellipsis fragment".to_string()),
        );
    }
    if lemmas.len() < 2 {
        return (
            HygieneStatus::Flagged,
            Some("fewer than 2 recognized lemmas".to_string()),
        );
    }
    // Detect obvious mid-word Whisper splits like "we chselt" or "de iner" where a short
    // lowercase ASCII token is not matched by any lemma.
    let matched_surfaces: HashSet<String> = lemmas
        .iter()
        .map(|l| l.surface.to_lowercase())
        .collect();
    for raw_word in trimmed.split_whitespace() {
        let word = raw_word.trim_matches(|c: char| !c.is_alphabetic());
        if word.len() == 2
            && word.chars().all(|c| c.is_ascii_lowercase())
            && !matched_surfaces.contains(word)
        {
            return (
                HygieneStatus::Flagged,
                Some(format!("unrecognized short token '{word}' (possible ASR split)")),
            );
        }
    }
    (HygieneStatus::Ok, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pool_overrides_and_occurrence_counts() {
        let pool = SentencePool::open_in_memory().unwrap();
        let now = Utc::now().to_rfc3339();
        pool.conn
            .execute(
                "INSERT INTO episodes (name, srt_path, video_path, imported_at) VALUES ('ep1', 'ep1.srt', 'ep1.mp4', ?1)",
                params![now],
            )
            .unwrap();
        let ep1 = pool.conn.last_insert_rowid();
        pool.conn
            .execute(
                "INSERT INTO sentences (content_hash, raw_text, clean_text, duration_ms, hygiene_status) VALUES ('h1', 'Komm her!', 'Komm her!', 1500, 'ok')",
                [],
            )
            .unwrap();
        let s1 = pool.conn.last_insert_rowid();
        pool.conn
            .execute(
                "INSERT INTO sentence_lemmas (sentence_id, position, surface, lemma, lemma_lower, pos) VALUES (?1, 0, 'Komm', 'kommen', 'kommen', 'v')",
                params![s1],
            )
            .unwrap();
        // Same sentence occurs twice in ep1
        pool.conn
            .execute(
                "INSERT INTO occurrences (sentence_id, episode_id, cue_index, start_ms, end_ms) VALUES (?1, ?2, 1, 1000, 2500)",
                params![s1, ep1],
            )
            .unwrap();
        pool.conn
            .execute(
                "INSERT INTO occurrences (sentence_id, episode_id, cue_index, start_ms, end_ms) VALUES (?1, ?2, 2, 5000, 6500)",
                params![s1, ep1],
            )
            .unwrap();

        let counts = pool.personal_corpus_counts().unwrap();
        assert_eq!(counts.get("kommen"), Some(&(1, 2)));

        // Reversible overrides
        pool.set_lemma_override("Beginn", LemmaOverrideKind::Recognized)
            .unwrap();
        assert_eq!(
            pool.get_lemma_override("beginn").unwrap(),
            Some(LemmaOverrideKind::Recognized)
        );
        pool.remove_lemma_override("beginn").unwrap();
        assert_eq!(pool.get_lemma_override("beginn").unwrap(), None);

        // Reversible sentence exclusion
        assert_eq!(pool.load_active_sentences(false).unwrap().len(), 1);
        pool.exclude_sentence(s1, Some("test")).unwrap();
        assert_eq!(pool.load_active_sentences(false).unwrap().len(), 0);
        pool.unexclude_sentence(s1).unwrap();
        assert_eq!(pool.load_active_sentences(false).unwrap().len(), 1);

        // Episode listing & PoolSummary
        let eps = pool.list_episodes().unwrap();
        assert_eq!(eps.len(), 1);
        assert_eq!(eps[0].name, "ep1");
        assert_eq!(eps[0].occurrence_count, 2);

        pool.set_candidate_decision(s1, "kommen", "keep").unwrap();
        let summary = pool.summary().unwrap();
        assert_eq!(summary.episode_count, 1);
        assert_eq!(summary.sentence_count, 1);
        assert_eq!(summary.kept_count, 1);
    }
}

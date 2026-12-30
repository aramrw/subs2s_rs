use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::Context;
use serde::{Deserialize, Serialize};
use yomichan_rs::anki::{KnowledgeState, LemmaKnowledge};
use yomichan_rs::{FrequencyInfo, Yomichan};

use crate::analyzer::highlight_surface;
use crate::pool::{LemmaOverrideKind, PooledSentence, SentencePool};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SelectionConfig {
    #[serde(default = "default_max_unknown")]
    pub max_unknown: usize,
    #[serde(default = "default_true")]
    pub prefer_lower_difficulty: bool,
    #[serde(default = "default_true")]
    pub adaptive_ceiling: bool,
    #[serde(default)]
    pub include_flagged: bool,
}

fn default_max_unknown() -> usize {
    3
}
fn default_true() -> bool {
    true
}

impl Default for SelectionConfig {
    fn default() -> Self {
        Self {
            max_unknown: 3,
            prefer_lower_difficulty: true,
            adaptive_ceiling: true,
            include_flagged: false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WeightsConfig {
    #[serde(default = "default_w_target_freq")]
    pub target_frequency: f32,
    #[serde(default = "default_w_personal_freq")]
    pub personal_frequency: f32,
    #[serde(default = "default_w_unlock")]
    pub unlock_count: f32,
    #[serde(default = "default_w_reinforcement")]
    pub reinforcement: f32,
}

fn default_w_target_freq() -> f32 {
    0.35
}
fn default_w_personal_freq() -> f32 {
    0.20
}
fn default_w_unlock() -> f32 {
    0.25
}
fn default_w_reinforcement() -> f32 {
    0.20
}

impl Default for WeightsConfig {
    fn default() -> Self {
        Self {
            target_frequency: default_w_target_freq(),
            personal_frequency: default_w_personal_freq(),
            unlock_count: default_w_unlock(),
            reinforcement: default_w_reinforcement(),
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ScoringConfig {
    #[serde(default)]
    pub selection: SelectionConfig,
    #[serde(default)]
    pub weights: WeightsConfig,
}

impl ScoringConfig {
    pub fn from_toml_file(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let path = path.as_ref();
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read config {}", path.display()))?;
        let cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("Failed to parse TOML config {}", path.display()))?;
        Ok(cfg)
    }
}

/// Explainable components of a sentence-target pair's `value_score` (each in `0.0..=1.0`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ValueBreakdown {
    pub target_frequency: f32,
    pub personal_frequency: f32,
    pub unlock_count: f32,
    pub reinforcement: f32,
}

/// A scored `(sentence, target_lemma)` learning opportunity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScoredPair {
    pub sentence_id: i64,
    pub occurrence_id: i64,
    pub target_lemma: String,
    pub target_lemma_lower: String,
    pub target_surface: String,
    pub sentence: String,
    pub highlighted_sentence: String,
    pub episode_name: String,
    pub video_path: Option<String>,
    pub start_ms: u64,
    pub end_ms: u64,
    pub unknown_count: usize,
    pub weighted_difficulty: f32,
    pub value_score: f32,
    pub breakdown: ValueBreakdown,
    pub raw_unlock_count: usize,
    pub raw_reinforcement: f32,
    pub personal_sentence_count: usize,
    pub personal_token_count: usize,
    pub best_freq_rank: Option<u32>,
    pub best_freq_dict: Option<String>,
    pub reinforces: Vec<String>,
    pub unknown_lemmas: Vec<String>,
    pub decision: Option<String>,
}

/// Basic language-specific function-word stopwords excluded from reinforcement rewards
/// (never automatically marked as known for comprehension).
pub fn default_stopwords(lang: &str) -> HashSet<String> {
    let words: &[&str] = match lang {
        "de" => &[
            "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "einer",
            "eines", "ich", "du", "er", "sie", "es", "wir", "ihr", "mich", "dich", "ihn", "uns",
            "euch", "mir", "dir", "ihm", "ihnen", "mein", "dein", "sein", "unser", "euer", "und",
            "oder", "aber", "denn", "sondern", "nicht", "kein", "ja", "nein", "in", "im", "zu",
            "zum", "zur", "mit", "auf", "für", "von", "vom", "an", "am", "aus", "bei", "nach",
            "über", "unter", "vor", "um", "als", "wie", "wenn", "dass", "da", "so", "auch",
            "noch", "nur", "schon", "mal", "doch", "hier", "dort", "was", "wer", "wo", "haben",
            "werden", "können", "müssen", "wollen", "sollen", "dürfen", "oh", "hey", "na",
        ],
        "en" => &[
            "the", "a", "an", "i", "you", "he", "she", "it", "we", "they", "me", "him", "her",
            "us", "them", "and", "or", "but", "not", "in", "on", "at", "to", "for", "of", "with",
            "by", "from", "as", "is", "be", "have", "do", "this", "that", "yes", "no",
        ],
        _ => &[],
    };
    words.iter().map(|s| s.to_string()).collect()
}

fn reinforcement_weight(k: &LemmaKnowledge) -> f32 {
    match k.state {
        KnowledgeState::Learning => 3.0,
        KnowledgeState::Review if k.lapses >= 2 || k.interval < 7 => 2.5,
        KnowledgeState::Review if k.interval < 21 => 1.5,
        KnowledgeState::Review => 1.0,
        KnowledgeState::Mature => 0.5,
        KnowledgeState::New | KnowledgeState::Unknown => 0.0,
    }
}

fn best_freq_from_list(freqs: &[FrequencyInfo]) -> (f32, Option<u32>, Option<String>) {
    if freqs.is_empty() {
        return (0.0, None, None);
    }
    let mut best_norm = 0.0f32;
    let mut best_rank: Option<u32> = None;
    let mut best_dict: Option<String> = None;
    for f in freqs {
        if f.normalized > best_norm {
            best_norm = f.normalized;
        }
        if best_rank.map_or(true, |r| f.rank < r) {
            best_rank = Some(f.rank);
            best_dict = Some(f.dictionary.clone());
        }
    }
    (best_norm, best_rank, best_dict)
}

/// Scores all eligible `(sentence, target_lemma)` pairs in `pool` against cached Anki knowledge,
/// manual overrides, `yomichan_rs` normalized frequencies, personal corpus frequency, unlock counts,
/// and reinforcement overlap.
pub fn score_pool(
    pool: &SentencePool,
    ycd: &Yomichan,
    cfg: &ScoringConfig,
    stopwords: &HashSet<String>,
) -> anyhow::Result<Vec<ScoredPair>> {
    let sentences = pool.load_active_sentences(cfg.selection.include_flagged)?;
    let knowledge = pool.load_anki_knowledge()?;
    let overrides = pool.load_lemma_overrides()?;
    let decisions = pool.load_candidate_decisions()?;
    let exported_lemmas = pool.load_exported_lemmas()?;
    let exported_pairs = pool.load_exported_pairs()?;
    let personal_counts = pool.personal_corpus_counts()?;

    let mut unique_lemmas: Vec<String> = Vec::new();
    let mut seen_lookup = HashSet::new();
    for s in &sentences {
        for l in &s.lemmas {
            if seen_lookup.insert(l.lemma.clone()) {
                unique_lemmas.push(l.lemma.clone());
            }
            if seen_lookup.insert(l.lemma_lower.clone()) {
                unique_lemmas.push(l.lemma_lower.clone());
            }
        }
    }
    let freq_map = ycd.get_frequencies_bulk(&unique_lemmas)?;

    Ok(score_sentences_pure(
        &sentences,
        &knowledge,
        &overrides,
        &decisions,
        &exported_lemmas,
        &exported_pairs,
        &personal_counts,
        &freq_map,
        cfg,
        stopwords,
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn score_sentences_pure(
    sentences: &[PooledSentence],
    knowledge: &HashMap<String, LemmaKnowledge>,
    overrides: &HashMap<String, LemmaOverrideKind>,
    decisions: &HashMap<(i64, String), String>,
    exported_lemmas: &HashSet<String>,
    exported_pairs: &HashSet<(i64, String)>,
    personal_counts: &HashMap<String, (usize, usize)>,
    freq_map: &HashMap<String, Vec<FrequencyInfo>>,
    cfg: &ScoringConfig,
    stopwords: &HashSet<String>,
) -> Vec<ScoredPair> {
    struct SentenceEval<'a> {
        sentence: &'a PooledSentence,
        unknowns: Vec<(String, String, String)>, // (lemma, lemma_lower, surface)
        weighted_difficulty: f32,
        raw_reinforcement: f32,
        reinforces: Vec<String>,
    }

    let lookup_freq = |lemma: &str, lemma_lower: &str| -> (f32, Option<u32>, Option<String>) {
        if let Some(list) = freq_map.get(lemma).filter(|l| !l.is_empty()) {
            best_freq_from_list(list)
        } else if let Some(list) = freq_map.get(lemma_lower).filter(|l| !l.is_empty()) {
            best_freq_from_list(list)
        } else {
            (0.0, None, None)
        }
    };

    let mut evals: Vec<SentenceEval<'_>> = Vec::with_capacity(sentences.len());
    let mut unlock_counts: HashMap<String, usize> = HashMap::new();

    for s in sentences {
        let mut seen_lemmas = HashSet::new();
        let mut unknowns = Vec::new();
        let mut weighted_difficulty = 0.0f32;
        let mut raw_reinforcement = 0.0f32;
        let mut reinforces = Vec::new();

        for l in &s.lemmas {
            if !seen_lemmas.insert(l.lemma_lower.clone()) {
                continue;
            }
            let is_recognized =
                overrides.get(&l.lemma_lower) == Some(&LemmaOverrideKind::Recognized);
            let known_entry = knowledge.get(&l.lemma_lower);
            let is_known_for_comp = is_recognized
                || known_entry.is_some_and(|k| {
                    matches!(
                        k.state,
                        KnowledgeState::Mature | KnowledgeState::Review | KnowledgeState::Learning
                    )
                });

            if is_known_for_comp {
                if !is_recognized && !stopwords.contains(&l.lemma_lower) {
                    if let Some(k) = known_entry {
                        let w = reinforcement_weight(k);
                        if w > 0.0 {
                            raw_reinforcement += w;
                            if matches!(k.state, KnowledgeState::Learning | KnowledgeState::Review) {
                                reinforces.push(l.lemma.clone());
                            }
                        }
                    }
                }
            } else {
                let (norm_freq, _, _) = lookup_freq(&l.lemma, &l.lemma_lower);
                weighted_difficulty += 1.0 - norm_freq;
                unknowns.push((l.lemma.clone(), l.lemma_lower.clone(), l.surface.clone()));
            }
        }

        // Sentences currently at i+2 will drop to i+1 when either unknown lemma is learned.
        if unknowns.len() == 2 {
            for (_, lemma_lower, _) in &unknowns {
                *unlock_counts.entry(lemma_lower.clone()).or_insert(0) += 1;
            }
        }

        evals.push(SentenceEval {
            sentence: s,
            unknowns,
            weighted_difficulty,
            raw_reinforcement,
            reinforces,
        });
    }

    let max_unlock = unlock_counts.values().copied().max().unwrap_or(1).max(1) as f32;
    let max_personal_sents = personal_counts
        .values()
        .map(|(sents, _)| *sents)
        .max()
        .unwrap_or(1)
        .max(1) as f32;
    let max_reinforcement = evals
        .iter()
        .map(|e| e.raw_reinforcement)
        .fold(1.0f32, f32::max);

    let mut pairs = Vec::new();
    for eval in evals {
        let unknown_count = eval.unknowns.len();
        if unknown_count == 0 || unknown_count > cfg.selection.max_unknown {
            continue;
        }
        let unknown_lemmas: Vec<String> = eval.unknowns.iter().map(|(l, _, _)| l.clone()).collect();

        for (target_lemma, target_lower, target_surface) in &eval.unknowns {
            // Existing Anki `New` notes count as unknown for comprehension,
            // but must NOT be re-targeted for another card.
            if knowledge
                .get(target_lower)
                .is_some_and(|k| k.state == KnowledgeState::New)
            {
                continue;
            }
            if overrides.get(target_lower) == Some(&LemmaOverrideKind::NeverTarget) {
                continue;
            }
            if exported_lemmas.contains(target_lower)
                || exported_pairs.contains(&(eval.sentence.id, target_lower.clone()))
            {
                continue;
            }
            let decision = decisions
                .get(&(eval.sentence.id, target_lower.clone()))
                .cloned();
            if decision.as_deref() == Some("skip") {
                continue;
            }

            let (norm_target_freq, best_freq_rank, best_freq_dict) =
                lookup_freq(target_lemma, target_lower);
            let (personal_sentence_count, personal_token_count) = personal_counts
                .get(target_lower)
                .copied()
                .unwrap_or((1, 1));
            let norm_personal = ((personal_sentence_count as f32).ln_1p()
                / max_personal_sents.ln_1p().max(1e-6))
            .clamp(0.0, 1.0);
            let raw_unlock_count = unlock_counts.get(target_lower).copied().unwrap_or(0);
            let norm_unlock = (raw_unlock_count as f32 / max_unlock).clamp(0.0, 1.0);
            let norm_reinforcement = (eval.raw_reinforcement / max_reinforcement).clamp(0.0, 1.0);

            let breakdown = ValueBreakdown {
                target_frequency: norm_target_freq,
                personal_frequency: norm_personal,
                unlock_count: norm_unlock,
                reinforcement: norm_reinforcement,
            };

            let value_score = cfg.weights.target_frequency * breakdown.target_frequency
                + cfg.weights.personal_frequency * breakdown.personal_frequency
                + cfg.weights.unlock_count * breakdown.unlock_count
                + cfg.weights.reinforcement * breakdown.reinforcement;

            pairs.push(ScoredPair {
                sentence_id: eval.sentence.id,
                occurrence_id: eval.sentence.occurrence_id,
                target_lemma: target_lemma.clone(),
                target_lemma_lower: target_lower.clone(),
                target_surface: target_surface.clone(),
                sentence: eval.sentence.clean_text.clone(),
                highlighted_sentence: highlight_surface(&eval.sentence.clean_text, target_surface),
                episode_name: eval.sentence.episode_name.clone(),
                video_path: eval.sentence.video_path.clone(),
                start_ms: eval.sentence.start_ms,
                end_ms: eval.sentence.end_ms,
                unknown_count,
                weighted_difficulty: eval.weighted_difficulty,
                value_score,
                breakdown,
                raw_unlock_count,
                raw_reinforcement: eval.raw_reinforcement,
                personal_sentence_count,
                personal_token_count,
                best_freq_rank,
                best_freq_dict,
                reinforces: eval.reinforces.clone(),
                unknown_lemmas: unknown_lemmas.clone(),
                decision,
            });
        }
    }

    pairs.sort_by(|a, b| {
        if cfg.selection.adaptive_ceiling || cfg.selection.prefer_lower_difficulty {
            let cmp = a.unknown_count.cmp(&b.unknown_count);
            if cmp != std::cmp::Ordering::Equal {
                return cmp;
            }
        }
        b.value_score
            .partial_cmp(&a.value_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.weighted_difficulty
                    .partial_cmp(&b.weighted_difficulty)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| {
                a.best_freq_rank
                    .unwrap_or(u32::MAX)
                    .cmp(&b.best_freq_rank.unwrap_or(u32::MAX))
            })
            .then_with(|| a.sentence_id.cmp(&b.sentence_id))
    });

    pairs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::{HygieneStatus, PooledLemma};

    fn make_sentence(id: i64, text: &str, lemmas: &[&str]) -> PooledSentence {
        PooledSentence {
            id,
            content_hash: format!("h{id}"),
            raw_text: text.to_string(),
            clean_text: text.to_string(),
            duration_ms: 2500,
            hygiene_status: HygieneStatus::Ok,
            hygiene_reason: None,
            occurrence_id: id,
            episode_name: "ep1".to_string(),
            video_path: None,
            cue_index: id as usize,
            start_ms: 1000,
            end_ms: 3500,
            lemmas: lemmas
                .iter()
                .enumerate()
                .map(|(i, l)| PooledLemma {
                    position: i,
                    surface: l.to_string(),
                    lemma: l.to_string(),
                    lemma_lower: l.to_lowercase(),
                    pos: "n".to_string(),
                })
                .collect(),
        }
    }

    #[test]
    fn test_new_card_counts_unknown_not_targeted_and_unlock_reinforcement() {
        let sentences = vec![
            make_sentence(1, "Kampf Sieg", &["Kampf", "Sieg"]), // Kampf=Learning, Sieg=Unknown -> i+1!
            make_sentence(2, "Sieg Auswirkung", &["Sieg", "Auswirkung"]), // both unknown -> i+2 (unlocks via Sieg!)
            make_sentence(3, "Kampf Queued", &["Kampf", "Queued"]), // Queued is New -> i+1 but NOT targetable
        ];
        let mut knowledge = HashMap::new();
        knowledge.insert(
            "kampf".to_string(),
            LemmaKnowledge {
                state: KnowledgeState::Learning,
                interval: 1,
                reps: 2,
                lapses: 1,
                card_count: 1,
            },
        );
        knowledge.insert(
            "queued".to_string(),
            LemmaKnowledge {
                state: KnowledgeState::New,
                interval: 0,
                reps: 0,
                lapses: 0,
                card_count: 1,
            },
        );

        let mut freq_map = HashMap::new();
        freq_map.insert(
            "Sieg".to_string(),
            vec![FrequencyInfo {
                dictionary: "yzk".into(),
                rank: 500,
                display_value: Some("500".into()),
                normalized: 0.8,
            }],
        );
        freq_map.insert(
            "Auswirkung".to_string(),
            vec![FrequencyInfo {
                dictionary: "yzk".into(),
                rank: 8000,
                display_value: Some("8000".into()),
                normalized: 0.3,
            }],
        );

        let pairs = score_sentences_pure(
            &sentences,
            &knowledge,
            &HashMap::new(),
            &HashMap::new(),
            &HashSet::new(),
            &HashSet::new(),
            &HashMap::new(),
            &freq_map,
            &ScoringConfig::default(),
            &default_stopwords("de"),
        );

        // Sentence 3's "Queued" must NOT be emitted as a target
        assert!(pairs.iter().all(|p| p.target_lemma_lower != "queued"));
        // Sentence 1 (i+1, target Sieg) must rank first with unlock_count == 1 and reinforces == ["Kampf"]
        assert_eq!(pairs[0].sentence_id, 1);
        assert_eq!(pairs[0].target_lemma, "Sieg");
        assert_eq!(pairs[0].unknown_count, 1);
        assert_eq!(pairs[0].raw_unlock_count, 1);
        assert_eq!(pairs[0].reinforces, vec!["Kampf".to_string()]);
        // Sentence 2 emits two i+2 sentence-target pairs (Sieg & Auswirkung), with Sieg higher priority
        let s2_pairs: Vec<_> = pairs.iter().filter(|p| p.sentence_id == 2).collect();
        assert_eq!(s2_pairs.len(), 2);
        assert_eq!(s2_pairs[0].target_lemma, "Sieg");
        assert_eq!(s2_pairs[1].target_lemma, "Auswirkung");
    }
}

use std::collections::{HashMap, HashSet};

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use yomichan_rs::anki::{format_definitions, DefinitionFormat};
use yomichan_rs::models::dictionary::TermDictionaryEntry;
use yomichan_rs::{Yomichan, YomichanError};

use crate::srt::Cue;

/// Mining selection mode across an episode's subtitles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum AnalyzeMode {
    /// Emit one card per unique unknown lemma, choosing its best context sentence.
    #[default]
    PerLemma,
    /// Emit one card per qualifying subtitle sentence, choosing its highest-value unknown word.
    PerSentence,
}

/// Ordering applied to selected [`Candidate`]s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum SortOrder {
    /// Lowest (most frequent) frequency rank first.
    #[default]
    Freq,
    /// Chronological order of appearance in the episode.
    Appearance,
    /// Fewest unknown words in the sentence first (i+1 before i+2), then by frequency.
    UnknownCount,
}

/// Options controlling subtitle lexical analysis and candidate selection.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnalyzeOptions {
    pub mode: AnalyzeMode,
    pub sort: SortOrder,
    pub freq_dict: Option<String>,
    pub max_freq_rank: Option<i64>,
    pub min_unknown: usize,
    pub max_unknown: Option<usize>,
    pub limit: Option<usize>,
}

impl Default for AnalyzeOptions {
    fn default() -> Self {
        Self {
            mode: AnalyzeMode::PerLemma,
            sort: SortOrder::Freq,
            freq_dict: None,
            max_freq_rank: None,
            min_unknown: 1,
            max_unknown: None,
            limit: None,
        }
    }
}

/// A single mined card candidate ready for review, AI enrichment, or media extraction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Candidate {
    pub lemma: String,
    pub surface: String,
    pub sentence: String,
    pub highlighted_sentence: String,
    pub start_ms: u64,
    pub end_ms: u64,
    pub cue_index: usize,
    pub best_freq_rank: Option<i64>,
    pub best_freq_dict: Option<String>,
    pub unknown_count: usize,
    pub unknown_lemmas: Vec<String>,
    pub definition_preview: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub definition_override: Option<String>,
}

/// Full inspectable JSON manifest emitted by `subs2s-rs analyze`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnalyzeManifest {
    pub source_srt: Option<String>,
    pub language: String,
    pub mode: AnalyzeMode,
    pub total_raw_cues: usize,
    pub cleaned_cues: usize,
    pub known_words_count: usize,
    pub candidates: Vec<Candidate>,
}

fn entry_mean_log_freq(entry: &TermDictionaryEntry) -> Option<f64> {
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for freq in &entry.frequencies {
        if freq.frequency > 0 {
            sum += (freq.frequency as f64).ln();
            count += 1;
        }
    }
    if count == 0 {
        None
    } else {
        Some(sum / count as f64)
    }
}

fn is_title_cased_word(s: &str) -> bool {
    let mut chars = s.trim().chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_uppercase() {
        return false;
    }
    let rest: Vec<char> = chars.collect();
    !rest.is_empty() && rest.iter().any(|c| c.is_lowercase())
}

/// Selects the best [`TermDictionaryEntry`] for a matched `surface` segment.
///
/// When `at_sentence_start` is true and `surface` is title-cased (e.g. German sentence-initial
/// `"Gut"`, `"Ich"`, `"Weiß"`), compares the default entry against lowercase-lemma candidates
/// using multi-dictionary mean log-frequency so common non-nouns aren't misparsed as rare
/// nominalizations (while true nouns like `"Haus"` stay capitalized).
pub fn pick_best_entry_in_context<'a>(
    entries: &'a [TermDictionaryEntry],
    surface: &str,
    at_sentence_start: bool,
) -> Option<&'a TermDictionaryEntry> {
    let surface_lower = surface.trim().to_lowercase();
    let default_entry = entries
        .iter()
        .find(|entry| {
            entry
                .headwords
                .iter()
                .any(|hw| !hw.term.is_empty() && hw.term.to_lowercase() == surface_lower)
        })
        .or_else(|| entries.first())?;

    if at_sentence_start && is_title_cased_word(surface) {
        let default_is_upper = default_entry
            .headwords
            .first()
            .and_then(|hw| hw.term.chars().next())
            .is_some_and(|c| c.is_uppercase());
        if default_is_upper {
            let best_lower = entries
                .iter()
                .filter(|entry| {
                    entry
                        .headwords
                        .first()
                        .is_some_and(|hw| hw.term == surface_lower)
                })
                .filter_map(|entry| entry_mean_log_freq(entry).map(|score| (score, entry)))
                .min_by(|a, b| a.0.total_cmp(&b.0));

            if let Some((lower_score, lower_entry)) = best_lower {
                let default_score = entry_mean_log_freq(default_entry).unwrap_or(f64::INFINITY);
                if lower_score < default_score {
                    return Some(lower_entry);
                }
            }
        }
    }

    Some(default_entry)
}

/// Selects the best [`TermDictionaryEntry`] for a matched `surface` segment.
///
/// Prefers an entry with a headword matching `surface` case-insensitively before falling back to index 0.
pub fn pick_best_entry<'a>(
    entries: &'a [TermDictionaryEntry],
    surface: &str,
) -> Option<&'a TermDictionaryEntry> {
    pick_best_entry_in_context(entries, surface, false)
}

/// Wraps the first matching occurrence of `surface` inside `sentence` in `<span class="highlight">...</span>`.
pub fn highlight_surface(sentence: &str, surface: &str) -> String {
    if surface.is_empty() {
        return sentence.to_string();
    }
    if let Some(pos) = sentence.find(surface) {
        let end = pos + surface.len();
        return format!(
            "{}<span class=\"highlight\">{}</span>{}",
            &sentence[..pos],
            &sentence[pos..end],
            &sentence[end..]
        );
    }
    let lower_sentence = sentence.to_lowercase();
    let lower_surface = surface.to_lowercase();
    if let Some(pos) = lower_sentence.find(&lower_surface) {
        let end = pos + lower_surface.len();
        if sentence.is_char_boundary(pos) && sentence.is_char_boundary(end) {
            return format!(
                "{}<span class=\"highlight\">{}</span>{}",
                &sentence[..pos],
                &sentence[pos..end],
                &sentence[end..]
            );
        }
    }
    sentence.to_string()
}

#[derive(Clone, Debug)]
struct UnknownOccurrence {
    lemma: String,
    lemma_lower: String,
    surface: String,
    best_freq_rank: Option<i64>,
    best_freq_dict: Option<String>,
    definition_preview: String,
}

#[derive(Clone, Debug)]
struct CueAnalysis {
    cue: Cue,
    unknowns: Vec<UnknownOccurrence>,
    unknown_lemmas: Vec<String>,
}

fn best_frequency(
    entry: &TermDictionaryEntry,
    preferred_dict: Option<&str>,
) -> (Option<i64>, Option<String>) {
    let mut best: Option<(i64, String)> = None;
    for freq in &entry.frequencies {
        if freq.frequency <= 0 {
            continue;
        }
        if let Some(target) = preferred_dict {
            if !freq.dictionary.eq_ignore_ascii_case(target)
                && !freq.dictionary_alias.eq_ignore_ascii_case(target)
            {
                continue;
            }
        }
        let dict_label = if !freq.dictionary_alias.is_empty() {
            &freq.dictionary_alias
        } else {
            &freq.dictionary
        };
        if best.as_ref().map_or(true, |(r, _)| freq.frequency < *r) {
            best = Some((freq.frequency, dict_label.clone()));
        }
    }
    match best {
        Some((rank, dict)) => (Some(rank), Some(dict)),
        None => (None, None),
    }
}

/// Summarizes the first few non-empty lines of a [`TermDictionaryEntry`]'s plain-text definition.
pub fn summarize_definition(entry: &TermDictionaryEntry) -> String {
    let plain = format_definitions(entry, DefinitionFormat::PlainText);
    plain
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .take(3)
        .collect::<Vec<_>>()
        .join(" | ")
}

/// Scans cleaned [`Cue`]s with `ycd`, excludes `known_lemmas_lower`, and selects ranked [`Candidate`]s.
pub fn analyze_cues(
    ycd: &Yomichan,
    cues: &[Cue],
    known_lemmas_lower: &HashSet<String>,
    opts: &AnalyzeOptions,
) -> anyhow::Result<Vec<Candidate>> {
    let mut cue_analyses = Vec::new();

    for cue in cues {
        let search_res = match ycd.search(&cue.text) {
            Ok(res) => res,
            Err(YomichanError::Search(_)) => continue,
            Err(err) => return Err(err.into()),
        };

        let mut unknowns = Vec::new();
        let mut seen_unknown_lemmas = HashSet::new();
        let mut unknown_lemmas = Vec::new();

        for seg in &search_res.segments {
            if seg.entries.is_empty() || !seg.text.chars().any(|c| c.is_alphabetic()) {
                continue;
            }
            let Some(entry) = pick_best_entry(&seg.entries, &seg.text) else {
                continue;
            };
            let Some(lemma) = entry
                .headwords
                .iter()
                .map(|hw| hw.term.trim())
                .find(|t| !t.is_empty())
                .map(ToOwned::to_owned)
            else {
                continue;
            };

            let lemma_lower = lemma.to_lowercase();
            if known_lemmas_lower.contains(&lemma_lower) {
                continue;
            }
            if !seen_unknown_lemmas.insert(lemma_lower.clone()) {
                continue;
            }

            let (best_freq_rank, best_freq_dict) =
                best_frequency(entry, opts.freq_dict.as_deref());
            unknown_lemmas.push(lemma.clone());
            unknowns.push(UnknownOccurrence {
                lemma,
                lemma_lower,
                surface: seg.text.clone(),
                best_freq_rank,
                best_freq_dict,
                definition_preview: summarize_definition(entry),
            });
        }

        let unknown_count = unknown_lemmas.len();
        if unknown_count < opts.min_unknown {
            continue;
        }
        if opts.max_unknown.is_some_and(|max| unknown_count > max) {
            continue;
        }

        cue_analyses.push(CueAnalysis {
            cue: cue.clone(),
            unknowns,
            unknown_lemmas,
        });
    }

    Ok(select_candidates_from_analyses(cue_analyses, opts))
}

fn select_candidates_from_analyses(
    analyses: Vec<CueAnalysis>,
    opts: &AnalyzeOptions,
) -> Vec<Candidate> {
    let mut candidates = match opts.mode {
        AnalyzeMode::PerLemma => {
            let mut best_by_lemma: HashMap<String, ((usize, u8, usize, u64), Candidate)> =
                HashMap::new();
            for analysis in analyses {
                let unknown_count = analysis.unknown_lemmas.len();
                let dur = analysis.cue.duration_ms();
                let dur_penalty = if (1200..=7500).contains(&dur) { 0 } else { 1 };
                let score = (
                    unknown_count,
                    dur_penalty,
                    analysis.cue.text.chars().count(),
                    analysis.cue.start_ms,
                );

                for occ in analysis.unknowns {
                    let cand = Candidate {
                        lemma: occ.lemma,
                        surface: occ.surface.clone(),
                        sentence: analysis.cue.text.clone(),
                        highlighted_sentence: highlight_surface(&analysis.cue.text, &occ.surface),
                        start_ms: analysis.cue.start_ms,
                        end_ms: analysis.cue.end_ms,
                        cue_index: analysis.cue.index,
                        best_freq_rank: occ.best_freq_rank,
                        best_freq_dict: occ.best_freq_dict,
                        unknown_count,
                        unknown_lemmas: analysis.unknown_lemmas.clone(),
                        definition_preview: occ.definition_preview,
                        definition_override: None,
                    };
                    match best_by_lemma.get(&occ.lemma_lower) {
                        Some((existing_score, _)) if *existing_score <= score => {}
                        _ => {
                            best_by_lemma.insert(occ.lemma_lower, (score, cand));
                        }
                    }
                }
            }
            best_by_lemma
                .into_values()
                .map(|(_, cand)| cand)
                .collect::<Vec<_>>()
        }
        AnalyzeMode::PerSentence => analyses
            .into_iter()
            .filter_map(|analysis| {
                let unknown_count = analysis.unknown_lemmas.len();
                let target = analysis
                    .unknowns
                    .iter()
                    .min_by_key(|occ| occ.best_freq_rank.unwrap_or(i64::MAX))
                    .cloned()?;
                Some(Candidate {
                    lemma: target.lemma,
                    surface: target.surface.clone(),
                    sentence: analysis.cue.text.clone(),
                    highlighted_sentence: highlight_surface(&analysis.cue.text, &target.surface),
                    start_ms: analysis.cue.start_ms,
                    end_ms: analysis.cue.end_ms,
                    cue_index: analysis.cue.index,
                    best_freq_rank: target.best_freq_rank,
                    best_freq_dict: target.best_freq_dict,
                    unknown_count,
                    unknown_lemmas: analysis.unknown_lemmas,
                    definition_preview: target.definition_preview,
                    definition_override: None,
                })
            })
            .collect(),
    };

    if let Some(max_rank) = opts.max_freq_rank {
        candidates.retain(|c| c.best_freq_rank.is_some_and(|r| r <= max_rank));
    }

    match opts.sort {
        SortOrder::Freq => candidates.sort_by_key(|c| {
            (
                c.best_freq_rank.unwrap_or(i64::MAX),
                c.unknown_count,
                c.start_ms,
                c.cue_index,
            )
        }),
        SortOrder::Appearance => candidates.sort_by_key(|c| (c.start_ms, c.cue_index)),
        SortOrder::UnknownCount => candidates.sort_by_key(|c| {
            (
                c.unknown_count,
                c.best_freq_rank.unwrap_or(i64::MAX),
                c.start_ms,
                c.cue_index,
            )
        }),
    }

    if let Some(limit) = opts.limit {
        candidates.truncate(limit);
    }

    candidates
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_highlight_surface_exact_and_case_insensitive() {
        assert_eq!(
            highlight_surface("Den Bossraum aufspüren.", "aufspüren"),
            "Den Bossraum <span class=\"highlight\">aufspüren</span>."
        );
        assert_eq!(
            highlight_surface("Aufspüren ist schwer.", "aufspüren"),
            "<span class=\"highlight\">Aufspüren</span> ist schwer."
        );
    }

    #[test]
    fn test_select_candidates_per_lemma_vs_per_sentence_and_freq_sort() {
        let cue1 = Cue {
            index: 1,
            start_ms: 1000,
            end_ms: 4000,
            text: "Wir aufspüren den Bossraum.".to_string(),
        };
        let cue2 = Cue {
            index: 2,
            start_ms: 5000,
            end_ms: 7000,
            text: "Ich kann ihn aufspüren.".to_string(),
        };
        let analyses = vec![
            CueAnalysis {
                cue: cue1,
                unknowns: vec![
                    UnknownOccurrence {
                        lemma: "aufspüren".into(),
                        lemma_lower: "aufspüren".into(),
                        surface: "aufspüren".into(),
                        best_freq_rank: Some(3370),
                        best_freq_dict: Some("yzk".into()),
                        definition_preview: "track down".into(),
                    },
                    UnknownOccurrence {
                        lemma: "Bossraum".into(),
                        lemma_lower: "bossraum".into(),
                        surface: "Bossraum".into(),
                        best_freq_rank: None,
                        best_freq_dict: None,
                        definition_preview: "boss room".into(),
                    },
                ],
                unknown_lemmas: vec!["aufspüren".into(), "Bossraum".into()],
            },
            CueAnalysis {
                cue: cue2,
                unknowns: vec![UnknownOccurrence {
                    lemma: "aufspüren".into(),
                    lemma_lower: "aufspüren".into(),
                    surface: "aufspüren".into(),
                    best_freq_rank: Some(3370),
                    best_freq_dict: Some("yzk".into()),
                    definition_preview: "track down".into(),
                }],
                unknown_lemmas: vec!["aufspüren".into()],
            },
        ];

        let per_lemma = select_candidates_from_analyses(
            analyses.clone(),
            &AnalyzeOptions {
                mode: AnalyzeMode::PerLemma,
                sort: SortOrder::Freq,
                ..Default::default()
            },
        );
        assert_eq!(per_lemma.len(), 2);
        assert_eq!(per_lemma[0].lemma, "aufspüren");
        // Prefer cue2 because unknown_count == 1 < 2
        assert_eq!(per_lemma[0].cue_index, 2);
        assert_eq!(per_lemma[1].lemma, "Bossraum");

        let per_sentence = select_candidates_from_analyses(
            analyses,
            &AnalyzeOptions {
                mode: AnalyzeMode::PerSentence,
                sort: SortOrder::Appearance,
                ..Default::default()
            },
        );
        assert_eq!(per_sentence.len(), 2);
        assert_eq!(per_sentence[0].cue_index, 1);
        assert_eq!(per_sentence[0].lemma, "aufspüren");
        assert_eq!(per_sentence[1].cue_index, 2);
    }
}

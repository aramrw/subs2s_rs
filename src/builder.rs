use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::{Deserialize, Serialize};
use yomichan_rs::anki::{DefinitionFormat, DisplayAnki, MediaInput, Note, NoteBuildOptions};
use yomichan_rs::models::dictionary::TermDictionaryEntry;
use yomichan_rs::Yomichan;

use crate::analyzer::{pick_best_entry, Candidate};
use crate::media::{
    extract_media_for_candidates, sanitize_prefix, AudioTarget, ExtractedMedia, MediaOptions,
};
use crate::pool::SentencePool;
use crate::scoring::ScoredPair;

/// Options controlling conversion of [`Candidate`]s into Anki [`Note`]s.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BuildOptions {
    pub definition_format: DefinitionFormat,
    pub extra_tags: Vec<String>,
    pub deck_override: Option<String>,
    pub model_override: Option<String>,
    pub allow_duplicates: bool,
    pub media: MediaOptions,
}

struct TempDirGuard {
    path: Option<PathBuf>,
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if let Some(path) = &self.path {
            let _ = std::fs::remove_dir_all(path);
        }
    }
}

fn find_entry_for_candidate(
    ycd: &Yomichan,
    candidate: &Candidate,
) -> anyhow::Result<TermDictionaryEntry> {
    let lemma_lower = candidate.lemma.to_lowercase();

    for query in [&candidate.surface, &candidate.lemma] {
        if query.trim().is_empty() {
            continue;
        }
        if let Ok(search_res) = ycd.search(query) {
            for seg in &search_res.segments {
                for entry in &seg.entries {
                    if entry
                        .headwords
                        .iter()
                        .any(|hw| !hw.term.is_empty() && hw.term.to_lowercase() == lemma_lower)
                    {
                        return Ok(entry.clone());
                    }
                }
            }
            if query == &candidate.lemma {
                if let Some(entry) = search_res
                    .segments
                    .iter()
                    .find_map(|seg| pick_best_entry(&seg.entries, &candidate.lemma))
                {
                    return Ok(entry.clone());
                }
            }
        }
    }

    anyhow::bail!(
        "No dictionary entry found for candidate lemma '{}' (surface '{}')",
        candidate.lemma,
        candidate.surface
    )
}

/// Builds Anki [`Note`]s in memory for `candidates`, optionally extracting audio/images from `video_path`.
pub fn build_notes_from_candidates(
    ycd: &Yomichan,
    candidates: &[Candidate],
    video_path: Option<&Path>,
    opts: &BuildOptions,
) -> anyhow::Result<Vec<Note>> {
    let mut temp_guard = TempDirGuard { path: None };
    let media_items: Vec<ExtractedMedia> = match video_path {
        Some(video) if !candidates.is_empty() && (opts.media.extract_audio || opts.media.extract_image) => {
            let out_dir = match &opts.media.media_dir {
                Some(dir) => dir.clone(),
                None => {
                    let pid = std::process::id();
                    let nanos = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_nanos())
                        .unwrap_or(0);
                    let dir = std::env::temp_dir().join(format!("subs2s_rs_{pid}_{nanos}"));
                    temp_guard.path = Some(dir.clone());
                    dir
                }
            };
            extract_media_for_candidates(video, candidates, &out_dir, &opts.media)?
        }
        _ => vec![ExtractedMedia::default(); candidates.len()],
    };

    let anki = ycd.anki();
    let mut notes = Vec::with_capacity(candidates.len());

    for (cand, media) in candidates.iter().zip(media_items.into_iter()) {
        let entry = find_entry_for_candidate(ycd, cand)?;
        let (term_audio, sentence_audio) = match opts.media.audio_target {
            AudioTarget::Term => (media.audio_path, None),
            AudioTarget::Sentence => (None, media.audio_path),
        };
        let note_opts = NoteBuildOptions {
            sentence: Some(cand.highlighted_sentence.clone()),
            definition_format: opts.definition_format,
            definition_override: cand.definition_override.clone(),
            term_audio: term_audio.map(MediaInput::Path),
            sentence_audio: sentence_audio.map(MediaInput::Path),
            image: media.image_path.map(MediaInput::Path),
            extra_tags: opts.extra_tags.clone(),
            deck_override: opts.deck_override.clone(),
            model_override: opts.model_override.clone(),
            allow_duplicates: opts.allow_duplicates,
        };
        let note = anki
            .build_note(&entry, &note_opts)
            .with_context(|| format!("Failed to build note for lemma '{}'", cand.lemma))?;
        notes.push(note);
    }

    Ok(notes)
}

/// Summary of pushing or exporting a batch of [`ScoredPair`]s to Anki.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ExportReport {
    pub total: usize,
    pub added: usize,
    pub skipped_duplicates: Vec<String>,
    pub pushed_ids: Vec<Option<isize>>,
}

/// Converts a [`ScoredPair`] into a media/note [`Candidate`].
pub fn scored_pair_to_candidate(p: &ScoredPair) -> Candidate {
    Candidate {
        lemma: p.target_lemma.clone(),
        surface: p.target_surface.clone(),
        sentence: p.sentence.clone(),
        highlighted_sentence: p.highlighted_sentence.clone(),
        start_ms: p.start_ms,
        end_ms: p.end_ms,
        cue_index: p.occurrence_id as usize,
        best_freq_rank: p.best_freq_rank.map(|r| r as i64),
        best_freq_dict: p.best_freq_dict.clone(),
        unknown_count: p.unknown_count,
        unknown_lemmas: p.unknown_lemmas.clone(),
        definition_preview: String::new(),
        definition_override: None,
    }
}

/// Builds deduplicated tags combining user-provided `extra_tags` with structured
/// `subs2s`, `episode:<name>`, `i+<N>`, and `date:<YYYY-MM-DD>` tags.
pub fn default_export_tags(
    pair: &ScoredPair,
    export_date: &str,
    extra_tags: &[String],
) -> Vec<String> {
    let mut tags: Vec<String> = Vec::new();
    for t in extra_tags {
        let trimmed = t.trim();
        if !trimmed.is_empty() && !tags.iter().any(|existing| existing == trimmed) {
            tags.push(trimmed.to_string());
        }
    }
    for auto_tag in [
        "subs2s".to_string(),
        format!("episode:{}", pair.episode_name.replace(' ', "_")),
        format!("i+{}", pair.unknown_count),
        format!("date:{export_date}"),
    ] {
        if !tags.iter().any(|existing| existing == &auto_tag) {
            tags.push(auto_tag);
        }
    }
    tags
}

/// Builds Anki [`Note`]s for `pairs`, optionally saves JSON to `out_path`, and optionally pushes
/// per-note to AnkiConnect (skipping duplicates cleanly unless `base_opts.allow_duplicates` is set).
pub fn export_pairs_to_anki(
    ycd: &Yomichan,
    pool: &SentencePool,
    pairs: &[ScoredPair],
    base_opts: &BuildOptions,
    push: bool,
    out_path: Option<&Path>,
) -> anyhow::Result<(Vec<Note>, ExportReport)> {
    let export_date = chrono::Utc::now().format("%Y-%m-%d").to_string();
    let mut all_notes = Vec::with_capacity(pairs.len());

    for pair in pairs {
        let cand = scored_pair_to_candidate(pair);
        let video_pb = pair.video_path.as_ref().map(PathBuf::from);
        let prefix = video_pb
            .as_deref()
            .map(sanitize_prefix)
            .unwrap_or_else(|| pair.episode_name.clone());
        let mut media = base_opts.media.clone();
        media.prefix = prefix;
        let opts = BuildOptions {
            definition_format: base_opts.definition_format,
            extra_tags: default_export_tags(pair, &export_date, &base_opts.extra_tags),
            deck_override: base_opts.deck_override.clone(),
            model_override: base_opts.model_override.clone(),
            allow_duplicates: base_opts.allow_duplicates,
            media,
        };
        let mut built = build_notes_from_candidates(
            ycd,
            std::slice::from_ref(&cand),
            video_pb.as_deref(),
            &opts,
        )?;
        all_notes.push(built.remove(0));
    }

    if let Some(path) = out_path {
        DisplayAnki::save_notes(path, &all_notes)?;
    }

    let mut report = ExportReport {
        total: all_notes.len(),
        ..Default::default()
    };

    if push {
        for (pair, note) in pairs.iter().zip(all_notes.iter()) {
            match ycd
                .anki()
                .add_notes_with_options(std::slice::from_ref(note), base_opts.allow_duplicates)
            {
                Ok(mut single_ids) => {
                    let maybe_id = single_ids.pop().flatten();
                    if let Some(note_id) = maybe_id {
                        pool.record_export(
                            pair.sentence_id,
                            &pair.target_lemma_lower,
                            note_id as i64,
                        )?;
                        report.added += 1;
                    } else if !base_opts.allow_duplicates {
                        report.skipped_duplicates.push(pair.target_lemma.clone());
                    }
                    report.pushed_ids.push(maybe_id);
                }
                Err(e) if !base_opts.allow_duplicates && e.to_string().contains("duplicate") => {
                    report.skipped_duplicates.push(pair.target_lemma.clone());
                    report.pushed_ids.push(None);
                }
                Err(e) => return Err(e.into()),
            }
        }
    }

    Ok((all_notes, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scoring::ValueBreakdown;

    #[test]
    fn test_default_export_tags_deduplicated() {
        let pair = ScoredPair {
            sentence_id: 1,
            occurrence_id: 2,
            target_lemma: "machen".into(),
            target_lemma_lower: "machen".into(),
            target_surface: "Mach".into(),
            sentence: "Mach mal!".into(),
            highlighted_sentence: "Mach mal!".into(),
            episode_name: "sao ep 2".into(),
            video_path: None,
            start_ms: 0,
            end_ms: 1000,
            unknown_count: 1,
            weighted_difficulty: 0.2,
            value_score: 0.8,
            breakdown: ValueBreakdown {
                target_frequency: 0.0,
                personal_frequency: 0.0,
                unlock_count: 0.0,
                reinforcement: 0.0,
            },
            raw_unlock_count: 0,
            raw_reinforcement: 0.0,
            personal_sentence_count: 1,
            personal_token_count: 1,
            best_freq_rank: Some(50),
            best_freq_dict: None,
            unknown_lemmas: vec!["machen".into()],
            reinforces: Vec::new(),
            decision: None,
        };
        let tags = default_export_tags(
            &pair,
            "2026-11-28",
            &["sao".into(), "subs2s".into(), "".into()],
        );
        assert_eq!(
            tags,
            vec!["sao", "subs2s", "episode:sao_ep_2", "i+1", "date:2026-11-28"]
        );
    }
}

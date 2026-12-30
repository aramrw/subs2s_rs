use std::path::Path;

use anyhow::Context;
use serde::{Deserialize, Serialize};

/// A single parsed subtitle cue.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cue {
    pub index: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
}

impl Cue {
    /// Returns the cue duration in milliseconds.
    pub fn duration_ms(&self) -> u64 {
        self.end_ms.saturating_sub(self.start_ms)
    }
}

/// Configuration for subtitle cue cleaning and sentence merging.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CleanOptions {
    /// Merge adjacent cues when the previous cue does not end a sentence.
    pub merge_sentences: bool,
    /// Maximum silence gap (ms) allowed between two cues to merge them.
    pub merge_gap_ms: u64,
    /// Maximum cue duration (seconds); cues longer than this are dropped (`<= 0` disables).
    pub max_cue_secs: f64,
    /// Minimum cue duration (ms); shorter cues are dropped.
    pub min_cue_ms: u64,
    /// Drop non-lexical cues and Whisper music/credit markers.
    pub drop_noise: bool,
}

impl Default for CleanOptions {
    fn default() -> Self {
        Self {
            merge_sentences: true,
            merge_gap_ms: 500,
            max_cue_secs: 12.0,
            min_cue_ms: 200,
            drop_noise: true,
        }
    }
}

/// Parses an `.srt` file from disk into a list of [`Cue`]s.
pub fn parse_srt_file(path: impl AsRef<Path>) -> anyhow::Result<Vec<Cue>> {
    let path = path.as_ref();
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read SRT file {}", path.display()))?;
    Ok(parse_srt(&content))
}

/// Parses raw SRT text (supporting UTF-8 BOM, CRLF, and 1- or 2-digit hour timestamps).
pub fn parse_srt(content: &str) -> Vec<Cue> {
    let stripped = content.trim_start_matches('\u{feff}');
    let mut blocks: Vec<Vec<&str>> = Vec::new();
    let mut current: Vec<&str> = Vec::new();

    for line in stripped.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if !current.is_empty() {
                blocks.push(std::mem::take(&mut current));
            }
        } else {
            current.push(trimmed);
        }
    }
    if !current.is_empty() {
        blocks.push(current);
    }

    let mut cues = Vec::with_capacity(blocks.len());
    for (fallback_idx, block) in blocks.into_iter().enumerate() {
        let Some(arrow_pos) = block.iter().position(|line| line.contains("-->")) else {
            continue;
        };
        let Some((start_ms, end_ms)) = parse_timestamp_range(block[arrow_pos]) else {
            continue;
        };
        let index = if arrow_pos > 0 {
            block[0].trim().parse::<usize>().unwrap_or(fallback_idx + 1)
        } else {
            fallback_idx + 1
        };
        let raw_text = block[arrow_pos + 1..].join(" ");
        let text = sanitize_cue_text(&raw_text);
        if text.is_empty() {
            continue;
        }
        cues.push(Cue {
            index,
            start_ms,
            end_ms,
            text,
        });
    }
    cues
}

fn parse_timestamp_range(line: &str) -> Option<(u64, u64)> {
    let (left, right) = line.split_once("-->")?;
    let start_token = left.trim().split_whitespace().next()?;
    let end_token = right.trim().split_whitespace().next()?;
    Some((parse_srt_timestamp(start_token)?, parse_srt_timestamp(end_token)?))
}

fn parse_srt_timestamp(token: &str) -> Option<u64> {
    let (hms, ms_str) = token
        .trim()
        .split_once(',')
        .or_else(|| token.trim().split_once('.'))?;
    let mut parts = hms.split(':');
    let hours: u64 = parts.next()?.parse().ok()?;
    let minutes: u64 = parts.next()?.parse().ok()?;
    let seconds: u64 = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    let ms_digits: String = ms_str.chars().take(3).collect();
    let mut ms: u64 = ms_digits.parse().ok()?;
    match ms_digits.len() {
        1 => ms *= 100,
        2 => ms *= 10,
        _ => {}
    }
    Some(((hours * 3600 + minutes * 60 + seconds) * 1000) + ms)
}

fn sanitize_cue_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_angle = false;
    let mut in_brace = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_angle = true,
            '>' if in_angle => in_angle = false,
            '{' => in_brace = true,
            '}' if in_brace => in_brace = false,
            _ if !in_angle && !in_brace => out.push(ch),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Returns `true` if `text` is pure punctuation/music or a known Whisper hallucination marker.
pub fn is_noise_cue(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() || !trimmed.chars().any(|c| c.is_alphabetic()) {
        return true;
    }
    let lower = trimmed.to_lowercase();
    if matches!(
        lower.as_str(),
        "musik" | "music" | "[musik]" | "[music]" | "(musik)" | "(music)" | "applaus" | "gelächter"
    ) {
        return true;
    }
    lower.starts_with("untertitelung ") || lower.starts_with("♪")
}

fn ends_sentence(text: &str) -> bool {
    let mut chars = text.trim_end().chars().rev();
    for ch in chars.by_ref() {
        if matches!(ch, '"' | '\'' | '”' | '“' | '»' | '«' | '’' | ')' | ']') {
            continue;
        }
        return matches!(ch, '.' | '!' | '?' | '…' | '。' | '！' | '？');
    }
    true
}

fn join_cue_texts(left: &str, right: &str) -> String {
    let right_trimmed = right.trim_start();
    if right_trimmed.starts_with([',', '.', '!', '?', ';', ':', '…']) {
        format!("{}{}", left.trim_end(), right_trimmed)
    } else {
        format!("{} {}", left.trim_end(), right_trimmed)
    }
}

/// Merges adjacent cues when the first cue does not terminate a sentence and the gap is within `max_gap_ms`.
pub fn merge_split_cues(
    cues: Vec<Cue>,
    max_gap_ms: u64,
    max_merged_ms: Option<u64>,
) -> Vec<Cue> {
    let mut merged: Vec<Cue> = Vec::with_capacity(cues.len());
    for cue in cues {
        if let Some(prev) = merged.last_mut() {
            let gap = cue.start_ms.saturating_sub(prev.end_ms);
            let combined_dur = cue.end_ms.saturating_sub(prev.start_ms);
            let within_max = max_merged_ms.map_or(true, |m| combined_dur <= m);
            if gap <= max_gap_ms && within_max && !ends_sentence(&prev.text) {
                prev.end_ms = prev.end_ms.max(cue.end_ms);
                prev.text = join_cue_texts(&prev.text, &cue.text);
                continue;
            }
        }
        merged.push(cue);
    }
    merged
}

/// Cleans and optionally merges parsed subtitle cues according to [`CleanOptions`].
pub fn clean_cues(cues: Vec<Cue>, opts: &CleanOptions) -> Vec<Cue> {
    let max_ms = if opts.max_cue_secs > 0.0 {
        Some((opts.max_cue_secs * 1000.0).round() as u64)
    } else {
        None
    };

    // Drop overlong OP/ED cues and noise markers before merging so they do not merge into dialogue.
    let pre_filtered: Vec<Cue> = cues
        .into_iter()
        .filter(|c| max_ms.map_or(true, |m| c.duration_ms() <= m))
        .filter(|c| !(opts.drop_noise && is_noise_cue(&c.text)))
        .collect();

    let after_merge = if opts.merge_sentences {
        merge_split_cues(pre_filtered, opts.merge_gap_ms, max_ms)
    } else {
        pre_filtered
    };

    after_merge
        .into_iter()
        .filter(|c| c.duration_ms() >= opts.min_cue_ms)
        .filter(|c| max_ms.map_or(true, |m| c.duration_ms() <= m))
        .filter(|c| !(opts.drop_noise && is_noise_cue(&c.text)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_srt_single_digit_hours_bom_and_multiline() {
        let srt = "\u{feff}1\r\n0:00:00,000 --> 0:00:27,460\r\nDie erste Ebene\r\nzu bewältigen.\r\n\r\n2\r\n0:00:27,980 --> 0:00:30,780\r\n<i>Obwohl</i> ich Beta-Tester war,\r\n";
        let cues = parse_srt(srt);
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].index, 1);
        assert_eq!(cues[0].start_ms, 0);
        assert_eq!(cues[0].end_ms, 27_460);
        assert_eq!(cues[0].text, "Die erste Ebene zu bewältigen.");
        assert_eq!(cues[1].start_ms, 27_980);
        assert_eq!(cues[1].end_ms, 30_780);
        assert_eq!(cues[1].text, "Obwohl ich Beta-Tester war,");
    }

    #[test]
    fn test_clean_cues_merges_splits_and_drops_noise() {
        let srt = "\
1
0:00:00,000 --> 0:00:27,460
Die erste Ebene zu bewältigen.

2
0:00:27,980 --> 0:00:30,780
Obwohl ich Beta-Tester war, konnte ich den Bossraum noch

3
0:00:30,780 --> 0:00:31,640
nicht aufspüren.

6
0:00:57,980 --> 0:01:26,130
Ich bin mir nicht so gut

7
0:01:26,130 --> 0:01:27,960
.

8
0:01:27,980 --> 0:01:29,980
Musik

303
0:23:12,800 --> 0:23:15,000
Untertitelung des ZDF, 2020
";
        let raw = parse_srt(srt);
        assert_eq!(raw.len(), 7);
        let cleaned = clean_cues(raw, &CleanOptions::default());
        assert_eq!(cleaned.len(), 1);
        assert_eq!(
            cleaned[0].text,
            "Obwohl ich Beta-Tester war, konnte ich den Bossraum noch nicht aufspüren."
        );
        assert_eq!(cleaned[0].start_ms, 27_980);
        assert_eq!(cleaned[0].end_ms, 31_640);
    }
}

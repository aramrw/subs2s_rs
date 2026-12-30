use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, Context};
use clap::ValueEnum;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::analyzer::Candidate;

/// Which Anki audio field extracted clips should target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum AudioTarget {
    #[default]
    Term,
    Sentence,
}

/// Options controlling `ffmpeg` audio and screenshot extraction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MediaOptions {
    pub audio_pad_ms: u64,
    pub screenshot_pos: f64,
    pub image_width: u32,
    pub audio_bitrate: String,
    pub audio_ext: String,
    pub audio_target: AudioTarget,
    pub media_dir: Option<PathBuf>,
    pub prefix: String,
    pub extract_audio: bool,
    pub extract_image: bool,
}

impl Default for MediaOptions {
    fn default() -> Self {
        Self {
            audio_pad_ms: 250,
            screenshot_pos: 0.5,
            image_width: 640,
            audio_bitrate: "128k".to_string(),
            audio_ext: "mp3".to_string(),
            audio_target: AudioTarget::Term,
            media_dir: None,
            prefix: "subs2srs".to_string(),
            extract_audio: true,
            extract_image: true,
        }
    }
}

/// Paths to extracted media files for a single [`Candidate`].
#[derive(Clone, Debug, Default)]
pub struct ExtractedMedia {
    pub audio_path: Option<PathBuf>,
    pub image_path: Option<PathBuf>,
}

/// Produces an Anki-safe filename prefix from a video file path.
pub fn sanitize_prefix(video_path: &Path) -> String {
    let stem = video_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("subs2srs");
    let cleaned: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('_');
    let compact: String = trimmed
        .split('_')
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("_");
    let truncated: String = compact.chars().take(40).collect();
    if truncated.is_empty() {
        "subs2srs".to_string()
    } else {
        truncated
    }
}

fn format_secs(ms: u64) -> String {
    format!("{:.3}", ms as f64 / 1000.0)
}

fn run_ffmpeg(args: &[String]) -> anyhow::Result<()> {
    let output = Command::new("ffmpeg")
        .args(args)
        .output()
        .context("Failed to execute ffmpeg (is ffmpeg installed and on PATH?)")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("ffmpeg exited with {}: {}", output.status, stderr.trim());
    }
    Ok(())
}

/// Extracts (or reuses cached) single-cue screenshot and audio clip in `cache_dir` for GUI preview.
pub fn extract_preview_media(
    video_path: &Path,
    cue_index: usize,
    start_ms: u64,
    end_ms: u64,
    cache_dir: &Path,
    opts: &MediaOptions,
) -> anyhow::Result<ExtractedMedia> {
    if !video_path.exists() {
        bail!("Video file does not exist: {}", video_path.display());
    }
    std::fs::create_dir_all(cache_dir)
        .with_context(|| format!("Failed to create cache dir {}", cache_dir.display()))?;

    let prefix = if opts.prefix.is_empty() {
        sanitize_prefix(video_path)
    } else {
        opts.prefix.clone()
    };
    let pos = opts.screenshot_pos.clamp(0.0, 1.0);
    let video_str = video_path.to_string_lossy().to_string();
    let mut extracted = ExtractedMedia::default();

    if opts.extract_audio {
        let padded_start = start_ms.saturating_sub(opts.audio_pad_ms);
        let padded_end = end_ms.saturating_add(opts.audio_pad_ms);
        let dur_ms = padded_end.saturating_sub(padded_start).max(100);
        let filename = format!("{prefix}_prev_{cue_index}_{padded_start}.{}", opts.audio_ext);
        let audio_path = cache_dir.join(filename);
        if !audio_path.exists() {
            let args = vec![
                "-y".into(),
                "-nostdin".into(),
                "-loglevel".into(),
                "error".into(),
                "-ss".into(),
                format_secs(padded_start),
                "-i".into(),
                video_str.clone(),
                "-t".into(),
                format_secs(dur_ms),
                "-vn".into(),
                "-ac".into(),
                "1".into(),
                "-ar".into(),
                "44100".into(),
                "-b:a".into(),
                opts.audio_bitrate.clone(),
                audio_path.to_string_lossy().to_string(),
            ];
            run_ffmpeg(&args)?;
        }
        extracted.audio_path = Some(audio_path);
    }

    if opts.extract_image {
        let span = end_ms.saturating_sub(start_ms) as f64;
        let mid_ms = start_ms + (span * pos).round() as u64;
        let filename = format!("{prefix}_prev_{cue_index}_{mid_ms}.jpg");
        let image_path = cache_dir.join(filename);
        if !image_path.exists() {
            let scale_filter = format!("scale='min({},iw)':-2", opts.image_width);
            let args = vec![
                "-y".into(),
                "-nostdin".into(),
                "-loglevel".into(),
                "error".into(),
                "-ss".into(),
                format_secs(mid_ms),
                "-i".into(),
                video_str,
                "-frames:v".into(),
                "1".into(),
                "-vf".into(),
                scale_filter,
                "-q:v".into(),
                "4".into(),
                image_path.to_string_lossy().to_string(),
            ];
            run_ffmpeg(&args)?;
        }
        extracted.image_path = Some(image_path);
    }

    Ok(extracted)
}

/// Extracts audio clips and screenshots in parallel for `candidates` into `out_dir`.
pub fn extract_media_for_candidates(
    video_path: &Path,
    candidates: &[Candidate],
    out_dir: &Path,
    opts: &MediaOptions,
) -> anyhow::Result<Vec<ExtractedMedia>> {
    if !video_path.exists() {
        bail!("Video file does not exist: {}", video_path.display());
    }
    std::fs::create_dir_all(out_dir)
        .with_context(|| format!("Failed to create media dir {}", out_dir.display()))?;

    let prefix = if opts.prefix.is_empty() {
        sanitize_prefix(video_path)
    } else {
        opts.prefix.clone()
    };
    let pos = opts.screenshot_pos.clamp(0.0, 1.0);
    let video_str = video_path.to_string_lossy().to_string();

    candidates
        .par_iter()
        .enumerate()
        .map(|(idx, cand)| {
            let mut extracted = ExtractedMedia::default();

            if opts.extract_audio {
                let start_ms = cand.start_ms.saturating_sub(opts.audio_pad_ms);
                let end_ms = cand.end_ms.saturating_add(opts.audio_pad_ms);
                let dur_ms = end_ms.saturating_sub(start_ms).max(100);
                let filename = format!(
                    "{}_{:04}_{}_{}.{}",
                    prefix, idx, cand.cue_index, start_ms, opts.audio_ext
                );
                let audio_path = out_dir.join(filename);
                let args = vec![
                    "-y".into(),
                    "-nostdin".into(),
                    "-loglevel".into(),
                    "error".into(),
                    "-ss".into(),
                    format_secs(start_ms),
                    "-i".into(),
                    video_str.clone(),
                    "-t".into(),
                    format_secs(dur_ms),
                    "-vn".into(),
                    "-ac".into(),
                    "1".into(),
                    "-ar".into(),
                    "44100".into(),
                    "-b:a".into(),
                    opts.audio_bitrate.clone(),
                    audio_path.to_string_lossy().to_string(),
                ];
                run_ffmpeg(&args)?;
                extracted.audio_path = Some(audio_path);
            }

            if opts.extract_image {
                let span = cand.end_ms.saturating_sub(cand.start_ms) as f64;
                let mid_ms = cand.start_ms + (span * pos).round() as u64;
                let filename = format!("{}_{:04}_{}_{}.jpg", prefix, idx, cand.cue_index, mid_ms);
                let image_path = out_dir.join(filename);
                let scale_filter = format!("scale='min({},iw)':-2", opts.image_width);
                let args = vec![
                    "-y".into(),
                    "-nostdin".into(),
                    "-loglevel".into(),
                    "error".into(),
                    "-ss".into(),
                    format_secs(mid_ms),
                    "-i".into(),
                    video_str.clone(),
                    "-frames:v".into(),
                    "1".into(),
                    "-vf".into(),
                    scale_filter,
                    "-q:v".into(),
                    "4".into(),
                    image_path.to_string_lossy().to_string(),
                ];
                run_ffmpeg(&args)?;
                extracted.image_path = Some(image_path);
            }

            Ok(extracted)
        })
        .collect()
}

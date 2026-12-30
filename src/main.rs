use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context};
use clap::{ArgAction, Args, Parser, Subcommand, ValueEnum};
use subs2s_rs::analyzer::{AnalyzeManifest, AnalyzeMode, AnalyzeOptions, Candidate, SortOrder};
use subs2s_rs::builder::{build_notes_from_candidates, export_pairs_to_anki, BuildOptions};
use subs2s_rs::media::{sanitize_prefix, AudioTarget, MediaOptions};
use subs2s_rs::pool::{LemmaOverrideKind, SentencePool};
use subs2s_rs::review::run_interactive_review;
use subs2s_rs::scoring::{default_stopwords, score_pool, ScoringConfig};
use subs2s_rs::srt::{clean_cues, parse_srt_file, CleanOptions};
use tracing_subscriber::EnvFilter;
use yomichan_rs::anki::{DefinitionFormat, DisplayAnki};
use yomichan_rs::Yomichan;

#[derive(Parser, Debug)]
#[command(
    name = "subs2s-rs",
    version,
    about = "Smart subtitle-to-Anki SRS mining & adaptive comprehensible input CLI"
)]
struct Cli {
    /// Path to a .ycd dictionary database file or directory
    #[arg(long, global = true, env = "YOMICHAN_DB", default_value = "db.ycd")]
    db: PathBuf,

    /// Path to the local SQLite sentence pool database
    #[arg(long, global = true, env = "SUBS2S_POOL", default_value = "subs2s_pool.db")]
    pool: PathBuf,

    /// ISO-639 language code override (defaults to profile language in DB)
    #[arg(long, global = true)]
    lang: Option<String>,

    /// AnkiConnect port override
    #[arg(long, global = true, env = "ANKI_CONNECT_PORT")]
    anki_port: Option<String>,

    /// Emit machine-readable JSON on stdout
    #[arg(long, global = true, default_value_t = false)]
    json: bool,

    /// Increase log verbosity (-v info, -vv debug) on stderr
    #[arg(short, long, global = true, action = ArgAction::Count)]
    verbose: u8,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Ingest an SRT episode (+ optional video) into the local SQLite sentence pool
    Ingest(IngestArgs),
    /// Sync Anki card scheduling states (Mature/Review/Learning/New) into the sentence pool
    Sync(SyncArgs),
    /// Score and list top ranked (sentence, target_lemma) pairs from the sentence pool
    Candidates(CandidatesArgs),
    /// Interactive 1-keystroke terminal review (Keep / Recognize / Never-target / Exclude / Undo)
    Review(ReviewArgs),
    /// Manage persistent global lemma overrides (recognize / never-target / clear)
    Override(OverrideArgs),
    /// Export top or kept sentence-target pairs from the pool with ffmpeg media and safe Anki tracking
    Export(ExportArgs),
    /// Stateless: parse and clean an SRT, filter known words, and emit candidates JSON
    Analyze(AnalyzeArgs),
    /// Stateless: slice media with ffmpeg and build Anki Note JSON from candidates JSON
    Build(BuildArgs),
    /// Stateless: analyze an SRT, extract media, and build (or push) Anki Notes in one shot
    Run(RunArgs),
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum DefinitionFormatArg {
    #[default]
    Html,
    Plain,
}

impl From<DefinitionFormatArg> for DefinitionFormat {
    fn from(value: DefinitionFormatArg) -> Self {
        match value {
            DefinitionFormatArg::Html => DefinitionFormat::Html,
            DefinitionFormatArg::Plain => DefinitionFormat::PlainText,
        }
    }
}

#[derive(Args, Debug)]
struct IngestArgs {
    /// Path to input .srt file
    #[arg(long)]
    srt: PathBuf,
    /// Optional path to matching video file (stored for later ffmpeg export)
    #[arg(long)]
    video: Option<PathBuf>,
    /// Episode identifier (defaults to SRT filename stem)
    #[arg(long)]
    episode: Option<String>,
    /// Drop cues longer than this many seconds (0 disables)
    #[arg(long, default_value_t = 12.0)]
    max_cue_secs: f64,
    /// Drop cues shorter than this many milliseconds
    #[arg(long, default_value_t = 200)]
    min_cue_ms: u64,
    /// Maximum gap (ms) between adjacent split cues to merge
    #[arg(long, default_value_t = 500)]
    merge_gap_ms: u64,
    /// Disable merging split sentences across adjacent cues
    #[arg(long, default_value_t = false)]
    no_merge: bool,
    /// Disable filtering of music/credit/non-lexical cues
    #[arg(long, default_value_t = false)]
    no_drop_noise: bool,
}

#[derive(Args, Debug)]
struct SyncArgs {
    /// AnkiConnect card search query (e.g. "deck:deutch")
    #[arg(long)]
    query: String,
    /// Target vocabulary field name on notes
    #[arg(long, default_value = "wordDictionaryForm")]
    field: String,
}

#[derive(Args, Debug)]
struct CandidatesArgs {
    /// Maximum unknown lemmas ceiling (adaptive i+1 -> i+N)
    #[arg(long)]
    max_unknown: Option<usize>,
    /// Maximum number of pairs to display
    #[arg(long, default_value_t = 20)]
    limit: usize,
    /// Show only candidates marked KEEP during review
    #[arg(long, default_value_t = false)]
    kept_only: bool,
    /// Include hygiene-flagged sentences
    #[arg(long, default_value_t = false)]
    include_flagged: bool,
    /// Optional TOML scoring config path
    #[arg(long)]
    config: Option<PathBuf>,
}

#[derive(Args, Debug)]
struct ReviewArgs {
    /// Maximum unknown lemmas ceiling (adaptive i+1 -> i+N)
    #[arg(long)]
    max_unknown: Option<usize>,
    /// Stop after reviewing at most N candidates
    #[arg(long)]
    limit: Option<usize>,
    /// Include hygiene-flagged sentences
    #[arg(long, default_value_t = false)]
    include_flagged: bool,
    /// Optional TOML scoring config path
    #[arg(long)]
    config: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum OverrideActionArg {
    Recognize,
    NeverTarget,
    Clear,
}

#[derive(Args, Debug)]
struct OverrideArgs {
    /// Action to apply to the given lemmas
    #[arg(value_enum)]
    action: OverrideActionArg,
    /// One or more lemmas to update
    #[arg(required = true)]
    lemmas: Vec<String>,
}

#[derive(Args, Debug)]
struct ExportArgs {
    /// Maximum number of pairs to export
    #[arg(long, default_value_t = 20)]
    limit: usize,
    /// Export only candidates marked KEEP during interactive review
    #[arg(long, default_value_t = false)]
    kept_only: bool,
    /// Maximum unknown lemmas ceiling
    #[arg(long)]
    max_unknown: Option<usize>,
    /// Include hygiene-flagged sentences
    #[arg(long, default_value_t = false)]
    include_flagged: bool,
    /// Optional TOML scoring config path
    #[arg(long)]
    config: Option<PathBuf>,
    /// Deduplicate exported batch to at most 1 card per target lemma
    #[arg(long, default_value_t = true)]
    one_per_lemma: bool,
    /// Rendered format for Anki definition and frequency fields
    #[arg(long, value_enum, default_value_t = DefinitionFormatArg::Html)]
    format: DefinitionFormatArg,
    /// Which Anki audio mapping receives the extracted clip
    #[arg(long, value_enum, default_value_t = AudioTarget::Term)]
    audio_target: AudioTarget,
    /// Padding (ms) added before and after cue timestamps for audio clips
    #[arg(long, default_value_t = 250)]
    audio_pad_ms: u64,
    /// Normalized position (0.0..1.0) within cue for screenshot capture
    #[arg(long, default_value_t = 0.5)]
    screenshot_pos: f64,
    /// Max screenshot width in pixels
    #[arg(long, default_value_t = 640)]
    image_width: u32,
    /// Skip audio extraction
    #[arg(long, default_value_t = false)]
    no_audio: bool,
    /// Skip screenshot extraction
    #[arg(long, default_value_t = false)]
    no_image: bool,
    /// Keep extracted media files in this directory
    #[arg(long)]
    media_dir: Option<PathBuf>,
    /// Comma-separated extra tags to attach to built notes
    #[arg(long)]
    tags: Option<String>,
    /// Override configured Anki deck name
    #[arg(long)]
    deck: Option<String>,
    /// Override configured Anki model name
    #[arg(long)]
    model: Option<String>,
    /// Save built notes JSON to file
    #[arg(long)]
    out: Option<PathBuf>,
    /// Push built notes to AnkiConnect and record confirmed note IDs in pool.db
    #[arg(long, default_value_t = false)]
    push: bool,
    /// Allow creating new notes even if duplicates exist in Anki
    #[arg(long, default_value_t = false)]
    allow_duplicates: bool,
    /// Print details of each exported note
    #[arg(long, default_value_t = false)]
    details: bool,
}

#[derive(Args, Debug, Clone)]
struct AnalyzeCommonArgs {
    #[arg(long)]
    srt: PathBuf,
    #[arg(long, value_enum, default_value_t = AnalyzeMode::PerLemma)]
    mode: AnalyzeMode,
    #[arg(long, value_enum, default_value_t = SortOrder::Freq)]
    sort: SortOrder,
    #[arg(long)]
    freq_dict: Option<String>,
    #[arg(long)]
    known_query: Option<String>,
    #[arg(long, default_value = "wordDictionaryForm")]
    known_field: String,
    #[arg(long)]
    known_file: Option<PathBuf>,
    #[arg(long, default_value_t = 12.0)]
    max_cue_secs: f64,
    #[arg(long, default_value_t = 200)]
    min_cue_ms: u64,
    #[arg(long, default_value_t = 500)]
    merge_gap_ms: u64,
    #[arg(long, default_value_t = false)]
    no_merge: bool,
    #[arg(long, default_value_t = false)]
    no_drop_noise: bool,
    #[arg(long)]
    max_freq_rank: Option<i64>,
    #[arg(long, default_value_t = 1)]
    min_unknown: usize,
    #[arg(long)]
    max_unknown: Option<usize>,
    #[arg(long)]
    limit: Option<usize>,
}

#[derive(Args, Debug, Clone)]
struct AnalyzeArgs {
    #[command(flatten)]
    common: AnalyzeCommonArgs,
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Args, Debug, Clone)]
struct MediaBuildFlags {
    #[arg(long)]
    video: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = DefinitionFormatArg::Html)]
    format: DefinitionFormatArg,
    #[arg(long, value_enum, default_value_t = AudioTarget::Term)]
    audio_target: AudioTarget,
    #[arg(long, default_value_t = 250)]
    audio_pad_ms: u64,
    #[arg(long, default_value_t = 0.5)]
    screenshot_pos: f64,
    #[arg(long, default_value_t = 640)]
    image_width: u32,
    #[arg(long, default_value_t = false)]
    no_audio: bool,
    #[arg(long, default_value_t = false)]
    no_image: bool,
    #[arg(long)]
    media_dir: Option<PathBuf>,
    #[arg(long)]
    tags: Option<String>,
    #[arg(long)]
    deck: Option<String>,
    #[arg(long)]
    model: Option<String>,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long, default_value_t = false)]
    push: bool,
    #[arg(long, default_value_t = false)]
    allow_duplicates: bool,
    #[arg(long, default_value_t = false)]
    details: bool,
}

#[derive(Args, Debug)]
struct BuildArgs {
    #[arg(long)]
    candidates: PathBuf,
    #[command(flatten)]
    build: MediaBuildFlags,
}

#[derive(Args, Debug)]
struct RunArgs {
    #[command(flatten)]
    analyze: AnalyzeCommonArgs,
    #[arg(long)]
    save_candidates: Option<PathBuf>,
    #[command(flatten)]
    build: MediaBuildFlags,
}

fn init_tracing(verbose: u8) {
    let level = match verbose {
        0 => "warn",
        1 => "info",
        _ => "debug",
    };
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(level));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();
}

fn load_scoring_config(
    path: Option<&Path>,
    max_unknown: Option<usize>,
    include_flagged: bool,
) -> anyhow::Result<ScoringConfig> {
    let mut cfg = match path {
        Some(p) => ScoringConfig::from_toml_file(p)?,
        None => ScoringConfig::default(),
    };
    if let Some(m) = max_unknown {
        cfg.selection.max_unknown = m;
    }
    if include_flagged {
        cfg.selection.include_flagged = true;
    }
    Ok(cfg)
}

fn load_known_words(ycd: &Yomichan, args: &AnalyzeCommonArgs) -> anyhow::Result<HashSet<String>> {
    let mut known = HashSet::new();
    if let Some(query) = &args.known_query {
        let values = ycd.anki().find_field_values(query, &args.known_field)?;
        for v in values {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                known.insert(trimmed.to_lowercase());
            }
        }
    }
    if let Some(file_path) = &args.known_file {
        let raw = std::fs::read_to_string(file_path)
            .with_context(|| format!("Failed to read known words file {}", file_path.display()))?;
        let trimmed = raw.trim();
        if trimmed.starts_with('[') {
            let items: Vec<String> = serde_json::from_str(trimmed)
                .with_context(|| format!("Failed to parse JSON array in {}", file_path.display()))?;
            for item in items {
                let t = item.trim();
                if !t.is_empty() {
                    known.insert(t.to_lowercase());
                }
            }
        } else {
            for line in raw.lines() {
                let t = line.trim();
                if !t.is_empty() && !t.starts_with('#') {
                    known.insert(t.to_lowercase());
                }
            }
        }
    }
    Ok(known)
}

fn run_analyze(ycd: &Yomichan, args: &AnalyzeCommonArgs) -> anyhow::Result<AnalyzeManifest> {
    let raw_cues = parse_srt_file(&args.srt)?;
    let total_raw_cues = raw_cues.len();
    let clean_opts = CleanOptions {
        merge_sentences: !args.no_merge,
        merge_gap_ms: args.merge_gap_ms,
        max_cue_secs: args.max_cue_secs,
        min_cue_ms: args.min_cue_ms,
        drop_noise: !args.no_drop_noise,
    };
    let cleaned = clean_cues(raw_cues, &clean_opts);
    let cleaned_cues = cleaned.len();

    let known = load_known_words(ycd, args)?;
    let analyze_opts = AnalyzeOptions {
        mode: args.mode,
        sort: args.sort,
        freq_dict: args.freq_dict.clone(),
        max_freq_rank: args.max_freq_rank,
        min_unknown: args.min_unknown,
        max_unknown: args.max_unknown,
        limit: args.limit,
    };
    let candidates = subs2s_rs::analyze_cues(ycd, &cleaned, &known, &analyze_opts)?;

    Ok(AnalyzeManifest {
        source_srt: Some(args.srt.display().to_string()),
        language: ycd.language()?,
        mode: args.mode,
        total_raw_cues,
        cleaned_cues,
        known_words_count: known.len(),
        candidates,
    })
}

fn write_manifest(path: &PathBuf, manifest: &AnalyzeManifest) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let file = std::fs::File::create(path)
        .with_context(|| format!("Failed to create {}", path.display()))?;
    serde_json::to_writer_pretty(file, manifest)?;
    Ok(())
}

fn parse_csv_tags(raw: Option<&str>) -> Vec<String> {
    raw.map(|s| {
        s.split(',')
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(ToOwned::to_owned)
            .collect()
    })
    .unwrap_or_default()
}

fn to_build_options(flags: &MediaBuildFlags) -> BuildOptions {
    let prefix = flags
        .video
        .as_deref()
        .map(sanitize_prefix)
        .unwrap_or_else(|| "subs2srs".to_string());
    BuildOptions {
        definition_format: flags.format.into(),
        extra_tags: parse_csv_tags(flags.tags.as_deref()),
        deck_override: flags.deck.clone(),
        model_override: flags.model.clone(),
        allow_duplicates: flags.allow_duplicates,
        media: MediaOptions {
            audio_pad_ms: flags.audio_pad_ms,
            screenshot_pos: flags.screenshot_pos,
            image_width: flags.image_width,
            audio_target: flags.audio_target,
            media_dir: flags.media_dir.clone(),
            prefix,
            extract_audio: !flags.no_audio,
            extract_image: !flags.no_image,
            ..Default::default()
        },
    }
}

fn finalize_notes(
    ycd: &Yomichan,
    candidates: &[Candidate],
    notes: Vec<yomichan_rs::anki::Note>,
    flags: &MediaBuildFlags,
    json_output: bool,
) -> anyhow::Result<()> {
    if let Some(out_path) = &flags.out {
        DisplayAnki::save_notes(out_path, &notes)?;
    }

    let pushed_ids = if flags.push {
        Some(ycd.anki().add_notes_with_options(&notes, flags.allow_duplicates)?)
    } else {
        None
    };

    if json_output || (flags.out.is_none() && !flags.push) {
        if flags.out.is_none() && !flags.push {
            println!("{}", serde_json::to_string_pretty(&notes)?);
        } else {
            let added = pushed_ids
                .as_ref()
                .map(|ids| ids.iter().filter(|id| id.is_some()).count());
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "notes_built": notes.len(),
                    "out": flags.out.as_ref().map(|p| p.display().to_string()),
                    "pushed_ids": pushed_ids,
                    "added": added,
                }))?
            );
        }
    } else {
        if flags.details {
            let total = notes.len();
            for (i, (cand, note)) in candidates.iter().zip(notes.iter()).enumerate() {
                println!(
                    "[{}/{}] '{}' (from '{}') -> {}/{} | \"{}\" [audio: {}, image: {}]",
                    i + 1,
                    total,
                    cand.lemma,
                    cand.surface,
                    note.deck_name(),
                    note.model_name(),
                    cand.sentence,
                    if note.has_audio() { "yes" } else { "no" },
                    if note.has_picture() { "yes" } else { "no" }
                );
            }
        }
        if let Some(out_path) = &flags.out {
            println!("Built {} note(s) -> {}", notes.len(), out_path.display());
        }
        if let Some(ids) = &pushed_ids {
            let added = ids.iter().filter(|id| id.is_some()).count();
            println!(
                "Pushed {} note(s) to Anki ({} added, {} skipped).",
                ids.len(),
                added,
                ids.len() - added
            );
        }
    }

    Ok(())
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    init_tracing(cli.verbose);

    let ycd = Yomichan::new(&cli.db)?;
    if let Some(lang) = &cli.lang {
        ycd.set_language(lang)?;
    }
    if let Some(port) = &cli.anki_port {
        ycd.anki().set_port(port);
    }

    let lang = ycd.language().unwrap_or_default();
    let stopwords = default_stopwords(&lang);

    match cli.command {
        Command::Ingest(args) => {
            let mut pool = SentencePool::open(&cli.pool)?;
            let episode = args.episode.unwrap_or_else(|| {
                args.srt
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("episode")
                    .to_string()
            });
            let clean_opts = CleanOptions {
                merge_sentences: !args.no_merge,
                merge_gap_ms: args.merge_gap_ms,
                max_cue_secs: args.max_cue_secs,
                min_cue_ms: args.min_cue_ms,
                drop_noise: !args.no_drop_noise,
            };
            let stats = pool.ingest_episode(
                &ycd,
                &args.srt,
                args.video.as_deref(),
                &episode,
                &clean_opts,
            )?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&stats)?);
            } else {
                println!(
                    "Ingested '{}' ({} raw -> {} cleaned cues): {} new sentence(s), {} reused, {} flagged -> {}",
                    stats.episode_name,
                    stats.raw_cues,
                    stats.cleaned_cues,
                    stats.new_sentences,
                    stats.reused_sentences,
                    stats.flagged_sentences,
                    cli.pool.display()
                );
            }
        }
        Command::Sync(args) => {
            let mut pool = SentencePool::open(&cli.pool)?;
            let map = ycd.anki().fetch_knowledge_map(&args.query, &args.field)?;
            let count = pool.sync_anki_knowledge(&map)?;
            let (mut mature, mut review, mut learning, mut new_c) = (0usize, 0, 0, 0);
            for k in map.values() {
                match k.state {
                    yomichan_rs::anki::KnowledgeState::Mature => mature += 1,
                    yomichan_rs::anki::KnowledgeState::Review => review += 1,
                    yomichan_rs::anki::KnowledgeState::Learning => learning += 1,
                    yomichan_rs::anki::KnowledgeState::New => new_c += 1,
                    yomichan_rs::anki::KnowledgeState::Unknown => {}
                }
            }
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "synced_lemmas": count,
                        "mature": mature,
                        "review": review,
                        "learning": learning,
                        "new": new_c,
                    }))?
                );
            } else {
                println!(
                    "Synced {} lemma(s) from Anki (mature: {}, review: {}, learning: {}, new: {}) -> {}",
                    count,
                    mature,
                    review,
                    learning,
                    new_c,
                    cli.pool.display()
                );
            }
        }
        Command::Candidates(args) => {
            let pool = SentencePool::open(&cli.pool)?;
            let cfg = load_scoring_config(
                args.config.as_deref(),
                args.max_unknown,
                args.include_flagged,
            )?;
            let mut pairs = score_pool(&pool, &ycd, &cfg, &stopwords)?;
            if args.kept_only {
                pairs.retain(|p| p.decision.as_deref() == Some("keep"));
            }
            let total = pairs.len();
            pairs.truncate(args.limit);
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&pairs)?);
            } else {
                println!(
                    "Showing {}/{} eligible (sentence, target) pair(s) (max_unknown: {}):",
                    pairs.len(),
                    total,
                    cfg.selection.max_unknown
                );
                for (i, p) in pairs.iter().enumerate() {
                    let rank = p
                        .best_freq_rank
                        .map(|r| r.to_string())
                        .unwrap_or_else(|| "-".to_string());
                    let reinf = if p.reinforces.is_empty() {
                        String::new()
                    } else {
                        format!(" | reinf:[{}]", p.reinforces.join(","))
                    };
                    println!(
                        "{:>3}. [i+{} | diff:{:.2} | val:{:.3} | freq:{:>5} | unlk:{:>2}{}] {} ({}) — {}",
                        i + 1,
                        p.unknown_count,
                        p.weighted_difficulty,
                        p.value_score,
                        rank,
                        p.raw_unlock_count,
                        reinf,
                        p.target_lemma,
                        p.target_surface,
                        p.sentence
                    );
                }
            }
        }
        Command::Review(args) => {
            let pool = SentencePool::open(&cli.pool)?;
            let cfg = load_scoring_config(
                args.config.as_deref(),
                args.max_unknown,
                args.include_flagged,
            )?;
            run_interactive_review(&pool, &ycd, &cfg, &stopwords, args.limit)?;
        }
        Command::Override(args) => {
            let pool = SentencePool::open(&cli.pool)?;
            for lemma in &args.lemmas {
                match args.action {
                    OverrideActionArg::Recognize => {
                        pool.set_lemma_override(lemma, LemmaOverrideKind::Recognized)?;
                    }
                    OverrideActionArg::NeverTarget => {
                        pool.set_lemma_override(lemma, LemmaOverrideKind::NeverTarget)?;
                    }
                    OverrideActionArg::Clear => {
                        pool.remove_lemma_override(lemma)?;
                    }
                }
            }
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "action": format!("{:?}", args.action),
                        "lemmas": args.lemmas,
                    }))?
                );
            } else {
                println!("Updated {} lemma override(s).", args.lemmas.len());
            }
        }
        Command::Export(args) => {
            let pool = SentencePool::open(&cli.pool)?;
            let cfg = load_scoring_config(
                args.config.as_deref(),
                args.max_unknown,
                args.include_flagged,
            )?;
            let mut pairs = score_pool(&pool, &ycd, &cfg, &stopwords)?;
            if args.kept_only {
                pairs.retain(|p| p.decision.as_deref() == Some("keep"));
            }
            if args.one_per_lemma {
                let mut seen = HashSet::new();
                pairs.retain(|p| seen.insert(p.target_lemma_lower.clone()));
            }
            pairs.truncate(args.limit);
            if pairs.is_empty() {
                bail!("No eligible candidates available to export.");
            }

            let base_opts = BuildOptions {
                definition_format: args.format.into(),
                extra_tags: parse_csv_tags(args.tags.as_deref()),
                deck_override: args.deck.clone(),
                model_override: args.model.clone(),
                allow_duplicates: args.allow_duplicates,
                media: MediaOptions {
                    audio_pad_ms: args.audio_pad_ms,
                    screenshot_pos: args.screenshot_pos,
                    image_width: args.image_width,
                    audio_target: args.audio_target,
                    media_dir: args.media_dir.clone(),
                    extract_audio: !args.no_audio,
                    extract_image: !args.no_image,
                    ..Default::default()
                },
            };
            let (all_notes, report) = export_pairs_to_anki(
                &ycd,
                &pool,
                &pairs,
                &base_opts,
                args.push,
                args.out.as_deref(),
            )?;

            if cli.json || (args.out.is_none() && !args.push) {
                if args.out.is_none() && !args.push {
                    println!("{}", serde_json::to_string_pretty(&all_notes)?);
                } else {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "exported_count": all_notes.len(),
                            "out": args.out.as_ref().map(|p| p.display().to_string()),
                            "pushed_ids": if args.push { Some(&report.pushed_ids) } else { None },
                            "added": if args.push { Some(report.added) } else { None },
                            "skipped_duplicates": report.skipped_duplicates,
                        }))?
                    );
                }
            } else {
                if args.details {
                    for (i, (pair, note)) in pairs.iter().zip(all_notes.iter()).enumerate() {
                        println!(
                            "[{}/{}] [i+{} | val:{:.3}] '{}' (from '{}') -> {}/{} | \"{}\" [audio: {}, image: {}]",
                            i + 1,
                            all_notes.len(),
                            pair.unknown_count,
                            pair.value_score,
                            pair.target_lemma,
                            pair.target_surface,
                            note.deck_name(),
                            note.model_name(),
                            pair.sentence,
                            if note.has_audio() { "yes" } else { "no" },
                            if note.has_picture() { "yes" } else { "no" }
                        );
                    }
                }
                if let Some(out_path) = &args.out {
                    println!("Exported {} note(s) -> {}", all_notes.len(), out_path.display());
                }
                if args.push {
                    println!(
                        "Pushed {} note(s) to Anki ({} recorded in pool, {} skipped).",
                        report.total,
                        report.added,
                        report.total - report.added
                    );
                    if !report.skipped_duplicates.is_empty() {
                        println!(
                            "Skipped duplicate(s) already in Anki: {}",
                            report.skipped_duplicates.join(", ")
                        );
                    }
                }
            }
        }
        Command::Analyze(args) => {
            let manifest = run_analyze(&ycd, &args.common)?;
            if let Some(out_path) = &args.out {
                write_manifest(out_path, &manifest)?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "out": out_path.display().to_string(),
                            "total_raw_cues": manifest.total_raw_cues,
                            "cleaned_cues": manifest.cleaned_cues,
                            "known_words_count": manifest.known_words_count,
                            "candidates_count": manifest.candidates.len(),
                        }))?
                    );
                } else {
                    println!(
                        "Analyzed {} raw -> {} cleaned cues (known: {}): {} candidate(s) -> {}",
                        manifest.total_raw_cues,
                        manifest.cleaned_cues,
                        manifest.known_words_count,
                        manifest.candidates.len(),
                        out_path.display()
                    );
                }
            } else if cli.json {
                println!("{}", serde_json::to_string_pretty(&manifest)?);
            } else {
                println!(
                    "Analyzed {} raw -> {} cleaned cues (known: {}): {} candidate(s)",
                    manifest.total_raw_cues,
                    manifest.cleaned_cues,
                    manifest.known_words_count,
                    manifest.candidates.len()
                );
                for (i, c) in manifest.candidates.iter().take(20).enumerate() {
                    let rank = c
                        .best_freq_rank
                        .map(|r| r.to_string())
                        .unwrap_or_else(|| "-".to_string());
                    println!(
                        "{:>3}. [freq:{:>6} | unk:{}] {} ({}) — {}",
                        i + 1,
                        rank,
                        c.unknown_count,
                        c.lemma,
                        c.surface,
                        c.sentence
                    );
                }
            }
        }
        Command::Build(args) => {
            let file = std::fs::File::open(&args.candidates)
                .with_context(|| format!("Failed to open {}", args.candidates.display()))?;
            let manifest: AnalyzeManifest = serde_json::from_reader(file).with_context(|| {
                format!("Failed to parse candidates JSON {}", args.candidates.display())
            })?;
            let build_opts = to_build_options(&args.build);
            let notes = build_notes_from_candidates(
                &ycd,
                &manifest.candidates,
                args.build.video.as_deref(),
                &build_opts,
            )?;
            finalize_notes(&ycd, &manifest.candidates, notes, &args.build, cli.json)?;
        }
        Command::Run(args) => {
            let manifest = run_analyze(&ycd, &args.analyze)?;
            if let Some(save_path) = &args.save_candidates {
                write_manifest(save_path, &manifest)?;
            }
            let build_opts = to_build_options(&args.build);
            let notes = build_notes_from_candidates(
                &ycd,
                &manifest.candidates,
                args.build.video.as_deref(),
                &build_opts,
            )?;
            finalize_notes(&ycd, &manifest.candidates, notes, &args.build, cli.json)?;
        }
    }

    Ok(())
}

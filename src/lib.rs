pub mod analyzer;
pub mod builder;
pub mod media;
pub mod pool;
pub mod review;
pub mod scoring;
pub mod srt;

pub use analyzer::{
    analyze_cues, highlight_surface, pick_best_entry, AnalyzeManifest, AnalyzeMode,
    AnalyzeOptions, Candidate, SortOrder,
};
pub use builder::{
    build_notes_from_candidates, default_export_tags, export_pairs_to_anki,
    scored_pair_to_candidate, BuildOptions, ExportReport,
};
pub use media::{
    extract_media_for_candidates, extract_preview_media, AudioTarget, ExtractedMedia, MediaOptions,
};
pub use pool::{
    EpisodeSummary, HygieneStatus, IngestStats, LemmaOverrideKind, PoolSummary, PooledLemma,
    PooledSentence, SentencePool,
};
pub use scoring::{
    default_stopwords, score_pool, ScoredPair, ScoringConfig, SelectionConfig, ValueBreakdown,
    WeightsConfig,
};
pub use srt::{clean_cues, is_noise_cue, merge_split_cues, parse_srt, parse_srt_file, CleanOptions, Cue};

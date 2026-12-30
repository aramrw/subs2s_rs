use std::collections::HashSet;
use std::io::{self, Write};

use crossterm::cursor::MoveTo;
use crossterm::event::{self, Event, KeyCode, KeyModifiers};
use crossterm::execute;
use crossterm::style::Stylize;
use crossterm::terminal::{disable_raw_mode, enable_raw_mode, Clear, ClearType};
use yomichan_rs::anki::{format_definitions, DefinitionFormat};
use yomichan_rs::Yomichan;

use crate::analyzer::pick_best_entry;
use crate::pool::{LemmaOverrideKind, SentencePool};
use crate::scoring::{score_pool, ScoredPair, ScoringConfig};

struct RawModeGuard;
impl RawModeGuard {
    fn enter() -> anyhow::Result<Self> {
        enable_raw_mode()?;
        Ok(Self)
    }
}
impl Drop for RawModeGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
    }
}

#[derive(Clone, Debug)]
enum UndoAction {
    Decision {
        sentence_id: i64,
        lemma_lower: String,
        prev_decision: Option<String>,
    },
    LemmaOverride {
        lemma_lower: String,
        prev_override: Option<LemmaOverrideKind>,
    },
    ExcludeSentence {
        sentence_id: i64,
    },
}

fn read_single_key() -> anyhow::Result<KeyCode> {
    loop {
        if let Event::Key(key_ev) = event::read()? {
            if key_ev.modifiers.contains(KeyModifiers::CONTROL)
                && matches!(key_ev.code, KeyCode::Char('c') | KeyCode::Char('C'))
            {
                return Ok(KeyCode::Char('q'));
            }
            return Ok(key_ev.code);
        }
    }
}

fn lookup_definition_lines(ycd: &Yomichan, target_lemma: &str) -> Vec<String> {
    let Ok(res) = ycd.search(target_lemma) else {
        return Vec::new();
    };
    for seg in &res.segments {
        if let Some(entry) = pick_best_entry(&seg.entries, target_lemma) {
            let plain = format_definitions(entry, DefinitionFormat::PlainText);
            let lines: Vec<String> = plain
                .lines()
                .map(|l| l.trim_end().to_string())
                .filter(|l| {
                    let t = l.trim();
                    !t.is_empty() && t != "-"
                })
                .collect();
            if !lines.is_empty() {
                return lines;
            }
        }
    }
    Vec::new()
}

fn highlight_sentence_ansi(sentence: &str, surface: &str) -> String {
    if surface.is_empty() {
        return sentence.to_string().bold().white().to_string();
    }
    let pos_len = sentence
        .find(surface)
        .map(|pos| (pos, surface.len()))
        .or_else(|| {
            let lower_s = sentence.to_lowercase();
            let lower_t = surface.to_lowercase();
            lower_s.find(&lower_t).and_then(|pos| {
                let end = pos + lower_t.len();
                (sentence.is_char_boundary(pos) && sentence.is_char_boundary(end))
                    .then_some((pos, lower_t.len()))
            })
        });

    if let Some((pos, len)) = pos_len {
        let before = &sentence[..pos];
        let matched = &sentence[pos..pos + len];
        let after = &sentence[pos + len..];
        format!(
            "{}{}{}",
            before.bold().white(),
            matched.bold().yellow().underlined(),
            after.bold().white()
        )
    } else {
        sentence.to_string().bold().white().to_string()
    }
}

fn format_definition_block(lines: &[String]) -> String {
    const MAX_LINES: usize = 18;
    if lines.is_empty() {
        return format!("  {}", "(no definition)".dark_grey());
    }

    let mut out = Vec::new();
    let mut in_meta = false;
    for line in lines.iter().take(MAX_LINES) {
        let trimmed = line.trim();
        if trimmed == "Grammar" || trimmed == "Etymology" || trimmed == "Cognates" {
            in_meta = true;
            out.push(format!("  {}", trimmed.dark_grey().bold()));
            continue;
        }
        if trimmed.starts_with("Wiktionary") {
            out.push(format!("  {}", trimmed.dark_grey()));
            continue;
        }
        // Once we hit a short POS tag or a gloss line after Grammar/Etymology, switch back to bright text.
        if in_meta && (trimmed.len() <= 8 || trimmed.starts_with("- ")) {
            in_meta = false;
        }
        if in_meta {
            out.push(format!("  {}", line.as_str().dark_grey()));
        } else {
            out.push(format!("  {}", line.as_str().white()));
        }
    }
    if lines.len() > MAX_LINES {
        out.push(format!(
            "  {}",
            format!("... (+{} more lines)", lines.len() - MAX_LINES).dark_grey()
        ));
    }
    out.join("\r\n")
}

fn render_candidate(
    idx: usize,
    total: usize,
    pair: &ScoredPair,
    def_lines: &[String],
    undo_len: usize,
    last_status: Option<&str>,
) -> io::Result<()> {
    let mut out = io::stdout();
    execute!(out, Clear(ClearType::All), MoveTo(0, 0))?;
    let rank_str = pair
        .best_freq_rank
        .map(|r| {
            let dict = pair.best_freq_dict.as_deref().unwrap_or("");
            if dict.is_empty() {
                format!("{r}")
            } else {
                format!("{r} ({dict})")
            }
        })
        .unwrap_or_else(|| "-".to_string());
    let reinforces = if pair.reinforces.is_empty() {
        "none".dark_grey().to_string()
    } else {
        pair.reinforces.join(", ").green().to_string()
    };

    let sep_top = "============================================================".dark_grey();
    let sep_mid = "------------------------------------------------------------".dark_grey();
    let tier_tag = match pair.unknown_count {
        1 => format!("[i+{}]", pair.unknown_count).bold().green(),
        2 => format!("[i+{}]", pair.unknown_count).bold().yellow(),
        _ => format!("[i+{}]", pair.unknown_count).bold().red(),
    };
    let sentence_hl = highlight_sentence_ansi(&pair.sentence, &pair.target_surface);
    let def_block = format_definition_block(def_lines);

    let status_line = last_status
        .map(|s| format!("{}\r\n", s.dim()))
        .unwrap_or_default();

    write!(
        out,
        "{status_line}{sep_top}\r\n\
         {}   {tier_tag}   {} {}\r\n\
         {} {} {}\r\n\
         {} {sentence_hl}\r\n\
         {}\r\n\
         {def_block}\r\n\
         {sep_mid}\r\n\
         {} {} ({})\r\n\
         {} {:.2}\r\n\
         {} {}\r\n\
         {} {:.1}  [{reinforces}]\r\n\
         {} {}\r\n\
         {} {} sent(s) / {} token(s)\r\n\
         {} {}  {}\r\n\
         {sep_mid}\r\n\
         {}  {}  {}  {}  {}  {}  {}\r\n> ",
        format!("Candidate #{}/{}", idx + 1, total).bold().cyan(),
        "Episode:".dark_grey(),
        pair.episode_name.as_str().white(),
        "Target:".dark_grey(),
        pair.target_lemma.as_str().bold().yellow(),
        format!("(surface: {})", pair.target_surface).dark_grey(),
        ">".bold().cyan(),
        "Definition:".bold().cyan(),
        "Unknown lemmas      :".dark_grey(),
        pair.unknown_count,
        pair.unknown_lemmas.join(", ").yellow(),
        "Weighted difficulty :".dark_grey(),
        pair.weighted_difficulty,
        "Frequency rank      :".dark_grey(),
        rank_str.cyan(),
        "Reinforcement       :".dark_grey(),
        pair.raw_reinforcement,
        "Unlock count (i+2->1):".dark_grey(),
        pair.raw_unlock_count,
        "Personal corpus     :".dark_grey(),
        pair.personal_sentence_count,
        pair.personal_token_count,
        "Value score         :".dark_grey(),
        format!("{:.3}", pair.value_score).bold().green(),
        format!(
            "(freq:{:.2} corp:{:.2} unlock:{:.2} reinf:{:.2})",
            pair.breakdown.target_frequency,
            pair.breakdown.personal_frequency,
            pair.breakdown.unlock_count,
            pair.breakdown.reinforcement
        )
        .dark_grey(),
        format!("[{}]eep", "K".bold().green()),
        format!("[{}]ecognize word", "R".bold().cyan()),
        format!("[{}]ever target", "N".bold().red()),
        format!("[{}]xclude sentence", "E".bold().yellow()),
        format!("[{}]kip", "S".bold().white()),
        format!("[{}]ndo({undo_len})", "U".bold().magenta()),
        format!("[{}]uit", "Q".bold().dark_grey()),
    )?;
    out.flush()
}

/// Interactive single-keystroke terminal review loop with live re-scoring and full undo.
pub fn run_interactive_review(
    pool: &SentencePool,
    ycd: &Yomichan,
    cfg: &ScoringConfig,
    stopwords: &HashSet<String>,
    limit: Option<usize>,
) -> anyhow::Result<()> {
    let _guard = RawModeGuard::enter()?;
    let mut undo_stack: Vec<UndoAction> = Vec::new();
    let mut reviewed_count = 0usize;
    let mut last_status: Option<String> = None;

    loop {
        if limit.is_some_and(|max| reviewed_count >= max) {
            print!("\r\nReached review limit ({reviewed_count}).\r\n");
            break;
        }

        let all_pairs = score_pool(pool, ycd, cfg, stopwords)?;
        let kept_lemmas: HashSet<String> = all_pairs
            .iter()
            .filter(|p| p.decision.as_deref() == Some("keep"))
            .map(|p| p.target_lemma_lower.clone())
            .collect();
        let pending: Vec<ScoredPair> = all_pairs
            .into_iter()
            .filter(|p| p.decision.is_none() && !kept_lemmas.contains(&p.target_lemma_lower))
            .collect();

        if pending.is_empty() {
            print!("\r\nNo more pending candidates to review.\r\n");
            break;
        }

        let current = &pending[0];
        let def_lines = lookup_definition_lines(ycd, &current.target_lemma);
        render_candidate(
            reviewed_count,
            reviewed_count + pending.len(),
            current,
            &def_lines,
            undo_stack.len(),
            last_status.as_deref(),
        )?;

        match read_single_key()? {
            KeyCode::Char('k') | KeyCode::Char('K') => {
                let prev = pool.get_candidate_decision(current.sentence_id, &current.target_lemma_lower)?;
                pool.set_candidate_decision(current.sentence_id, &current.target_lemma_lower, "keep")?;
                undo_stack.push(UndoAction::Decision {
                    sentence_id: current.sentence_id,
                    lemma_lower: current.target_lemma_lower.clone(),
                    prev_decision: prev,
                });
                reviewed_count += 1;
                last_status = Some(format!("KEEP '{}'", current.target_lemma));
            }
            KeyCode::Char('s') | KeyCode::Char('S') => {
                let prev = pool.get_candidate_decision(current.sentence_id, &current.target_lemma_lower)?;
                pool.set_candidate_decision(current.sentence_id, &current.target_lemma_lower, "skip")?;
                undo_stack.push(UndoAction::Decision {
                    sentence_id: current.sentence_id,
                    lemma_lower: current.target_lemma_lower.clone(),
                    prev_decision: prev,
                });
                reviewed_count += 1;
                last_status = Some(format!("SKIP '{}'", current.target_lemma));
            }
            KeyCode::Char('r') | KeyCode::Char('R') => {
                let prev = pool.get_lemma_override(&current.target_lemma_lower)?;
                pool.set_lemma_override(&current.target_lemma_lower, LemmaOverrideKind::Recognized)?;
                undo_stack.push(UndoAction::LemmaOverride {
                    lemma_lower: current.target_lemma_lower.clone(),
                    prev_override: prev,
                });
                reviewed_count += 1;
                last_status = Some(format!("RECOGNIZED '{}' (global; re-scored)", current.target_lemma));
            }
            KeyCode::Char('n') | KeyCode::Char('N') => {
                let prev = pool.get_lemma_override(&current.target_lemma_lower)?;
                pool.set_lemma_override(&current.target_lemma_lower, LemmaOverrideKind::NeverTarget)?;
                undo_stack.push(UndoAction::LemmaOverride {
                    lemma_lower: current.target_lemma_lower.clone(),
                    prev_override: prev,
                });
                reviewed_count += 1;
                last_status = Some(format!("NEVER TARGET '{}' (global)", current.target_lemma));
            }
            KeyCode::Char('e') | KeyCode::Char('E') => {
                pool.exclude_sentence(current.sentence_id, Some("excluded in review"))?;
                undo_stack.push(UndoAction::ExcludeSentence {
                    sentence_id: current.sentence_id,
                });
                reviewed_count += 1;
                last_status = Some(format!("EXCLUDED sentence #{}", current.sentence_id));
            }
            KeyCode::Char('u') | KeyCode::Char('U') => {
                if let Some(last) = undo_stack.pop() {
                    match last {
                        UndoAction::Decision {
                            sentence_id,
                            lemma_lower,
                            prev_decision,
                        } => {
                            match prev_decision {
                                Some(d) => pool.set_candidate_decision(sentence_id, &lemma_lower, &d)?,
                                None => pool.remove_candidate_decision(sentence_id, &lemma_lower)?,
                            }
                        }
                        UndoAction::LemmaOverride {
                            lemma_lower,
                            prev_override,
                        } => match prev_override {
                            Some(k) => pool.set_lemma_override(&lemma_lower, k)?,
                            None => pool.remove_lemma_override(&lemma_lower)?,
                        },
                        UndoAction::ExcludeSentence { sentence_id } => {
                            pool.unexclude_sentence(sentence_id)?;
                        }
                    }
                    reviewed_count = reviewed_count.saturating_sub(1);
                    last_status = Some("UNDONE last action.".to_string());
                } else {
                    last_status = Some("Nothing to undo.".to_string());
                }
            }
            KeyCode::Char('q') | KeyCode::Char('Q') | KeyCode::Esc => {
                print!("\r\nQUIT review.\r\n");
                break;
            }
            _ => {}
        }
    }

    Ok(())
}

```markdown
# subs2srs-rs — Architectural Context & Design Decisions

## 1. Core Mental Model
This is **not** a static `subs2srs` deck generator or a rigid textbook curriculum builder. It is a **dynamic, self-updating comprehensible input filter** over a local media corpus.

* **Separation of Concerns:**
  * **Anki** is the source of truth for *what I currently know*.
  * **Rust + local SQLite** is the source of truth for *all available sentences, their difficulty, and export state*.
* **Core Loop:** As my Anki vocabulary matures, re-running the tool re-scores the local sentence pool. Sentences that were `i+4` last month naturally drop to `i+1` and automatically promote themselves for export.

---

## 2. What Was Explicitly Cut or Deferred (Do Not Build for v1)
To keep v1 fast, deterministic, and shippable, we intentionally rejected or deferred the following:

* **No Local LLM in the Sorting Pipeline:** LLMs are bad at global set math across thousands of sentences and unnecessary for difficulty scoring. (Optional v2+ addition: tiny-context LLM passes *only* for ASR cleanup, idiom detection, or domain/usefulness tagging—never for ordering.)
* **No LoRA / Personalization ML:** Deferred indefinitely.
* **No Full Iterative Curriculum Ladder:** Instead of computing a complex multi-step `i+1 → i+2 → i+3` dependency chain, v1 uses simple `i+1` filtering + a lightweight frequency/unlock tie-breaker.
* **No Suspended Pool Inside Anki:** Do **not** push thousands of suspended cards into Anki and toggle suspend flags. It bloats the Anki DB and slows sync. Keep the `SUSPEND` pool entirely in local SQLite and only export the final promoted `KEEP` batch.
* **No Direct `collection.anki2` Reads or Custom FSRS Math:** Reading Anki's SQLite directly requires handling DB locks and re-implementing forgetting curves. Standard AnkiConnect (`findCards` + `cardsInfo`) using `queue` and `interval` (or FSRS `prop:s>=21` in `findCards` search queries) is ~95% as accurate with minimal complexity.

---

## 3. v1 Architecture & Data Flow

### Step 1: Anki Knowledge Sync (AnkiConnect)
* Pull scheduling state via `findCards` + `cardsInfo`.
* **Crucial:** Map vocabulary from the **specific target-word note field**, not arbitrary card fronts/backs, so multi-card notes don't double-count or conflict.
* Build a `HashMap<Lemma, KnowledgeState>`:
  * `Mature`: `ivl >= 21` (or FSRS `prop:s>=21`)
  * `Review`: Reviewed, not yet mature (`is:review` includes lapsed cards, so don't treat it as mature)
  * `Learning`: Active learning/relearning
  * `New`: In Anki, never reviewed — **must be treated as Unknown for sentence comprehension**
  * `Unknown`: Not in Anki at all

### Step 2: Local Sentence Pool (SQLite, not `postcard`)
* Chosen over `postcard` so we can query by unknown lemma, update difficulty scores in place, track rejection reasons, and prevent duplicates.
* Store per sentence:
  * Stable `content_hash` (prevents duplicate imports across re-runs)
  * Source episode, timestamps, raw text, and normalized/lemmatized tokens
  * Status: `KEEP` (eligible), `SUSPEND` (too hard now, re-evaluate later), `DELETE` (broken/excluded)
  * `anki_note_id` (nullable; populated only after confirmed export)

### Step 3: Deterministic Difficulty Scoring
* Score every unexported sentence against the Anki `HashMap`.
* **Count unique unknown lemmas, not raw token occurrences** (repeating the same unknown word twice in one sentence is still `i+1`).
* Track `known`, `learning`, `new`, `missing`, and `unique_unknown_lemmas`.
* Keep `difficulty` conceptually separate from `usefulness` (even if v1 only uses corpus frequency for usefulness).

### Step 4: Ranking & Safe Export
* Filter to eligible `i+1` (`unique_unknown_lemmas == 1`).
* **Tie-breaker for large pools (e.g., a full season):**
  * *v1:* Rank by **in-corpus frequency** of the 1 unknown lemma (descending).
  * *v1.5 upgrade:* Rank by **`unlock_count`** (how many `i+2` sentences in the `SUSPEND` pool drop to `i+1` once this lemma is learned), with a secondary tie-breaker favoring sentences that reinforce `Learning` words.
* Export top `N` cards via AnkiConnect.
* **Idempotency rule:** Only mark a sentence as exported in SQLite *after* AnkiConnect returns a valid `note_id`.

---

## 4. Known Technical Bottleneck to Watch
* **Lemmatization accuracy** is the primary source of noise. Naive word splitting fails on inflections, German separable verbs (*an...fangen*), and compound nouns. The graph/scoring engine is only as clean as the lemmatizer feeding it.

```

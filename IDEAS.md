Gemini's revision is a good improvement. I agree with its overall direction, especially keeping the future sentence pool outside Anki.

I would combine the two approaches, with one important distinction:

**Your Rust program should manage the entire learning pipeline, while Anki should manage the actual learning and review of vocabulary.**

Anki is the source of truth for what you know. Your local database is the source of truth for what sentences are available to learn.

The corpus-frequency tie-breaker is also worth keeping. It gives you a lightweight version of the original curriculum-ladder idea without requiring an actual ladder.

## **Three details I'd tighten further**

### **1. Make the tie-breaker slightly smarter**

Gemini's corpus-frequency score is good, but there is an opportunity to make it more useful.

Suppose you have:

| Sentence | Unknown words          | Difficulty |
| -------- | ---------------------- | ---------- |
| A        | sollen                 | i+1        |
| B        | Ritter, sollen         | i+2        |
| C        | Schwert, sollen        | i+2        |
| D        | Drache, Ritter, sollen | i+3        |

Learning `sollen` makes B and C move from i+2 to i+1.

I'd eventually introduce an `unlock_score`:

```
struct LemmaScore {
    lemma: String,
    candidate_frequency: usize,
    unlock_count: usize,
}
```

- `candidate_frequency`: How many eligible i+1 sentences contain this lemma.
- `unlock_count`: How many future sentences become easier if this lemma is learned.

The second metric is more valuable than raw frequency because it measures actual progression through your corpus.

For v1, however, Gemini's simpler frequency approach is perfectly adequate.

### **2. A small correction to the AnkiConnect implementation**

I'd use `findCards` to retrieve cards by scheduling state, then `cardsInfo` to retrieve their associated note fields and intervals.

`cardsInfo` provides the note ID, card interval, deck, and note fields, among other information. `notesInfo` is also available for retrieving note-level data.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



This distinction matters because one Anki note can generate multiple cards. You don't want to accidentally count one vocabulary word multiple times or assign conflicting knowledge states.

I'd make the vocabulary mapping operate on your actual vocabulary note field, not on arbitrary card fronts and backs.

### **3. SQLite over postcard**

I'd choose SQLite.

Not because postcard is bad, but because you'll eventually want to:

- Track which sentences have been exported.
- Track why a sentence was rejected.
- Update sentence difficulty.
- Store source episode and timestamps.
- Query sentences by unknown lemma.
- Avoid duplicate exports.

SQLite makes these operations straightforward.

I'd also give every sentence a stable ID or content hash so a subsequent import doesn't duplicate previously processed sentences.

## **What I'd actually build**

## **subs2srs-rs architecture**

**1. Anki synchronization**

Retrieve vocabulary, card states, intervals, and lemma information.

**2. Local sentence database**

Store parsed SRT sentences, lemmas, timestamps, and source information.

**3. Difficulty engine**

Calculate unique unknown lemmas, learning burden, and sentence difficulty.

KEEP

Ready to export

SUSPEND

Re-evaluate later

DELETE

Exclude

**4. Anki exporter**

Export a limited batch of eligible, previously unexported sentences. Record successful exports locally.

**Re-run whenever Anki changes**

The local pool is re-evaluated against your latest vocabulary knowledge.

One additional safeguard: only mark a sentence exported after AnkiConnect confirms successful creation. Keep a local export ID so a failed or interrupted export doesn't result in duplicate cards.

**My overall opinion:** Gemini has brought this closer to something you can actually implement. I'd keep its simplified v1, but leave room for the unlock-score improvement.

The feature I'd be most interested in seeing eventually is the automatic promotion of suspended sentences as your Anki vocabulary matures. That's what makes this more than an ordinary subs2srs generator. It becomes a continuously adapting source of comprehensible input.



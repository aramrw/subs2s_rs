# subs2s_rs

Smart subtitle-to-Anki comprehensible-input mining CLI and library built on [`yomichan_rs`](https://github.com/aramrw/yomichan_rs) and `ffmpeg`.

Instead of generating static decks, `subs2s_rs` maintains a local SQLite sentence pool and cross-references your Anki knowledge state via AnkiConnect to score and promote `i+1` sentences as your vocabulary grows.

See [TLDR.md](TLDR.md) for architectural decisions and [IDEAS.md](IDEAS.md) for roadmap notes.

## Features

- SRT parsing, noise filtering, and split-cue merging (`srt`)
- Local SQLite sentence pool with deduplication and hygiene tracking (`pool`)
- Lemmatized analysis and highlighting via `yomichan_rs` (`analyzer`)
- Frequency/unlock-based `i+1` difficulty scoring (`scoring`)
- Interactive terminal review (`review`)
- `ffmpeg` audio/image clip extraction (`media`) and Anki export (`builder`)

## Building

```sh
cargo install --path .
```

## License

GPL-3.0-or-later

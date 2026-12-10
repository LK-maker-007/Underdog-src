# LK-47

A **~3,393 Elo** UCI chess engine written from scratch in Rust, combining an alpha-beta search with a bucketed NNUE evaluation. Its first 3,300+ Elo release candidate was built and trained in ~10.5 hours on free compute, with no code taken from any other engine.

LK-47 1.0 scored **85.6%** over 400 games against Critter 1.6a and placed **7th** in the CEDR Examination tournament (63.04%). LK-47 1.1 defeated full-strength **Stockfish 19** twice in a 100-game blitz match with zero time losses or crashes.

![LK-47 1.1 defeating Full-Strength Stockfish 19](assets/lk47-vs-stockfish19.gif)

*Round 42 from a 100-game `8+0.08` match against full-strength Stockfish 19 (no `UCI_Elo` limit).*

## Results

| Version | Opponent / Event | Conditions | Result |
|---|---|---|---|
| LK-47 1.0 | 8 CCRL-rated engines | `8+0.08`, 1 thread, 16 MB Hash, 1,200 games | ~3376 CCRL 40/15 estimate (95% CI 3354 to 3398) |
| LK-47 1.0 | Critter 1.6a | `3+3`, 1 thread, 64 MB Hash, 400 games | **85.6%** (314W 57D 29L, +310.0 +/- 39.1 Elo) |
| LK-47 1.0 | [CEDR Examination](https://chessengines.blogspot.com/2026/10/new-chess-engines-examination-by-chess.html) (2026-10-23) | `3+3`, Ryzen 9 6900HX | **7th of 14**, 29.0 / 46 (63.04%, above Critter 1.6a) |
| LK-47 1.0 | [CEDR Challenger Group E](https://chessengines.blogspot.com/2026/11/ravager-3-wins-challenger-group-e.html) (2026-11-11) | `3+3`, Ryzen 9 6900HX | **18th** (tied 12th on 6.5/11), 59.1% (+4 -2 =5) |
| LK-47 1.1 | LK-47 1.0 | `8+0.08`, 1 thread, 16 MB Hash, 2,122 games | **+12.12 +/- 8.22 Elo** |
| LK-47 1.1 | Avalanche 2.1.0 | `60+0.6`, 1 thread, 64 MB Hash, 100 games | **67.5%** (47W 41D 12L) |
| LK-47 1.1 | Stockfish 19 (full strength) | `8+0.08`, 1 thread, 16 MB Hash, 100 games | **9.5%** (2W 15D 83L, -391.57 +/- 83.10 Elo) |

### Progression

Every search change and network was gated by an SPRT (`nElo [0, 10]`, `alpha = beta = 0.05`) before entering the tree.

| Stage | Change | Measured Gain (`8+0.08`) |
|---|---|---|
| S2 | Quiescence search with capture ordering | +142.05 +/- 30.88 Elo vs S1 |
| S6 | PVS, null-move pruning, LMR, RFP, check extension, aspiration | +440.15 +/- 144.21 Elo vs S5 |
| S7 | History, killers, futility pruning, incremental NNUE update | +224.27 +/- 48.46 Elo vs S6 |
| N2 | `(768 -> 512)x2 -> 1` NNUE on Leela BT4 binpacks | +710.68 Elo vs hand-written eval (~3305 CCRL) |
| S9 | Singular extensions | +7.07 +/- 5.66 Elo vs S7+N2 |
| S10a + S11 + S13 | Continuation history, qsearch TT, improving, correction history, time scaling | +37.21 +/- 15.55 Elo vs 1.1-rc |
| RB400 | `(768x4 -> 1024)x2 -> 8` NNUE trained on Stockfish binpacks | +83.13 +/- 26.40 Elo vs Network 4 (~3376 CCRL) |
| S14 (v1.1) | Stop starting new search iterations past half the scaled clock | +12.12 +/- 8.22 Elo vs v1.0 (~3393 CCRL) |

### Caveats

- **Rating estimates are blitz-anchored.** The `~3376` and `~3393` CCRL 40/15 figures are inverse-variance estimates from `8+0.08` gauntlets against eight CCRL-rated engines, not an official CCRL 40/15 listing.
- **Unbalanced openings stretch Elo gaps.** The 100-game match against Stockfish 19 used 8-ply generated openings (`openings-s1-seed1.epd`), which gave a 15% draw rate compared to CCRL's 51% draw rate.
- **Pairwise NNUE (`ML1`) is not merged.** A `512`-wide pairwise multiplication head gained `+28.03 +/- 6.66` Elo at a fixed `100,000` nodes per move, but evaluated 1.7x slower in timed search (`-50.85 +/- 10.87` Elo at `8+0.08`) and stays out until an integer SIMD head closes the speed gap.

## Architecture

- **Board and move generation:** 64-bit bitboards, copy-make state updates, and build-time magic slider tables generated from a fixed seed (`engine/build.rs`, `engine/src/board.rs`, `engine/src/movegen.rs`).
- **Search:** principal variation search, quiescence search with TT cutoffs, null-move pruning, late move reductions, reverse futility pruning, futility pruning, aspiration windows, check extensions, singular extensions, continuation history, pawn-hash correction history, and Lazy SMP over a lockless shared transposition table (`engine/src/search.rs`).
- **Evaluation:** `(768 x 4 -> 1024) x 2 -> 8` SCReLU NNUE (`QA = 255`, `QB = 64`, `SCALE = 400`) with 4 mirrored king-position input buckets and 8 piece-count output buckets (`engine/src/nnue.rs`).

## Training

- **Trainer:** Rust trainer built on [bullet](https://github.com/jw1912/bullet) (`trainer/src/main.rs`).
- **Data:** Stockfish binpack datasets (`master-binpacks`, ODbL v1.0) listed in [NOTICE](NOTICE), blended with `WDL 0.2`.
- **Hardware:** Kaggle free-tier Tesla T4 GPUs (~9.9 GPU hours for the final 400-superbatch Run B network).

## Building and Usage

Download the quantised NNUE weights (`lk47-400.bin`) from [Hugging Face](https://huggingface.co/Singaraj/lk-47-nnue) and build the AVX2 binary:

```bash
LK47_NET=/path/to/lk47-400.bin RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release
```

Without `LK47_NET`, the engine uses its hand-written evaluation unless `EvalFile` is set over UCI.

Run as a UCI engine or use the built-in CLI tools:

```bash
./target/release/lk-47                              # UCI on stdin
./target/release/lk-47 perft 6                      # perft from startpos
./target/release/lk-47 bench 12                     # search node-count bench
./target/release/lk-47 eval /path/to/net.bin <fen>  # static NNUE evaluation
```

UCI options: `Hash` (`1` to `65536` MB, default `16`), `Threads` (`1` to `256`, default `1`), and `EvalFile`.

## Testing

```bash
cargo fmt --check
cargo clippy -- -D warnings
cargo test
```

## Repository Layout

| Path | Contents |
|---|---|
| `engine/build.rs` | Fixed-seed magic slider table generation and optional network embedding |
| `engine/src/board.rs` | Bitboard representation, FEN parser, Zobrist hashing, copy-make |
| `engine/src/movegen.rs` | Legal move generation and perft suite |
| `engine/src/search.rs` | Alpha-beta search, pruning, extensions, history tables, lockless TT |
| `engine/src/nnue.rs` | Incremental accumulator and bucketed SCReLU NNUE evaluation |
| `engine/src/uci.rs` | UCI protocol loop, time management, Lazy SMP thread spawning |
| `trainer/src/main.rs` | `bullet`-based NNUE trainer |
| `assets/` | Match visualization GIF |

## License and Data Attribution

MIT License. See [LICENSE](LICENSE) for the license and [NOTICE](NOTICE) for the ODbL v1.0 training data attribution.

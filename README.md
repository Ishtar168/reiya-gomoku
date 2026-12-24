# Reiya (零夜)

A compact 12×12 free-style Gomoku engine in C++17, with a small self-trained neural network and a computer-checked Black win for its fixed opening.

**This is a final course project for *High-Level Language Programming* at Tongji University, December 2026, by Yunran Wang (王韵然).** It is student work, not peer reviewed, and does not represent the views of the university.

- **Technical report:** [paper/reiya.pdf](paper/reiya.pdf)
- **Proof that Black wins the prescribed opening:** [proof/black_win.pdf](proof/black_win.pdf) · [中文版](proof/black_win_zh.pdf)

The first league submission scored 151 wins, 1 draw and 0 losses. As White, the engine still loses to the strongest programs we tried, because the opening is a proved win for Black.

## What is here, and what is not

| Path | Contents |
|---|---|
| `src/reiya.cpp` | The engine, without opening data |
| `net.bin` | The trained network (188,700 bytes) |
| `src/opening_lookup.reference.cpp` | How opening data is stored and looked up. Data fields are placeholders; not compiled |
| `training/` | Self-play and training programs |
| `proof/verify.cpp` | Standalone verifier for a Black winning strategy |
| `proof/lean/` | Lean 4 proof that Black wins within 22 moves, with its full strategy certificate ([README, in Chinese](proof/lean/README.md)) |

**Not included, on purpose:** the opening data, the lines prepared for particular opponents, the engine's own Black strategy file and the training samples. (The strategy in `proof/lean/` is a separate, independent one, not the one the engine plays from.) The report explains how they were made. If you want them, you will need to compute your own.

White's opening lines have to be **prepared separately for different opponents**: the tougher the opponent, the more specific the preparation. The network is one shared model and is not retrained per opponent.

## Build and run

```
c++ -std=c++17 -O3 -DNDEBUG src/reiya.cpp -o reiya
./reiya
```

Run it in the folder that holds `net.bin`, or set `NET=/path/to/net.bin`. Cells are `row column`, from 0. The board starts with Black on (5,6), (6,5) and White on (5,5), (6,6).

| Send | Meaning |
|---|---|
| `START 1` / `START 2` | New game; the engine plays Black / White and answers `OK` |
| `PLACE r c` | The opponent plays at (r, c) |
| `TURN` | The engine answers with its move |
| `END 1` | The game is over |

Tested on macOS with Clang and GCC.

## Train your own network

Needs Python with NumPy and PyTorch. Write an `openings.txt` with one opening per line as `row,col row,col ...`, Black first, leaving out the four prescribed stones. A few hundred varied lines are a good start.

```
cd training
c++ -std=c++17 -O3 -DNDEBUG selfplay.cpp -o selfplay
NET=../net.bin ./selfplay openings.txt samples1.bin 600 1
python3 train.py my_net.bin samples1.bin --save gen1.pt
```

The arguments of `selfplay` are openings, output, seconds and random seed. Then play with `NET=training/my_net.bin ./reiya`.

## Check a Black win

```
c++ -std=c++17 -O3 proof/verify.cpp -o verify
./verify strategy.bin FIRST_MOVE
```

The file format is described at the top of `verify.cpp`. The engine's own strategy file is not published, only its SHA-256 digest, so that particular computation cannot be repeated from this repository alone. The independent strategy in `proof/lean/` can be checked:

```
./verify proof/lean/independent52.bin 52
```

### Lean 4 proof

`proof/lean/` states and proves that Black, starting with (4,4), wins within 22 Black moves from the prescribed opening. With Lean 4.19.0:

```
cd proof/lean
lake build
```

There is no `sorry` and no hand-written axiom. Checking the strategy uses `native_decide`, so the result also relies on Lean's compiler and runtime, not on the kernel alone. The Lean proof was produced with the help of ChatGPT.

## Acknowledgements

We studied the open-source engine [Rapfi](https://github.com/dotb1ue/rapfi) (GPL-3.0). Reiya does not copy its code, but uses several of its ideas, some move-ordering ratios and formula shapes; the header of `src/reiya.cpp` lists them. An older version of ours with a Rapfi-derived core scored the first generation of training positions and part of the opening analysis, and the search that found Black's winning replies used the same core. The project was developed with AI assistance.

No licence has been chosen yet, so please ask before reusing the code.

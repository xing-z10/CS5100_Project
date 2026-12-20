# Search and Learning Agents for 2048 (CS 5100 Project)

## Files

| File | What it does |
|---|---|
| `game.py` | 2048 environment (fast bitboard representation, precomputed row moves) |
| `test_game.py` | Checks the fast moves against a simple reference implementation |
| `agents.py` | Random, Greedy, Expectimax and Monte Carlo agents + heuristic |
| `run_experiments.py` | Runs an agent for N games, saves `results/<name>.csv`, prints a summary |

Requires Python 3.8+, no external packages.

## Running

```bash
python test_game.py                                          # sanity check

python run_experiments.py --agent random --games 1000
python run_experiments.py --agent greedy --games 1000
python run_experiments.py --agent expectimax --depth 1 --games 100
python run_experiments.py --agent expectimax --depth 2 --games 100
python run_experiments.py --agent expectimax --depth 3 --games 50    # ~30 s/game
python run_experiments.py --agent montecarlo --rollouts 50 --games 30

# Heuristic ablation: remove one feature at a time
python run_experiments.py --agent expectimax --depth 2 --games 50 --no smooth
python run_experiments.py --agent expectimax --depth 2 --games 50 --no mono
python run_experiments.py --agent expectimax --depth 2 --games 50 --no empty
python run_experiments.py --agent expectimax --depth 2 --games 50 --no tiles
# Add the largest-tile-in-corner bonus
python run_experiments.py --agent expectimax --depth 2 --games 50 --corner 1000
```

Game *i* uses random seed `seed_start + i` (default start 0), so results are reproducible.
Results are saved after every game, so a long run can be stopped at any time.

## Heuristic (used by Expectimax)

Computed on every row and column, in exponent space (tile 2^k -> k):

- **empty**: number of empty cells (weight 270)
- **mono**: monotonicity penalty, min(cost to make the line increasing, decreasing), using k^4 (weight 47)
- **smooth**: number of adjacent equal tiles, i.e. possible merges (weight 700)
- **tiles**: penalty on the sum of k^3.5, which drops whenever tiles merge (weight 11)
- **corner**: bonus when the largest tile is in a corner (off by default)

Weights follow a well-known open-source 2048 AI (nneonneo/2048-ai) as a starting point.

## Results so far

| Agent | Games | Mean score | Reached 1024 | Reached 2048 | Reached 4096 | ms / move |
|---|---|---|---|---|---|---|
| Random | 1000 | 1104 | 0% | 0% | 0% | 0.01 |
| Greedy | 1000 | 2020 | 0% | 0% | 0% | 0.01 |
| Expectimax d=1 | 100 | 4207 | 1% | 0% | 0% | 0.04 |
| Expectimax d=2 | 100 | 29371 | 97% | 69% | 12% | 0.77 |

Quick checks (not yet full experiments): Expectimax d=3 reached 4096 in 3/3 games at about 10 ms/move;
Monte Carlo with 50 rollouts reached 2048 in 1 game at about 17 ms/move.

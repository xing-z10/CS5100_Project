"""
Run an agent for many games and save the results.

Examples:
    python run_experiments.py --agent random --games 1000
    python run_experiments.py --agent greedy --games 1000
    python run_experiments.py --agent expectimax --depth 2 --games 100
    python run_experiments.py --agent montecarlo --rollouts 100 --games 30
    python run_experiments.py --agent expectimax --depth 2 --no smooth   # ablation

Game i uses seed (seed_start + i), so every run is reproducible.
Results go to results/<name>.csv (one row per game) and a summary is printed.
"""

import argparse
import csv
import os
import statistics
import time
from collections import Counter

from game import Game2048
from agents import RandomAgent, GreedyAgent, ExpectimaxAgent, MonteCarloAgent


def make_agent(args, seed):
    if args.agent == "random":
        return RandomAgent(seed)
    if args.agent == "greedy":
        return GreedyAgent(seed)
    if args.agent == "expectimax":
        weights = {f: 0.0 for f in args.no}
        if args.corner is not None:
            weights["corner"] = args.corner
        return ExpectimaxAgent(depth=args.depth, weights=weights)
    if args.agent == "montecarlo":
        return MonteCarloAgent(rollouts=args.rollouts, seed=seed)
    raise ValueError(args.agent)


def run_name(args):
    name = args.agent
    if args.agent == "expectimax":
        name += f"_d{args.depth}"
        if args.no:
            name += "_no-" + "-".join(args.no)
        if args.corner is not None:
            name += f"_corner{args.corner:g}"
    if args.agent == "montecarlo":
        name += f"_r{args.rollouts}"
    return name


def play_one(agent, seed):
    game = Game2048(seed=seed)
    start = time.perf_counter()
    while not game.is_over():
        game.step(agent.choose(game.board))
    elapsed = time.perf_counter() - start
    return {"seed": seed, "score": game.score, "max_tile": game.max_tile(),
            "moves": game.num_moves, "seconds": round(elapsed, 3),
            "ms_per_move": round(1000 * elapsed / max(game.num_moves, 1), 3)}


def summarize(name, rows):
    scores = [r["score"] for r in rows]
    n = len(rows)
    print(f"\n=== {name}: {n} games ===")
    print(f"score      mean {statistics.mean(scores):.0f}  "
          f"std {statistics.pstdev(scores):.0f}  "
          f"median {statistics.median(scores):.0f}  max {max(scores)}")
    print(f"time/move  {statistics.mean(r['ms_per_move'] for r in rows):.2f} ms")
    counts = Counter(r["max_tile"] for r in rows)
    print("max tile distribution:")
    for tile in sorted(counts):
        print(f"  {tile:>6}: {counts[tile]:>4}  ({100 * counts[tile] / n:.1f}%)")
    for target in (512, 1024, 2048, 4096):
        reached = sum(1 for r in rows if r["max_tile"] >= target)
        print(f"  reached >= {target}: {100 * reached / n:.1f}%")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", required=True,
                   choices=["random", "greedy", "expectimax", "montecarlo"])
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--rollouts", type=int, default=100)
    p.add_argument("--no", nargs="*", default=[],
                   choices=["empty", "mono", "smooth", "tiles"],
                   help="heuristic features to remove (ablation)")
    p.add_argument("--corner", type=float, default=None,
                   help="weight of the largest-tile-in-corner bonus")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    name = run_name(args)
    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", f"{name}.csv")
    rows = []
    for i in range(args.games):
        seed = args.seed_start + i
        row = play_one(make_agent(args, seed), seed)
        rows.append(row)
        if not args.quiet:
            print(f"[{name}] game {i + 1}/{args.games}  seed {seed}  "
                  f"score {row['score']}  max {row['max_tile']}  "
                  f"{row['ms_per_move']} ms/move", flush=True)
        with open(path, "w", newline="") as f:      # save after every game
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summarize(name, rows)
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()

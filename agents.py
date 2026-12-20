"""
Agents for 2048. Every agent has a `choose(board) -> direction` method.

    RandomAgent      - picks a random legal move (baseline)
    GreedyAgent      - picks the move with the highest immediate score (baseline)
    ExpectimaxAgent  - depth-limited Expectimax search + heuristic evaluation
    MonteCarloAgent  - averages the final score of random playouts
"""

import random
from game import (move, legal_moves, empty_cells, transpose, spawn_tile,
                  ALL_MOVES)


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
class RandomAgent:
    name = "random"

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def choose(self, board):
        return self.rng.choice(legal_moves(board))


class GreedyAgent:
    """Chooses the move that gives the most points right now.
    Ties (very common, e.g. when no move merges anything) are broken randomly."""
    name = "greedy"

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def choose(self, board):
        best_score, best_moves = -1, []
        for d in ALL_MOVES:
            new, gained = move(board, d)
            if new == board:
                continue
            if gained > best_score:
                best_score, best_moves = gained, [d]
            elif gained == best_score:
                best_moves.append(d)
        return self.rng.choice(best_moves)


# ---------------------------------------------------------------------------
# Heuristic evaluation
# ---------------------------------------------------------------------------
# Features (computed on every row AND every column, in exponent space):
#   empty   : number of empty cells (more room = safer)
#   mono    : monotonicity penalty; tiles should increase steadily in one
#             direction along each line. Uses exponent**4 so that disorder
#             among big tiles costs much more than among small tiles.
#   smooth  : number of adjacent equal tiles (pairs that can merge next move)
#   tiles   : penalty on the sum of exponent**3.5 over all tiles; it drops
#             whenever two tiles merge, so it rewards merging and keeping
#             few, large tiles instead of many medium ones
#   corner  : bonus when the largest tile is in a corner (computed per board)
#
# Set a weight to 0 to remove that feature (ablation study).
DEFAULT_WEIGHTS = {"empty": 270.0, "mono": 47.0, "smooth": 700.0,
                   "tiles": 11.0, "corner": 0.0}
MONO_POWER = 4.0
TILES_POWER = 3.5


def _row_features(row):
    cells = [(row >> (4 * i)) & 0xF for i in range(4)]
    empty = cells.count(0)
    # smoothness: adjacent equal non-empty tiles (empty cells skipped)
    nonzero = [c for c in cells if c]
    smooth = sum(1 for a, b in zip(nonzero, nonzero[1:]) if a == b)
    # monotonicity penalty: min(cost of making it increasing, decreasing)
    inc, dec = 0.0, 0.0
    for a, b in zip(cells, cells[1:]):
        if a > b:
            inc += a ** MONO_POWER - b ** MONO_POWER
        else:
            dec += b ** MONO_POWER - a ** MONO_POWER
    mono = min(inc, dec)
    tiles = sum(c ** TILES_POWER for c in cells)
    return empty, mono, smooth, tiles


_ROW_FEATURES = [_row_features(r) for r in range(65536)]
_ROW_MAX = [max((r >> (4 * i)) & 0xF for i in range(4)) for r in range(65536)]


class Heuristic:
    """Scores a board; higher = better. A table holds the score of every
    possible row, so evaluating a board = 8 lookups (4 rows + 4 columns)."""

    def __init__(self, weights=None):
        self.weights = dict(DEFAULT_WEIGHTS, **(weights or {}))
        w = self.weights
        # Rows and columns are both scored, so every tile is counted twice
        # by "tiles"; that only rescales its weight.
        self.table = [w["empty"] * e - w["mono"] * m + w["smooth"] * s
                      - w["tiles"] * t
                      for (e, m, s, t) in _ROW_FEATURES]

    def __call__(self, b):
        t = self.table
        tb = transpose(b)
        value = (t[b & 0xFFFF] + t[(b >> 16) & 0xFFFF] +
                 t[(b >> 32) & 0xFFFF] + t[b >> 48] +
                 t[tb & 0xFFFF] + t[(tb >> 16) & 0xFFFF] +
                 t[(tb >> 32) & 0xFFFF] + t[tb >> 48])
        wc = self.weights["corner"]
        if wc:
            m = max(_ROW_MAX[b & 0xFFFF], _ROW_MAX[(b >> 16) & 0xFFFF],
                    _ROW_MAX[(b >> 32) & 0xFFFF], _ROW_MAX[b >> 48])
            corners = (b & 0xF, (b >> 12) & 0xF, (b >> 48) & 0xF, b >> 60)
            if m in corners:
                value += wc * m
        return value


# ---------------------------------------------------------------------------
# Expectimax
# ---------------------------------------------------------------------------
class ExpectimaxAgent:
    """
    Search tree:
        max node    : agent tries the 4 moves, keeps the best
        chance node : every empty cell x {2 (p=0.9), 4 (p=0.1)},
                      averaged with their probabilities
    `depth` = number of agent moves looked ahead (depth 1 = try each move,
    average over the spawns, evaluate).

    Two standard speed-ups:
      * prob_cutoff : stop expanding branches whose probability of being
                      reached is tiny, evaluate them directly instead
      * cache       : boards reached by different move orders are
                      evaluated once per decision (transposition table)
    """
    name = "expectimax"
    LOSS_VALUE = -1e9   # value of a board with no legal moves

    def __init__(self, depth=2, weights=None, prob_cutoff=1e-4):
        self.depth = depth
        self.heuristic = Heuristic(weights)
        self.prob_cutoff = prob_cutoff
        self.nodes = 0

    def choose(self, board):
        self.cache = {}
        best_move, best_value = None, float("-inf")
        for d in ALL_MOVES:
            after, _ = move(board, d)
            if after == board:
                continue
            value = self._chance(after, self.depth, 1.0)
            if value > best_value:
                best_move, best_value = d, value
        return best_move

    def _chance(self, b, depth, prob):
        """b is an afterstate (agent has moved, tile not yet spawned)."""
        if prob < self.prob_cutoff:
            self.nodes += 1
            return self.heuristic(b)
        key = (b, depth)
        if key in self.cache:
            return self.cache[key]
        empties = empty_cells(b)
        n = len(empties)
        total = 0.0
        for pos in empties:
            shift = 4 * pos
            for value, p in ((1, 0.9), (2, 0.1)):
                child = b | (value << shift)
                if depth == 1:
                    self.nodes += 1
                    v = self.heuristic(child)
                else:
                    v = self._max(child, depth - 1, prob * p / n)
                total += p * v
        result = total / n
        self.cache[key] = result
        return result

    def _max(self, b, depth, prob):
        best = self.LOSS_VALUE
        for d in ALL_MOVES:
            after, _ = move(b, d)
            if after != b:
                v = self._chance(after, depth, prob)
                if v > best:
                    best = v
        return best


# ---------------------------------------------------------------------------
# Monte Carlo rollouts
# ---------------------------------------------------------------------------
class MonteCarloAgent:
    """For each legal move: play `rollouts` random games to the end starting
    from that move and average the total score. Pick the best average.
    Uses no knowledge about what a 'good' board looks like."""
    name = "montecarlo"

    def __init__(self, rollouts=100, seed=None):
        self.rollouts = rollouts
        self.rng = random.Random(seed)

    def choose(self, board):
        best_move, best_avg = None, float("-inf")
        for d in ALL_MOVES:
            after, gained = move(board, d)
            if after == board:
                continue
            total = 0
            for _ in range(self.rollouts):
                total += gained + self._playout(after)
            avg = total / self.rollouts
            if avg > best_avg:
                best_move, best_avg = d, avg
        return best_move

    def _playout(self, afterstate):
        rng = self.rng
        b = spawn_tile(afterstate, rng)
        score = 0
        dirs = list(ALL_MOVES)
        while True:
            rng.shuffle(dirs)
            for d in dirs:             # first random direction that is legal
                new, gained = move(b, d)
                if new != b:
                    break
            else:
                return score            # no legal move: game over
            score += gained
            b = spawn_tile(new, rng)

"""
2048 game environment.

Board representation
--------------------
The 4x4 board is stored as a single 64-bit integer ("bitboard").
Each cell uses 4 bits and stores the tile's exponent:
    0 = empty, 1 = tile 2, 2 = tile 4, 3 = tile 8, ..., 11 = tile 2048.
Cell (r, c) lives at bits [16*r + 4*c, 16*r + 4*c + 3].
Row 0 is the top row, column 0 is the leftmost column.

Why a bitboard? Search agents (Expectimax, Monte Carlo) simulate
millions of moves, so moves must be fast. We precompute the result of
moving every possible row (2^16 = 65536 rows) to the left/right once,
then a whole-board move is just 4 table lookups.
"""

import random

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
MOVE_NAMES = ["up", "down", "left", "right"]
ALL_MOVES = (UP, DOWN, LEFT, RIGHT)


# ---------------------------------------------------------------------------
# Precomputed row tables
# ---------------------------------------------------------------------------
def _reverse_row(row):
    """Reverse the order of the 4 cells in a 16-bit row."""
    return ((row >> 12) | ((row >> 4) & 0x00F0) |
            ((row << 4) & 0x0F00) | (row << 12)) & 0xFFFF


def _slide_left(cells):
    """Slide and merge one row (list of 4 exponents) to the left.
    Returns (new_cells, score_gained). Each tile merges at most once."""
    tiles = [v for v in cells if v != 0]
    merged, gained, i = [], 0, 0
    while i < len(tiles):
        if i + 1 < len(tiles) and tiles[i] == tiles[i + 1] and tiles[i] < 15:
            v = tiles[i] + 1
            merged.append(v)
            gained += 1 << v          # score = value of the new tile
            i += 2
        else:
            merged.append(tiles[i])
            i += 1
    merged += [0] * (4 - len(merged))
    return merged, gained


def _build_tables():
    left, left_score = [0] * 65536, [0] * 65536
    for row in range(65536):
        cells = [(row >> (4 * i)) & 0xF for i in range(4)]
        new, gained = _slide_left(cells)
        left[row] = new[0] | (new[1] << 4) | (new[2] << 8) | (new[3] << 12)
        left_score[row] = gained
    right, right_score = [0] * 65536, [0] * 65536
    for row in range(65536):
        rev = _reverse_row(row)
        right[row] = _reverse_row(left[rev])
        right_score[row] = left_score[rev]
    return left, left_score, right, right_score


LEFT_TABLE, LEFT_SCORE, RIGHT_TABLE, RIGHT_SCORE = _build_tables()


# ---------------------------------------------------------------------------
# Board operations (pure functions on the 64-bit board)
# ---------------------------------------------------------------------------
def transpose(b):
    """Swap rows and columns: cell (r, c) -> (c, r)."""
    a1 = b & 0xF0F00F0FF0F00F0F
    a2 = b & 0x0000F0F00000F0F0
    a3 = b & 0x0F0F00000F0F0000
    a = a1 | (a2 << 12) | (a3 >> 12)
    b1 = a & 0xFF00FF0000FF00FF
    b2 = a & 0x00FF00FF00000000
    b3 = a & 0x00000000FF00FF00
    return b1 | (b2 >> 24) | (b3 << 24)


def _move_rows(b, table, score_table):
    new, gained = 0, 0
    for shift in (0, 16, 32, 48):
        row = (b >> shift) & 0xFFFF
        new |= table[row] << shift
        gained += score_table[row]
    return new, gained


def move(b, direction):
    """Apply a move. Returns (new_board, score_gained).
    If the move is illegal, new_board == b."""
    if direction == LEFT:
        return _move_rows(b, LEFT_TABLE, LEFT_SCORE)
    if direction == RIGHT:
        return _move_rows(b, RIGHT_TABLE, RIGHT_SCORE)
    # Up/down = left/right on the transposed board.
    t = transpose(b)
    if direction == UP:
        new, gained = _move_rows(t, LEFT_TABLE, LEFT_SCORE)
    else:
        new, gained = _move_rows(t, RIGHT_TABLE, RIGHT_SCORE)
    return transpose(new), gained


def legal_moves(b):
    return [d for d in ALL_MOVES if move(b, d)[0] != b]


def empty_cells(b):
    """Indices 0..15 of empty cells."""
    return [i for i in range(16) if (b >> (4 * i)) & 0xF == 0]


def get_cell(b, r, c):
    return (b >> (16 * r + 4 * c)) & 0xF


def max_exponent(b):
    return max((b >> (4 * i)) & 0xF for i in range(16))


def max_tile(b):
    e = max_exponent(b)
    return (1 << e) if e else 0


def spawn_tile(b, rng):
    """Put a 2 (prob 0.9) or a 4 (prob 0.1) in a random empty cell."""
    empties = empty_cells(b)
    if not empties:
        return b
    pos = rng.choice(empties)
    value = 1 if rng.random() < 0.9 else 2
    return b | (value << (4 * pos))


def from_grid(grid):
    """Build a board from a 4x4 list of tile values, e.g. [[2,0,0,4],...]."""
    b = 0
    for r in range(4):
        for c in range(4):
            v = grid[r][c]
            e = v.bit_length() - 1 if v else 0
            b |= e << (16 * r + 4 * c)
    return b


def to_grid(b):
    return [[(1 << get_cell(b, r, c)) if get_cell(b, r, c) else 0
             for c in range(4)] for r in range(4)]


def board_str(b):
    lines = []
    for row in to_grid(b):
        lines.append(" ".join(f"{v:>5}" if v else "    ." for v in row))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Game wrapper
# ---------------------------------------------------------------------------
class Game2048:
    """One game of 2048. The seed controls the random tile spawns."""

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.board = spawn_tile(spawn_tile(0, self.rng), self.rng)
        self.score = 0
        self.num_moves = 0

    def legal_moves(self):
        return legal_moves(self.board)

    def is_over(self):
        return not self.legal_moves()

    def step(self, direction):
        new, gained = move(self.board, direction)
        if new == self.board:
            raise ValueError(f"Illegal move: {MOVE_NAMES[direction]}")
        self.board = spawn_tile(new, self.rng)
        self.score += gained
        self.num_moves += 1
        return gained

    def max_tile(self):
        return max_tile(self.board)

    def __str__(self):
        return board_str(self.board)

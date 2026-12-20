"""Check the fast bitboard moves against a simple, obviously-correct version."""
import random
from game import (move, from_grid, to_grid, UP, DOWN, LEFT, RIGHT,
                  Game2048, legal_moves)


def naive_slide(line):
    tiles = [v for v in line if v]
    out, score, i = [], 0, 0
    while i < len(tiles):
        if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
            out.append(tiles[i] * 2); score += tiles[i] * 2; i += 2
        else:
            out.append(tiles[i]); i += 1
    return out + [0] * (4 - len(out)), score


def naive_move(grid, d):
    g = [row[:] for row in grid]
    total = 0
    if d in (LEFT, RIGHT):
        for r in range(4):
            line = g[r] if d == LEFT else g[r][::-1]
            new, s = naive_slide(line)
            g[r] = new if d == LEFT else new[::-1]
            total += s
    else:
        for c in range(4):
            col = [g[r][c] for r in range(4)]
            line = col if d == UP else col[::-1]
            new, s = naive_slide(line)
            new = new if d == UP else new[::-1]
            for r in range(4):
                g[r][c] = new[r]
            total += s
    return g, total


def test_known_cases():
    b = from_grid([[2, 2, 2, 2], [4, 0, 4, 8], [0, 0, 0, 0], [2, 4, 8, 16]])
    new, s = move(b, LEFT)
    assert to_grid(new) == [[4, 4, 0, 0], [8, 8, 0, 0], [0] * 4, [2, 4, 8, 16]]
    assert s == 16
    new, s = move(b, RIGHT)
    assert to_grid(new)[0] == [0, 0, 4, 4]
    new, s = move(b, UP)
    assert to_grid(new)[0] == [2, 2, 2, 2] and to_grid(new)[1] == [4, 4, 4, 8]


def test_random_boards(n=20000):
    rng = random.Random(0)
    for _ in range(n):
        grid = [[(1 << rng.randint(1, 6)) if rng.random() < 0.7 else 0
                 for _ in range(4)] for _ in range(4)]
        b = from_grid(grid)
        for d in (UP, DOWN, LEFT, RIGHT):
            new, s = move(b, d)
            exp_grid, exp_s = naive_move(grid, d)
            assert to_grid(new) == exp_grid, (grid, d)
            assert s == exp_s


def test_full_game():
    g = Game2048(seed=1)
    rng = random.Random(1)
    while not g.is_over():
        g.step(rng.choice(g.legal_moves()))
    assert legal_moves(g.board) == []


if __name__ == "__main__":
    test_known_cases()
    test_random_boards()
    test_full_game()
    print("All tests passed.")

import os

# Translate tables, built once at import (256 iterations, negligible).
# _BITS: open cell -> '1', wall/newline -> '0', for int(..., 2) bitset BFS.
# _WALL: open cell -> 0, wall/newline -> 1, for bytearray visited grids.
_BITS = bytes(49 if c in b".SE" else 48 for c in range(256))
_WALL = bytes(0 if c in b".SE" else 1 for c in range(256))


def bitset_bfs(block, layer_cap=0):
    """Breadth-first search with the frontier as one big integer.

    The maze bytes (newlines included) become a 0/1 string, then an int
    whose bits are the cells; the newline bits are walls, so horizontal
    shifts cannot wrap between rows.  One dilation step is four shifts
    and an AND against the still-unvisited open cells, all in C.
    Returns the distance, -1 if unreachable, or None if layer_cap > 0
    layers pass without reaching the exit (caller falls back).
    """
    n = len(block)
    nl = block.find(10)
    w = nl + 1 if nl >= 0 else n + 1
    if nl > 0:
        rows = (n + 1) // w
        if nl > rows * 2 and n > 20000:
            # Very wide grid: shifting by the row stride dominates.
            # Transposing (C-speed zip) makes the stride small.
            block = b"\n".join(bytes(col) for col in zip(*block.split(b"\n")))
            n = len(block)
            w = block.find(10) + 1
    s = block.find(83)
    e = block.find(69)
    avail = int(block.translate(_BITS), 2)
    frontier = 1 << (n - 1 - s)
    target = 1 << (n - 1 - e)
    avail ^= frontier
    dist = 0
    while frontier:
        dist += 1
        frontier = (
            (frontier << 1) | (frontier >> 1) | (frontier << w) | (frontier >> w)
        ) & avail
        if frontier & target:
            return dist
        if layer_cap and dist >= layer_cap:
            return None
        avail ^= frontier
    return -1


def flat_bfs(block):
    """Layer-by-layer BFS over a flat bytearray.

    Walls and newlines are pre-marked visited (translate, in C) and a
    padding row of walls is added above and below, so the inner loop
    needs no bounds checks: left/right of a row edge lands on the
    newline mark, up/down off the grid lands on padding.  The exit is
    tested once per layer instead of on every neighbour.
    """
    n = len(block)
    nl = block.find(10)
    w = nl + 1 if nl >= 0 else n + 1
    s = block.find(83) + w
    e = block.find(69) + w
    vis = bytearray(b"\x01" * w + block.translate(_WALL) + b"\x01" * (w + 1))
    vis[s] = 1
    frontier = [s]
    nxt = []
    dist = 0
    while frontier:
        dist += 1
        append = nxt.append
        for c in frontier:
            nb = c - 1
            if not vis[nb]:
                vis[nb] = 1
                append(nb)
            nb = c + 1
            if not vis[nb]:
                vis[nb] = 1
                append(nb)
            nb = c - w
            if not vis[nb]:
                vis[nb] = 1
                append(nb)
            nb = c + w
            if not vis[nb]:
                vis[nb] = 1
                append(nb)
        if vis[e]:
            return dist
        frontier, nxt = nxt, frontier
        nxt.clear()
    return -1


def astar(block, budget):
    """A* with Manhattan heuristic, exact, with an expansion budget.

    Every step changes f = g + h by 0 (toward the exit) or +2 (away),
    so two LIFO stacks replace a heap: pushes go to the current stack
    or the next one, and LIFO order prefers deeper cells, which makes
    the search run almost straight at the exit in open grids.
    A stack item packs cell, h, column and row into one int; pushing a
    neighbour is a single integer addition of a precomputed delta.
    Returns (answer, f) where answer is None if the budget ran out
    (the maze may still be solvable; caller falls back), else the
    exact distance or -1.
    """
    n = len(block)
    nl = block.find(10)
    w = nl + 1 if nl >= 0 else n + 1
    s = block.find(83)
    e = block.find(69)
    grid = bytearray(b"\x01" * w + block.translate(_WALL) + b"\x01" * (w + 1))
    sr, sc = divmod(s, w)
    er, ec = divmod(e, w)
    s += w
    e += w
    gscore = [-1] * len(grid)
    gscore[s] = 0
    h0 = abs(sr - er) + abs(sc - ec)
    cur = [(s << 34) | (h0 << 22) | (sc << 11) | (sr + 1)]
    nxt = []
    f = h0
    erp = er + 1
    # Deltas for the packed item: cell +-1 / +-w, column/row +-1, h +-1.
    r_near = (1 << 34) + (1 << 11) - (1 << 22)
    r_far = (1 << 34) + (1 << 11) + (1 << 22)
    l_near = -(1 << 34) - (1 << 11) - (1 << 22)
    l_far = -(1 << 34) - (1 << 11) + (1 << 22)
    d_near = (w << 34) - (1 << 22) + 1
    d_far = (w << 34) + (1 << 22) + 1
    u_near = -(w << 34) - (1 << 22) - 1
    u_far = -(w << 34) + (1 << 22) - 1
    expansions = 0
    while cur or nxt:
        if not cur:
            cur, nxt = nxt, cur
            f += 2
            continue
        item = cur.pop()
        c = item >> 34
        if grid[c] == 2:
            continue
        g = f - ((item >> 22) & 4095)
        if gscore[c] != g:
            continue
        if c == e:
            return g, f
        grid[c] = 2
        expansions += 1
        if expansions > budget:
            return None, f
        col = (item >> 11) & 2047
        row = item & 2047
        g2 = g + 1
        nb = c - 1
        if not grid[nb] and (gscore[nb] < 0 or g2 < gscore[nb]):
            gscore[nb] = g2
            (cur if col > ec else nxt).append(item + (l_near if col > ec else l_far))
        nb = c + 1
        if not grid[nb] and (gscore[nb] < 0 or g2 < gscore[nb]):
            gscore[nb] = g2
            (cur if col < ec else nxt).append(item + (r_near if col < ec else r_far))
        nb = c - w
        if not grid[nb] and (gscore[nb] < 0 or g2 < gscore[nb]):
            gscore[nb] = g2
            (cur if row > erp else nxt).append(item + (u_near if row > erp else u_far))
        nb = c + w
        if not grid[nb] and (gscore[nb] < 0 or g2 < gscore[nb]):
            gscore[nb] = g2
            (cur if row < erp else nxt).append(item + (d_near if row < erp else d_far))
    return -1, f


def solve(block):
    """Dispatch by shape, using thresholds measured on generated mazes
    (open, random walls, perfect/serpentine corridors, rooms, comb,
    barrier, cave) plus the public examples:

    - trivial geometry (adjacent, clear straight line, no walls) is
      answered directly;
    - wall-heavy mazes (>42% walls: perfect mazes, serpentines) have
      long answers and tiny frontiers, so flat BFS wins by far;
    - small mazes go to bitset BFS (or flat BFS if wall-heavy);
    - everything else tries A* first, which expands only a few times
      the Manhattan distance in open-ish grids, but is capped at
      26x Manhattan expansions (max 30000) because a forced detour or
      an unreachable exit makes it explore the whole component at a
      higher per-cell cost than BFS.  On abort, flat BFS (bounded by
      the open-cell count) finishes the job, except that nearly
      wall-free mazes first get a layer-capped bitset BFS, whose
      dilation is cheapest exactly when walls are scarce.
    """
    n = len(block)
    nl = block.find(10)
    w = nl + 1 if nl >= 0 else n + 1
    cols = w - 1
    rows = (n + 1) // w
    s = block.find(83)
    e = block.find(69)
    sr, sc = divmod(s, w)
    er, ec = divmod(e, w)
    manh = abs(sr - er) + abs(sc - ec)
    if manh == 1:
        return 1
    if sr == er:
        lo, hi = (s, e) if s < e else (e, s)
        if block[lo:hi].count(35) == 0:
            return manh
    elif sc == ec:
        lo, hi = (s, e) if s < e else (e, s)
        if block[lo:hi:w].count(35) == 0:
            return manh
    if manh == 2:
        # A common open neighbour settles it without any search setup.
        if sr == er:
            cand = ((s + e) // 2,)
        elif sc == ec:
            cand = ((s + e) // 2,)
        else:
            cand = (sr * w + ec, er * w + sc)
        for idx in cand:
            if block[idx] != 35:
                return 2
    walls = block.count(35)
    if walls == 0:
        return manh
    cells = rows * cols
    if cells <= 2500:
        return flat_bfs(block) if walls * 100 > 42 * cells else bitset_bfs(block)
    if walls * 100 > 42 * cells:
        return flat_bfs(block)
    budget = manh * 26
    if budget < 3000:
        budget = 3000
    elif budget > 30000:
        budget = 30000
    answer, _f = astar(block, budget)
    if answer is not None:
        return answer
    if walls * 50 < cells:
        answer = bitset_bfs(block, manh * 4 + 1000)
        if answer is not None:
            return answer
    return flat_bfs(block)


def main():
    os.makedirs("/output", exist_ok=True)
    for name in sorted(os.listdir("/input")):
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
        if b"\r" in data:
            data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        answers = [
            str(solve(block.strip(b"\n")))
            for block in data.split(b"\n\n")
            if block.strip(b"\n")
        ]
        stem = name.rsplit(".", 1)[0] if "." in name else name
        with open("/output/" + stem + ".out", "wb") as fh:
            fh.write(("\n".join(answers) + "\n").encode())
    os._exit(0)


main()

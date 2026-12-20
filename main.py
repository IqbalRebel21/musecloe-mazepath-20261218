"""Fastest maze shortest-path solver (Python 3.13, standard library only).

Dispatch per maze, chosen by cheap shape probes:
  * low wall share -> a monotone-path test with row bitsets (big-int
    doubling closure) first: it is far cheaper than the segment graph
    on sparse-random / pillar / open grids, and a monotone path has
    Manhattan length, hence optimal.  Only when it fails (a wall line,
    staircase or diagonal splitting the grid) does the segment graph
    run as fallback;
  * very long horizontal open runs at higher wall share (serpentines)
    -> segment-graph Dijkstra, where a node is a maximal open run in
    one row and an entry state is (segment, entry column) with Pareto
    pruning of dominated entries;
  * room-lattice mazes (perfect / looped: every room cell open,
    every intersection cell a wall) -> level BFS on the room graph,
    about half the open cells, room-to-room moves costing 2;
  * otherwise -> bidirectional level BFS on a padded mutable byte grid
    (visited cells are repainted in place), switching to a plain
    single-direction BFS when the frontier stays tiny beyond the
    Manhattan distance (long corridors / perfect mazes).
"""
import os

# bytes.translate table: open cells ('.', 'S', 'E') -> '1', everything -> '0'
_t = bytearray(b"0" * 256)
_t[46] = _t[83] = _t[69] = 49
_BIN = bytes(_t)
# BFS grid table: open cells -> 0, everything else (walls, the newline
# separator column) -> 1; marks are 2 (from S) and 3 (from E), so the
# inner loop tests `if not grid[q]` for an unreached open cell.
_t = bytearray(b"\x01" * 256)
_t[46] = _t[83] = _t[69] = 0
_OPEN0 = bytes(_t)
# repaint tables for switching bidirectional marks to a single-direction
# grid: own side becomes wall (1), other side open again (0)
_t = bytearray(range(256))
_t[2] = 1
_t[3] = 0
_SW_A = bytes(_t)
_t = bytearray(range(256))
_t[3] = 1
_t[2] = 0
_SW_B = bytes(_t)
# segment extraction table: open cells -> '.', walls and newlines -> '\n'
# (one terminator byte), so runs are found with two C-level finds and
# the re module (about 5 ms to import) is never needed.
_t = bytearray(range(256))
_t[83] = _t[69] = 46
_t[35] = 10
_DOT = bytes(_t)


def _monotone(data, a, W, sr, sc, er, ec):
    """Manhattan distance if a monotone S->E path exists, else None.

    Only moves that shrink the Manhattan distance are allowed, so any
    path found is optimal.  Reachable cells of the current row are a
    bitset; horizontal propagation inside the row is a doubling closure
    with masks that require every intermediate cell to be open.
    """
    if sr == er:
        lo, hi = (sc, ec) if sc < ec else (ec, sc)
        seg = data[a + sr * W + lo:a + sr * W + hi + 1]
        return hi - lo if 35 not in seg else None
    if sc == ec:
        lo, hi = (sr, er) if sr < er else (er, sr)
        col = data[a + lo * W + sc:a + hi * W + sc + 1:W]
        return hi - lo if 35 not in col else None
    dr = 1 if er > sr else -1
    dc = 1 if ec > sc else -1
    lo, hi = (sc, ec) if sc < ec else (ec, sc)
    width = hi - lo + 1
    # int(binary string): first column is the most significant bit, so
    # moving right (dc=+1) shifts bits right, moving left shifts left.
    start_bit = 1 << (width - 1 - (sc - lo))
    end_bit = 1 << (width - 1 - (ec - lo))
    full = (1 << width) - 1
    reach = 0
    r = sr
    tbl = _BIN
    # Row-bitset cache: pillar lattices and other periodic patterns
    # repeat a handful of rows; cap it so unique-row mazes (sparse
    # random walls) stop paying hash/insert costs after 64 rows.
    cache = {}
    while True:
        pos = a + r * W + lo
        if reach == full and data.find(b"#", pos, pos + width) < 0:
            # Whole row reachable and wall-free: reach stays full
            # without converting the row (open grids after row one).
            x = full
        else:
            row = data[pos:pos + width]
            if cache is not None:
                open_bits = cache.get(row)
                if open_bits is None:
                    open_bits = int(row.translate(tbl), 2)
                    cache[row] = open_bits
                    if len(cache) > 64:
                        cache = None
            else:
                open_bits = int(row.translate(tbl), 2)
            x = reach & open_bits
            if r == sr:
                x |= start_bit
            m = open_bits
            step = 1
            # Doubling closure, but stop as soon as a step adds
            # nothing: dense reach fills its runs in 1-2 steps, so
            # the full log(width) ladder is rarely needed.
            while step < width:
                if dc == 1:
                    y = x | ((x >> step) & m)
                    if y == x:
                        break
                    x = y
                    if step * 2 < width:
                        m &= m >> step
                else:
                    y = x | ((x << step) & m)
                    if y == x:
                        break
                    x = y
                    if step * 2 < width:
                        m &= m << step
                step *= 2
        reach = x
        if r == er:
            if reach & end_bit:
                return abs(er - sr) + abs(ec - sc)
            return None
        if not reach:
            return None
        r += dr


def _shape_estimate(data, a, R, C, W):
    """(estimated horizontal open runs, sampled wall cells, sampled cells).

    Samples three windows of consecutive rows (consecutive, so periodic
    patterns such as pillar lattices or serpentines are not aliased).
    Counting walls over the whole maze would cost milliseconds; the
    sampled share is plenty for a dispatch threshold.
    """
    if R <= 48:
        rows = range(R)
        sampled = R
    else:
        rows = []
        for base in (R // 4, R // 2, 3 * R // 4):
            rows.extend(range(base, min(R, base + 8)))
        sampled = len(rows)
    runs = 0
    walls = 0
    for r in rows:
        row = data[a + r * W:a + r * W + C]
        # '#.' transitions plus a leading open cell estimate the run
        # count; a run starting with S/E after a wall is missed, but
        # there are at most two such cells in the whole maze.
        runs += row.count(b"#.") + (row[0] != 35)
        walls += row.count(b"#")
    return runs * R // sampled, walls, sampled * C


def _segment(data, a, b, R, C, W, sr, sc, er, ec, cap):
    """Exact shortest path on the row-segment graph, or None if the
    segment count exceeds cap (estimate was fooled; caller falls back).

    A state is an entry into a segment at a column, with the distance to
    that cell.  Crossing to an overlapping segment in a neighbouring row
    is cheapest at the entry column clamped into the overlap, and that
    entry dominates every other crossing point of the same overlap.
    An entry (x, d) dominates (x', d') of the same segment when
    d + |x - x'| <= d'; dominated entries are pruned, the rest are
    settled in Dijkstra order.
    """
    import heapq
    block = data[a:b].translate(_DOT)
    rows_seg = [[] for _ in range(R)]
    seg_l = []
    seg_r = []
    s_seg = e_seg = -1
    pos = 0
    r = 0
    row_start = 0
    find = block.find
    while True:
        st = find(46, pos)
        if st < 0:
            break
        while st >= row_start + W:
            row_start += W
            r += 1
        en = find(10, st)
        if en < 0:
            en = len(block)
        c = st - row_start
        rr = c + (en - st) - 1
        sid = len(seg_l)
        if sid > cap:
            return None
        seg_l.append(c)
        seg_r.append(rr)
        rows_seg[r].append(sid)
        if r == sr and c <= sc <= rr:
            s_seg = sid
        if r == er and c <= ec <= rr:
            e_seg = sid
        pos = en
    if s_seg == e_seg:
        return abs(ec - sc)
    n = len(seg_l)
    adj = [[] for _ in range(n)]
    for r in range(R - 1):
        upper = rows_seg[r]
        lower = rows_seg[r + 1]
        i = j = 0
        la, lb = len(upper), len(lower)
        while i < la and j < lb:
            u = upper[i]
            v = lower[j]
            l = seg_l[u] if seg_l[u] > seg_l[v] else seg_l[v]
            rr = seg_r[u] if seg_r[u] < seg_r[v] else seg_r[v]
            if l <= rr:
                adj[u].append((v, l, rr))
                adj[v].append((u, l, rr))
            if seg_r[u] < seg_r[v]:
                i += 1
            else:
                j += 1
    settled = [[] for _ in range(n)]
    heap = [(0, s_seg, sc)]
    best = None
    heappop = heapq.heappop
    heappush = heapq.heappush
    while heap:
        if len(heap) > 120000:
            return None
        d, sid, x = heappop(heap)
        if best is not None and d >= best:
            break
        dominated = False
        for x2, d2 in settled[sid]:
            if d2 + abs(x - x2) <= d:
                dominated = True
                break
        if dominated:
            continue
        settled[sid].append((x, d))
        if sid == e_seg:
            cand = d + abs(ec - x)
            if best is None or cand < best:
                best = cand
            continue
        for nb, l, rr in adj[sid]:
            cx = x if l <= x <= rr else (l if x < l else rr)
            nd = d + abs(cx - x) + 1
            if best is None or nd < best:
                heappush(heap, (nd, nb, cx))
    return best if best is not None else -1



def _bidir(data, a, b, R, C, W, spos, epos, manh):
    """Bidirectional level BFS on a padded mutable byte grid.

    The grid keeps the file layout (stride C+1), translated in C so
    open unreached cells are 0 and everything else (walls, the newline
    separator column, the added top/bottom rows) is 1; neighbours are
    p-1, p+1, p-W, p+W with no bounds checks and no wrap-around.
    Cells reached from S are repainted 2, from E repainted 3.  The
    smaller frontier expands one whole level at a time (frontier lists
    ping-pong instead of reallocating per level); the first contact
    edge gives da + db, which is exact: a contact cell of the other
    side cannot be older than its current frontier, because expanding
    it would have repainted (or contacted) the cell we expand from.

    If both frontiers stay tiny (< 16) while da + db passes the
    Manhattan distance, the maze is corridor-like and the cheaper
    single-direction loop takes over from the side that progressed
    further (its marks become walls, the other side's become open).
    """
    length = b - a
    grid = bytearray(b"\x01" * (W * (R + 2)))
    grid[W:W + length] = memoryview(data)[a:b]
    grid = grid.translate(_OPEN0)
    s = spos + W
    e = epos + W
    grid[s] = 2
    grid[e] = 3
    fa = [s]
    fb = [e]
    na = []
    nb_ = []
    da = db = 0
    switch_level = manh + 100
    while fa and fb:
        if da + db > switch_level and len(fa) < 16 and len(fb) < 16:
            if da >= db:
                grid = grid.translate(_SW_A)
                q = fa
                d = da
                target = e
            else:
                grid = grid.translate(_SW_B)
                q = fb
                d = db
                target = s
            q.append(-1)
            ap = q.append
            for p in q:
                if p < 0:
                    d += 1
                    if q[-1] >= 0:
                        ap(-1)
                    continue
                nb = p - 1
                if not grid[nb]:
                    if nb == target:
                        return d + 1
                    grid[nb] = 1
                    ap(nb)
                nb = p + 1
                if not grid[nb]:
                    if nb == target:
                        return d + 1
                    grid[nb] = 1
                    ap(nb)
                nb = p - W
                if not grid[nb]:
                    if nb == target:
                        return d + 1
                    grid[nb] = 1
                    ap(nb)
                nb = p + W
                if not grid[nb]:
                    if nb == target:
                        return d + 1
                    grid[nb] = 1
                    ap(nb)
            return -1
        if len(fa) <= len(fb):
            da += 1
            nxt = na
            del nxt[:]
            ap = nxt.append
            for p in fa:
                q = p - 1
                v = grid[q]
                if not v:
                    grid[q] = 2
                    ap(q)
                elif v == 3:
                    return da + db
                q = p + 1
                v = grid[q]
                if not v:
                    grid[q] = 2
                    ap(q)
                elif v == 3:
                    return da + db
                q = p - W
                v = grid[q]
                if not v:
                    grid[q] = 2
                    ap(q)
                elif v == 3:
                    return da + db
                q = p + W
                v = grid[q]
                if not v:
                    grid[q] = 2
                    ap(q)
                elif v == 3:
                    return da + db
            na = fa
            fa = nxt
        else:
            db += 1
            nxt = nb_
            del nxt[:]
            ap = nxt.append
            for p in fb:
                q = p - 1
                v = grid[q]
                if not v:
                    grid[q] = 3
                    ap(q)
                elif v == 2:
                    return da + db
                q = p + 1
                v = grid[q]
                if not v:
                    grid[q] = 3
                    ap(q)
                elif v == 2:
                    return da + db
                q = p - W
                v = grid[q]
                if not v:
                    grid[q] = 3
                    ap(q)
                elif v == 2:
                    return da + db
                q = p + W
                v = grid[q]
                if not v:
                    grid[q] = 3
                    ap(q)
                elif v == 2:
                    return da + db
            nb_ = fb
            fb = nxt
    return -1


def _lattice_offset(data, a, R, C, W):
    """(room row parity, room column parity) if the maze is a room
    lattice (every room cell open, every intersection cell a wall),
    else None.  Perfect and looped mazes have this shape; the check
    fails on the first sampled row of almost every other shape."""
    for or_, oc in ((1, 1), (0, 0), (1, 0), (0, 1)):
        ok = True
        for r in range(or_, R, 2):
            if 35 in data[a + r * W + oc:a + r * W + C:2]:
                ok = False
                break
        if not ok:
            continue
        for r in range(1 - or_, R, 2):
            row = data[a + r * W + (1 - oc):a + r * W + C:2]
            if row.count(35) != len(row):
                ok = False
                break
        if ok:
            return or_, oc
    return None


def _room_bfs(data, a, b, R, C, W, spos, epos, sr, sc, er, ec, manh,
              or_, oc):
    """Shortest path on the room graph of a room-lattice maze.

    Rooms are the cells with row parity or_ and column parity oc;
    a passage cell between two rooms is the only way between them,
    so room-to-room moves cost 2 and a single level BFS over rooms
    (about half the open cells) replaces the cell BFS.  S or E in a
    passage contributes its neighbouring rooms at distance 1.
    """
    length = b - a
    grid = bytearray(b"\x01" * (W * (R + 2)))
    grid[W:W + length] = memoryview(data)[a:b]
    grid = grid.translate(_OPEN0)
    s = spos + W
    e = epos + W

    def rooms_of(r, c, pos):
        if r % 2 == or_ and c % 2 == oc:
            return (pos,), 0
        if r % 2 == or_:
            out = []
            if c > 0:
                out.append(pos - 1)
            if c < C - 1:
                out.append(pos + 1)
            return out, 1
        out = []
        if r > 0:
            out.append(pos - W)
        if r < R - 1:
            out.append(pos + W)
        return out, 1

    starts, d = rooms_of(sr, sc, s)
    targets, td = rooms_of(er, ec, e)
    target_set = set(targets)
    frontier = []
    for p in starts:
        if not grid[p]:
            grid[p] = 1
            frontier.append(p)
    nxt = []
    W2 = 2 * W
    while frontier:
        if d + td >= manh:
            for p in frontier:
                if p in target_set:
                    return d + td
        del nxt[:]
        ap = nxt.append
        for p in frontier:
            if not grid[p - 1]:
                q = p - 2
                if not grid[q]:
                    grid[q] = 1
                    ap(q)
            if not grid[p + 1]:
                q = p + 2
                if not grid[q]:
                    grid[q] = 1
                    ap(q)
            if not grid[p - W]:
                q = p - W2
                if not grid[q]:
                    grid[q] = 1
                    ap(q)
            if not grid[p + W]:
                q = p + W2
                if not grid[q]:
                    grid[q] = 1
                    ap(q)
        frontier, nxt = nxt, frontier
        d += 2
    return -1


def _solve(data, a, b):
    """Answer for the maze occupying data[a:b] (no trailing newline)."""
    length = b - a
    nl = data.find(10, a, b)
    C = nl - a if nl >= 0 else length
    W = C + 1
    R = (length + 1) // W
    spos = data.find(83, a, b) - a
    epos = data.find(69, a, b) - a
    sr, sc = divmod(spos, W)
    er, ec = divmod(epos, W)
    manh = abs(sr - er) + abs(sc - ec)
    if manh == 1:
        return 1
    if sr == er:
        lo, hi = (sc, ec) if sc < ec else (ec, sc)
        if 35 not in data[a + sr * W + lo:a + sr * W + hi + 1]:
            return manh
        if R == 1:
            return -1
    elif sc == ec:
        lo, hi = (sr, er) if sr < er else (er, sr)
        if 35 not in data[a + lo * W + sc:a + hi * W + sc + 1:W]:
            return manh
        if C == 1:
            return -1
    cells = R * C
    if cells >= 1024 and manh > 16:
        seg_est, walls, sampled = _shape_estimate(data, a, R, C, W)
        if walls * 100 < sampled * 38:
            # Low wall share: monotone first.  The segment graph was
            # previously tried first when runs looked long, but on
            # sparse-random walls (runs ~8 cells, seg_est*60 just
            # under cells) its Dijkstra cost ~20 ms where monotone
            # costs ~1 ms.  Segment remains the fallback for wall
            # barriers that defeat monotone, where it is still far
            # cheaper than BFS.
            ans = _monotone(data, a, W, sr, sc, er, ec)
            if ans is not None:
                return ans
            if seg_est * 25 < cells and seg_est < 30000:
                ans = _segment(data, a, b, R, C, W, sr, sc, er, ec,
                               max(45000, seg_est * 3))
                if ans is not None:
                    return ans
        elif seg_est * 60 < cells and seg_est < 20000:
            ans = _segment(data, a, b, R, C, W, sr, sc, er, ec,
                           max(30000, seg_est * 3))
            if ans is not None:
                return ans
        elif seg_est * 25 < cells and seg_est < 30000:
            ans = _segment(data, a, b, R, C, W, sr, sc, er, ec,
                           max(45000, seg_est * 3))
            if ans is not None:
                return ans
        if cells >= 4096 and sampled * 27 <= walls * 100 <= sampled * 54:
            # Perfect / looped mazes: room-graph BFS over about half
            # the open cells.  The lattice check fails within a row
            # or two on random walls and room grids, so trying it
            # before the cell BFS is nearly free there.
            offset = _lattice_offset(data, a, R, C, W)
            if offset is not None:
                return _room_bfs(data, a, b, R, C, W, spos, epos,
                                 sr, sc, er, ec, manh,
                                 offset[0], offset[1])
    return _bidir(data, a, b, R, C, W, spos, epos, manh)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
        if name is None:
            name = entry
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    answers = []
    a = 0
    end = len(data)
    while a < end:
        sep = data.find(b"\n\n", a)
        if sep < 0:
            b = end - 1 if data[end - 1] == 10 else end
            answers.append(_solve(data, a, b))
            break
        answers.append(_solve(data, a, sep))
        a = sep + 2
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    try:
        fh = open(os.path.join(out_dir, out_name), "wb")
    except FileNotFoundError:
        os.makedirs(out_dir, exist_ok=True)
        fh = open(os.path.join(out_dir, out_name), "wb")
    with fh:
        fh.write(("\n".join(map(str, answers)) + "\n").encode())


if __name__ == "__main__":
    main()

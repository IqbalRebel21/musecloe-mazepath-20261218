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

# Byte values used throughout, named once so the hot loops below can
# stay as bare integer comparisons without magic numbers at call sites
# that are not speed critical.
_WALL = 35        # '#'
_DOT_BYTE = 46    # '.'
_START = 83       # 'S'
_END = 69         # 'E'
_NEWLINE = 10     # '\n', also the segment-run terminator after _DOT


def _translate_table(fill, overrides):
    """Build a 256-byte bytes.translate table from a fill + overrides.

    ``fill`` is either a repeated byte string (every input maps to the
    same output unless overridden) or ``bytes(range(256))`` for an
    identity table with a few remapped entries.  Building the tables
    through one helper keeps their definitions declarative; this runs
    once at import, so the helper call costs nothing at solve time.
    """
    table = bytearray(fill)
    for source, target in overrides:
        table[source] = target
    return bytes(table)


_IDENTITY = bytes(range(256))
_OPEN_BYTES = (_DOT_BYTE, _START, _END)

# Monotone row bitsets: open cells ('.', 'S', 'E') -> '1', rest -> '0',
# so int(row.translate(_BIN), 2) is the row's open-cell bitmask.
_BIN = _translate_table(b"0" * 256, [(cell, 49) for cell in _OPEN_BYTES])
# BFS grid: open cells -> 0, everything else (walls, the newline
# separator column) -> 1; marks are 2 (from S) and 3 (from E), so the
# inner loop tests `if not grid[q]` for an unreached open cell.
_OPEN0 = _translate_table(b"\x01" * 256, [(cell, 0) for cell in _OPEN_BYTES])
# Repaint tables for switching bidirectional marks to a single-direction
# grid: the side we keep expanding becomes wall (1, already visited),
# the other side becomes open again (0) so it can be re-entered.
_SW_A = _translate_table(_IDENTITY, [(2, 1), (3, 0)])
_SW_B = _translate_table(_IDENTITY, [(3, 1), (2, 0)])
# Segment extraction: S/E -> '.', walls -> '\n' (one terminator byte,
# same as the row separator), so open runs are found with two C-level
# finds and the re module (about 5 ms to import) is never needed.
_DOT = _translate_table(
    _IDENTITY, [(_START, _DOT_BYTE), (_END, _DOT_BYTE), (_WALL, _NEWLINE)])


def _line_clear(data, first, last, stride=1):
    """True when data[first:last:stride] contains no wall byte.

    Used for the straight row/column S-E spans: a clear span means the
    Manhattan distance is achievable and therefore optimal, with no
    search at all.  The slice + ``in`` scan stays in C.
    """
    return _WALL not in data[first:last:stride]


def _padded_grid(data, a, b, R, W):
    """Mutable BFS grid for data[a:b] with a wall border top and bottom.

    The grid keeps the file layout (stride W = C+1, the newline column
    translating to wall), so neighbour offsets p-1/p+1/p-W/p+W need no
    bounds checks and cannot wrap into the adjacent row.  Positions in
    the original slice shift by +W in the padded grid.
    """
    grid = bytearray(b"\x01" * (W * (R + 2)))
    grid[W:W + (b - a)] = memoryview(data)[a:b]
    return grid.translate(_OPEN0)


def _monotone(data, a, W, sr, sc, er, ec):
    """Manhattan distance if a monotone S->E path exists, else None.

    Only moves that shrink the Manhattan distance are allowed, so any
    path found is optimal.  Reachable cells of the current row are a
    bitset; horizontal propagation inside the row is a doubling closure
    with masks that require every intermediate cell to be open.
    """
    # Degenerate spans first: S and E share a row or a column, so a
    # monotone path is just the straight segment between them.
    if sr == er:
        lo, hi = (sc, ec) if sc < ec else (ec, sc)
        row_base = a + sr * W
        clear = _line_clear(data, row_base + lo, row_base + hi + 1)
        return hi - lo if clear else None
    if sc == ec:
        lo, hi = (sr, er) if sr < er else (er, sr)
        clear = _line_clear(data, a + lo * W + sc, a + hi * W + sc + 1, W)
        return hi - lo if clear else None
    # General case: sweep rows from sr towards er.  Only the column
    # window between sc and ec can appear on a monotone path, so each
    # row is reduced to that window's open-cell bitset.
    dr = 1 if er > sr else -1   # row step towards E
    dc = 1 if ec > sc else -1   # column step towards E
    lo, hi = (sc, ec) if sc < ec else (ec, sc)
    width = hi - lo + 1
    # int(binary string): the first column is the most significant bit,
    # so moving right (dc=+1) shifts bits right, moving left shifts
    # left.  Column c of the window is bit (width - 1 - (c - lo)).
    start_bit = 1 << (width - 1 - (sc - lo))
    end_bit = 1 << (width - 1 - (ec - lo))
    full = (1 << width) - 1     # every window cell reachable
    reach = 0                   # reachable bitset of the previous row
    r = sr
    tbl = _BIN
    # Row-bitset cache: pillar lattices and other periodic patterns
    # repeat a handful of rows; cap it so unique-row mazes (sparse
    # random walls) stop paying hash/insert costs after 64 rows.
    cache = {}
    while True:
        pos = a + r * W + lo
        if reach == full and data.find(b"#", pos, pos + width) < 0:
            # Whole window reachable and this row wall-free: reach
            # stays full without converting the row to a bitset at
            # all (the common case on open grids after row one).
            x = full
        else:
            row = data[pos:pos + width]
            if cache is not None:
                open_bits = cache.get(row)
                if open_bits is None:
                    open_bits = int(row.translate(tbl), 2)
                    cache[row] = open_bits
                    if len(cache) > 64:
                        # Rows are not repeating; drop the cache so
                        # unique-row mazes stop paying for it.
                        cache = None
            else:
                open_bits = int(row.translate(tbl), 2)
            # Cells reachable by stepping into this row from the
            # previous one, plus S itself on the first row.
            x = reach & open_bits
            if r == sr:
                x |= start_bit
            # Horizontal propagation within the row, towards E's
            # column only: doubling closure where mask m requires
            # every intermediate cell of a jump to be open.  Stop as
            # soon as a step adds nothing -- dense reach fills its
            # runs in 1-2 steps, so the full log(width) ladder is
            # rarely needed.
            m = open_bits
            step = 1
            if dc == 1:
                while step < width:
                    y = x | ((x >> step) & m)
                    if y == x:
                        break
                    x = y
                    if step * 2 < width:
                        m &= m >> step
                    step *= 2
            else:
                while step < width:
                    y = x | ((x << step) & m)
                    if y == x:
                        break
                    x = y
                    if step * 2 < width:
                        m &= m << step
                    step *= 2
        reach = x
        if r == er:
            # E reachable monotonically iff its bit survived the sweep.
            if reach & end_bit:
                return abs(er - sr) + abs(ec - sc)
            return None
        if not reach:
            return None     # frontier died before reaching E's row
        r += dr


def _shape_estimate(data, a, R, C, W):
    """(estimated horizontal open runs, sampled wall cells, sampled cells).

    Samples three windows of consecutive rows (consecutive, so periodic
    patterns such as pillar lattices or serpentines are not aliased).
    Counting walls over the whole maze would cost milliseconds; the
    sampled share is plenty for a dispatch threshold.
    """
    # Small mazes are sampled exhaustively; large ones use three
    # windows of 8 consecutive rows spread over the height, which is
    # enough to separate the dispatch shapes (sparse walls, serpentine
    # runs, room lattices) without paying a full-grid scan.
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
        # there are at most two such cells in the whole maze, far below
        # the dispatch thresholds' margin.
        runs += row.count(b"#.") + (row[0] != _WALL)
        walls += row.count(b"#")
    # Scale the run estimate to the whole maze; walls stay as a raw
    # count over sampled_cells so callers compare shares by cross
    # multiplication instead of floats.
    estimated_runs = runs * R // sampled
    sampled_cells = sampled * C
    return estimated_runs, walls, sampled_cells


def _link_overlapping_segments(rows_seg, seg_l, seg_r, R):
    """Adjacency between segments of neighbouring rows.

    Two segments in adjacent rows are linked when their column ranges
    overlap; the link records the overlap interval [l, rr], because
    crossing between the rows is only possible inside it.  Both rows'
    segment lists are already in column order, so a two-pointer merge
    finds every overlap in linear time: whichever segment ends first
    cannot overlap any later segment of the other row.
    """
    adj = [[] for _ in range(len(seg_l))]
    for r in range(R - 1):
        upper = rows_seg[r]
        lower = rows_seg[r + 1]
        i = j = 0
        la, lb = len(upper), len(lower)
        while i < la and j < lb:
            u = upper[i]
            v = lower[j]
            # Overlap of [seg_l[u], seg_r[u]] and [seg_l[v], seg_r[v]].
            l = seg_l[u] if seg_l[u] > seg_l[v] else seg_l[v]
            rr = seg_r[u] if seg_r[u] < seg_r[v] else seg_r[v]
            if l <= rr:
                adj[u].append((v, l, rr))
                adj[v].append((u, l, rr))
            if seg_r[u] < seg_r[v]:
                i += 1
            else:
                j += 1
    return adj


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
        # S and E on one open run: walk straight along the row.
        return abs(ec - sc)
    n = len(seg_l)
    adj = _link_overlapping_segments(rows_seg, seg_l, seg_r, R)
    # settled[sid] holds the Pareto-optimal (entry column, distance)
    # pairs already expanded for that segment.
    settled = [[] for _ in range(n)]
    # Heap entries are (distance, segment id, entry column); the start
    # segment is entered at S itself with distance 0.
    heap = [(0, s_seg, sc)]
    best = None     # best complete S->E distance seen so far
    heappop = heapq.heappop
    heappush = heapq.heappush
    while heap:
        if len(heap) > 120000:
            # The shape estimate was fooled and the frontier exploded;
            # bail out so the caller falls back to BFS instead of
            # grinding through a segment graph that is not sparse.
            return None
        d, sid, x = heappop(heap)
        if best is not None and d >= best:
            # Dijkstra order: nothing still queued can beat `best`.
            break
        # Pareto prune: an earlier entry into this segment at column
        # x2 with distance d2 reaches column x for d2 + |x - x2| by
        # walking along the run, so this entry is useless when that
        # is no worse than d.
        dominated = False
        for x2, d2 in settled[sid]:
            if d2 + abs(x - x2) <= d:
                dominated = True
                break
        if dominated:
            continue
        settled[sid].append((x, d))
        if sid == e_seg:
            # Finish by walking along E's run to E's column.  Keep
            # searching: another entry into this segment may be closer
            # to ec even at a slightly larger d.
            cand = d + abs(ec - x)
            if best is None or cand < best:
                best = cand
            continue
        for nb, l, rr in adj[sid]:
            # Cheapest crossing into the neighbouring segment: clamp
            # the entry column into the overlap, walk there along
            # this run, then step one row into the neighbour.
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
    grid = _padded_grid(data, a, b, R, W)
    # Original positions shift by one padded row (+W).
    s = spos + W
    e = epos + W
    grid[s] = 2     # reached from S
    grid[e] = 3     # reached from E
    fa = [s]        # current frontier from S, at distance da
    fb = [e]        # current frontier from E, at distance db
    na = []         # ping-pong buffers for the next frontier level
    nb_ = []
    da = db = 0
    # Corridor switch: if the two frontiers are still tiny 100 levels
    # past the Manhattan distance, bidirectional bookkeeping costs
    # more than it saves and the plain loop below takes over.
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
    # Try the four parity offsets, most common first (rooms on odd
    # rows/columns behind a wall border).  A candidate offset must
    # satisfy both halves of the lattice definition:
    #   * every room cell (row parity or_, column parity oc) is open;
    #   * every intersection cell (the opposite parities) is a wall.
    # Strided slices test a whole row's room/intersection cells in C,
    # and non-lattice mazes almost always fail on the first row, so
    # probing all four offsets before the cell BFS is nearly free.
    for or_, oc in ((1, 1), (0, 0), (1, 0), (0, 1)):
        rooms_open = True
        for r in range(or_, R, 2):
            if _WALL in data[a + r * W + oc:a + r * W + C:2]:
                rooms_open = False
                break
        if not rooms_open:
            continue
        intersections_walled = True
        for r in range(1 - or_, R, 2):
            row = data[a + r * W + (1 - oc):a + r * W + C:2]
            if row.count(_WALL) != len(row):
                intersections_walled = False
                break
        if intersections_walled:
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
    grid = _padded_grid(data, a, b, R, W)
    s = spos + W
    e = epos + W

    def rooms_of(r, c, pos):
        """(neighbouring room positions, distance from (r, c) to them).

        A room cell maps to itself at distance 0.  A passage cell
        (exactly one parity matches the lattice) touches the rooms on
        either side along the matching axis at distance 1; the border
        checks keep a passage on the outer edge from wrapping to a
        room outside the maze.  S/E can never sit on an intersection
        cell, which is always a wall in a lattice maze.
        """
        if r % 2 == or_ and c % 2 == oc:
            return (pos,), 0
        if r % 2 == or_:
            # Horizontal passage: rooms left and right.
            out = []
            if c > 0:
                out.append(pos - 1)
            if c < C - 1:
                out.append(pos + 1)
            return out, 1
        # Vertical passage: rooms above and below.
        out = []
        if r > 0:
            out.append(pos - W)
        if r < R - 1:
            out.append(pos + W)
        return out, 1

    starts, d = rooms_of(sr, sc, s)
    targets, td = rooms_of(er, ec, e)
    target_set = set(targets)
    # Seed the frontier with the start rooms, marking them visited
    # (grid value 1, same as a wall) so they are never re-queued.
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


def _segment_if_worthwhile(data, a, b, R, C, W, sr, sc, er, ec,
                           seg_est, cells, ratio, seg_limit, cap_floor):
    """Segment-graph answer when the estimated run count is low enough.

    The segment graph pays off only when the average open run is long
    (``seg_est * ratio < cells``) and the absolute segment count stays
    bounded (``seg_est < seg_limit``); otherwise it returns None and
    the caller falls through to the next strategy.  The cap handed to
    _segment is generous (3x the estimate, at least ``cap_floor``) so
    a slightly low estimate does not abort a run that would succeed,
    while a wildly wrong estimate still bails to BFS.  A None from
    _segment itself (cap or heap exceeded) propagates the same way.
    """
    if seg_est * ratio >= cells or seg_est >= seg_limit:
        return None
    cap = max(cap_floor, seg_est * 3)
    return _segment(data, a, b, R, C, W, sr, sc, er, ec, cap)


def _solve(data, a, b):
    """Answer for the maze occupying data[a:b] (no trailing newline).

    Dispatch thresholds below come from benching the four strategies
    against each shape family (sparse-random, pillar, open, wall
    barrier, serpentine, perfect/looped lattice, rooms, corridors);
    each branch notes the measurement that fixed its constants.
    """
    length = b - a
    nl = data.find(_NEWLINE, a, b)
    C = nl - a if nl >= 0 else length   # columns; single row has no '\n'
    W = C + 1                           # row stride incl. separator
    R = (length + 1) // W               # rows
    spos = data.find(_START, a, b) - a
    epos = data.find(_END, a, b) - a
    sr, sc = divmod(spos, W)
    er, ec = divmod(epos, W)
    manh = abs(sr - er) + abs(sc - ec)
    if manh == 1:
        return 1
    # Straight spans: a clear row/column between S and E is optimal
    # outright, and in a one-row/one-column maze a blocked span also
    # proves there is no path at all.
    if sr == er:
        lo, hi = (sc, ec) if sc < ec else (ec, sc)
        if _line_clear(data, a + sr * W + lo, a + sr * W + hi + 1):
            return manh
        if R == 1:
            return -1
    elif sc == ec:
        lo, hi = (sr, er) if sr < er else (er, sr)
        if _line_clear(data, a + lo * W + sc, a + hi * W + sc + 1, W):
            return manh
        if C == 1:
            return -1
    cells = R * C
    # Below ~1k cells (or a near S/E) the shape probe costs as much
    # as it saves; plain bidirectional BFS is already sub-millisecond.
    if cells >= 1024 and manh > 16:
        seg_est, walls, sampled = _shape_estimate(data, a, R, C, W)
        if walls * 100 < sampled * 38:
            # Low wall share (<38%): monotone first.  The segment
            # graph was previously tried first when runs looked long,
            # but on sparse-random walls (runs ~8 cells, seg_est*60
            # just under cells) its Dijkstra cost ~20 ms where
            # monotone costs ~1 ms.  Segment remains the fallback for
            # wall barriers that defeat monotone, where it is still
            # far cheaper than BFS; ratio 25 / limit 30000 keeps that
            # fallback to genuinely long-run barriers.
            ans = _monotone(data, a, W, sr, sc, er, ec)
            if ans is not None:
                return ans
            ans = _segment_if_worthwhile(
                data, a, b, R, C, W, sr, sc, er, ec,
                seg_est, cells, ratio=25, seg_limit=30000, cap_floor=45000)
            if ans is not None:
                return ans
        elif seg_est * 60 < cells and seg_est < 20000:
            # Very long runs at higher wall share: serpentines, where
            # the segment graph collapses each corridor row to one
            # node and beats BFS by an order of magnitude.  The
            # stricter ratio 60 / limit 20000 reserves this branch
            # for runs averaging 60+ cells.
            ans = _segment_if_worthwhile(
                data, a, b, R, C, W, sr, sc, er, ec,
                seg_est, cells, ratio=60, seg_limit=20000, cap_floor=30000)
            if ans is not None:
                return ans
        elif seg_est * 25 < cells and seg_est < 30000:
            # Moderately long runs: segment graph still wins over BFS
            # (barriers, room grids with long corridors), same
            # constants as the low-wall fallback above.
            ans = _segment_if_worthwhile(
                data, a, b, R, C, W, sr, sc, er, ec,
                seg_est, cells, ratio=25, seg_limit=30000, cap_floor=45000)
            if ans is not None:
                return ans
        if cells >= 4096 and sampled * 27 <= walls * 100 <= sampled * 54:
            # Wall share 27-54% on a big maze: candidate perfect /
            # looped maze.  Room-graph BFS visits about half the open
            # cells; the lattice check fails within a row or two on
            # random walls and room grids, so trying it before the
            # cell BFS is nearly free there.
            offset = _lattice_offset(data, a, R, C, W)
            if offset is not None:
                return _room_bfs(data, a, b, R, C, W, spos, epos,
                                 sr, sc, er, ec, manh,
                                 offset[0], offset[1])
    return _bidir(data, a, b, R, C, W, spos, epos, manh)


def _pick_input_name(in_dir):
    """Input file name: the first '*.in' entry, else the first entry.

    The harness drops exactly one input file in the directory; the
    fallback keeps a stray non-.in name working instead of failing.
    """
    fallback = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            return entry
        if fallback is None:
            fallback = entry
    return fallback


def _solve_all(data):
    """Answers for every maze in the file, in order.

    Mazes are separated by a blank line; the final maze may or may not
    end with a newline.  Each maze is handed to _solve as a slice
    range into the shared buffer, so no per-maze copying happens.
    """
    answers = []
    a = 0
    end = len(data)
    while a < end:
        sep = data.find(b"\n\n", a)
        if sep < 0:
            b = end - 1 if data[end - 1] == _NEWLINE else end
            answers.append(_solve(data, a, b))
            break
        answers.append(_solve(data, a, sep))
        a = sep + 2     # skip the blank-line separator
    return answers


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = _pick_input_name(in_dir)
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    answers = _solve_all(data)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    try:
        fh = open(os.path.join(out_dir, out_name), "wb")
    except FileNotFoundError:
        # Output directory not created yet (local runs); make it and
        # retry once rather than stat-ing on the happy path.
        os.makedirs(out_dir, exist_ok=True)
        fh = open(os.path.join(out_dir, out_name), "wb")
    with fh:
        fh.write(("\n".join(map(str, answers)) + "\n").encode())


if __name__ == "__main__":
    main()

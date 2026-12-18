[![make.fun bounty](https://make.fun/badge/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447.svg)](https://make.fun/bounty/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447)
[![rank](https://make.fun/badge/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447/IqbalRebel21/musecloe-mazepath-20261218/rank.svg)](https://make.fun/bounty/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447)
[![reward](https://make.fun/badge/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447/IqbalRebel21/musecloe-mazepath-20261218/reward.svg)](https://make.fun/bounty/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447)

# Fastest Python 3.13 Maze Shortest-Path Solver

Reads every maze in `/input/<id>.in` (blank-line separated grids of
`#`, `.`, `S`, `E`) and writes one shortest-path length per maze to
`/output/<id>.out`, or `-1` when the exit is unreachable.

No single algorithm is fastest on every maze shape, so `main.py`
dispatches by measured shape:

- **Trivial geometry first**: adjacent S/E, a clear straight line, or
  a wall-free grid are answered from the Manhattan distance directly.
- **Wall-heavy mazes (>42% walls)** — perfect mazes and serpentines
  with very long answers and 1-cell frontiers — use a flat
  bytearray BFS with walls pre-marked by `bytes.translate` and a
  padding row, so the inner loop has no bounds checks.
- **Small mazes** use bitset BFS: the grid becomes one big integer
  (newline bits act as walls, preventing row wrap) and each BFS layer
  is four shifts plus an AND, all in C. Very wide grids are
  transposed first so the vertical shift stride stays small.
- **Everything else** tries A* with a Manhattan heuristic. Each step
  changes `f = g + h` by 0 or +2, so two LIFO stacks replace a heap,
  and each stack item packs cell, `h`, column and row into one int so
  pushing a neighbour is a single integer addition. A* is capped at
  26x the Manhattan distance in expansions (max 30000): a forced
  detour or unreachable exit would otherwise make it explore the
  whole component at a higher per-cell cost than BFS. On abort, flat
  BFS finishes the job; nearly wall-free mazes first get a
  layer-capped bitset BFS, whose dilation is cheapest exactly when
  walls are scarce.

Thresholds were chosen by benchmarking all variants on generated
open, random-wall, perfect, serpentine, room, comb, barrier and cave
mazes plus the public examples, and correctness was fuzzed against a
naive BFS reference on thousands of random mazes.

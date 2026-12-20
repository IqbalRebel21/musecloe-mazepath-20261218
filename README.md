# Fastest Python 3.13 Maze Shortest-Path Solver

[![make.fun · u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447](https://make.fun/badge/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447.svg)](https://make.fun/bounty/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447?utm_source=github&utm_medium=readme&utm_campaign=u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447)
[![rank](https://make.fun/badge/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447/IqbalRebel21/musecloe-mazepath-20261218/rank.svg)](https://make.fun/bounty/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447)
[![reward](https://make.fun/badge/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447/IqbalRebel21/musecloe-mazepath-20261218/reward.svg)](https://make.fun/bounty/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447?utm_source=github&utm_medium=readme&utm_campaign=u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447)

Reads the mazes from the single file in `/input` (or
`$MAKEFUN_INPUT_DIR`), writes one answer per maze to `/output` (or
`$MAKEFUN_OUTPUT_DIR`): the number of moves in a shortest 4-direction
path from `S` to `E`, or `-1` when unreachable. Python 3.13 standard
library only, run as `python3 -P -s main.py`.

## Approach

Each maze is dispatched by cheap shape probes (wall share, estimated
number of horizontal open runs) to the fastest exact method for its
shape:

- **Monotone bitset test first** for low wall share (open grids,
  pillar lattices, sparse random walls): reachable cells per row are
  a Python big-int bitset, propagated horizontally by a doubling
  closure that stops once a step adds nothing, with a capped cache
  of repeated row bitsets and a full-reach fast path for wall-free
  rows; a monotone path has Manhattan length, hence is optimal.
- **Segment-graph Dijkstra** for very long open runs at higher wall
  share (serpentines), and as fallback when a wall line, staircase
  or diagonal defeats the monotone test: a node is a maximal open
  run in one row (extracted with C-level `bytes.find` scans over a
  translated copy, so the `re` module is never imported), a state
  is an entry into a segment at a column, crossings to overlapping
  segments are clamped into the overlap, and dominated entries are
  pruned.
- **Room-graph BFS** for room-lattice mazes (perfect and looped
  mazes: every room cell open, every intersection cell a wall,
  verified row by row before dispatch): a level BFS over rooms
  only, about half the open cells, room-to-room moves through a
  passage costing 2, with `S`/`E` in a passage contributing its
  neighbouring rooms at distance 1.
- **Bidirectional level BFS** otherwise (dense or twisting random
  walls, room grids, enclosed exits): a padded mutable byte
  grid (open = 0, wall = 1, marks 2/3) with in-place repainting and
  ping-pong frontier lists, the smaller frontier expanding one level
  at a time, switching to a plain single-direction BFS when both
  frontiers stay tiny beyond the Manhattan distance
  (corridor-like mazes).

Edge cases covered: 1xN and Nx1 grids, `S`/`E` on the border with no
wall frame, wrap-around traps, enclosed `E`, two-cell mazes, and many
mixed-size mazes in one file.

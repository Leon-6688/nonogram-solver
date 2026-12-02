# Nonogram solver

Entry for the make.fun `nonogram-solver-01-run-20261202` bounty. A single
self-contained program, `main.ts`, run as `node main.ts` on Node 22
(erasable TypeScript only — plain JavaScript with type annotations, no
build step, no dependencies, no network).

It reads every puzzle in `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`)
and writes `/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`): one line
per row, `#` filled / `.` empty.

## Approach

1. **Exact line solving.** For each row and column, a forward/backward DP
   over block placements computes the cells every consistent placement
   agrees on; iterated to a fixed point with dirty-line tracking.
2. **Cell probing.** Every unknown cell is tried both ways with
   propagation: a value that contradicts is ruled out (the other trial's
   propagated grid is adopted), and cells both trials agree on are set.
   Repeated to a fixed point. This collapses the medium puzzles
   (44×43: 1874 → ~26 unknowns).
3. **Search.** Depth-first search over the placements of the most
   constrained line (fewest consistent placements, counted only among
   the lines with the fewest unknown cells). Every surviving propagated
   child is kept, their agreement is intersected back into the grid,
   and the search branches into the children only when the intersection
   moves nothing. When a line has too many placements to enumerate,
   the search branches on the most certain cell by placement
   marginals (forward/backward counting DP gives each cell's
   P(filled)), likelier value first.

## Determinism and budgets

No clock, no randomness, no environment reads besides the documented
input/output directories. All limits are counted in line solves,
probe work and search nodes, never in wall time, so two runs on the
same set produce byte-identical output (verified on the practice set).

Budgets scale with puzzle size (small ≤900 cells, medium ≤2500, large
above): probing is capped per puzzle and the search node budget is
small for large puzzles, so the whole set stays well inside the 60 s
wall budget. A puzzle that exhausts its budget is still answered with
its best-effort (line-solved / probed) grid in valid format.

## Practice-set results (kit's own checker)

| puzzle | size | result | wall |
| ------ | ---- | ------ | ---- |
| i001 | 22×17 | solved | ~6 ms |
| i002 | 23×20 | solved | ~60 ms |
| i003 | 30×24 | solved | ~4 ms |
| i004 | 26×21 | solved | ~2 ms |
| i005 | 44×43 | solved | ~1.2 s |
| i006 | 49×40 | solved | ~0.13 s |
| i007 | 61×66 | unsolved | ~1.5 s |
| i008 | 60×67 | unsolved | ~3.7 s |
| i009 | 65×69 | unsolved | ~0.9 s |
| i010 | 65×68 | unsolved | ~4.8 s |

Score **600,000 / 1,000,000** (6 of 10), total wall ~12.5 s on this
machine. House baseline (line-guess 1.0.0) scores 200,000 on the same
set.

## Known limitation

The 60–70-side puzzles in the practice set are nearly untouched by
line solving (only ~40 of ~4000 cells determined) and by probing
(i009: 0 cells, i007: 1 cell); single-cell trials determine ~2–4 cells
each, so propagation-based search cannot finish them in budget.
Greedy marginal decimation fails at ~step 135 (a few early fixes are
wrong, no recovery), and cell-flip simulated annealing / min-conflicts
local search plateau around cost 670–1370 without reaching a solution.
These four are the main risk for the unseen final set; a SAT/CP-style
solver or a substantially stronger local search would be needed to
close them.

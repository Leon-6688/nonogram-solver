// Nonogram solver: exact line solving (forward/backward DP over block
// placements) iterated to a fixed point, full cell probing (try each
// unknown cell both ways; a value that contradicts is ruled out, cells
// both trials agree on are set), and depth-first search that branches
// on the placements of the most constrained line (with the survivors'
// agreement intersected back) or, when a line has too many placements,
// on the most certain cell by placement marginals (forward/backward
// counting DP gives each cell's P(filled)).
//
// Deterministic by construction: no clock, no randomness, no environment
// reads besides the documented input/output directories. All search limits
// are counted in line solves and search nodes, never in wall time, so two
// runs on the same set produce byte-identical output.
//
// Reads /input/<id>/puzzle.txt (or $MAKEFUN_INPUT_DIR), writes
// /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR), one line per row,
// '#' filled / '.' empty. Runs as `node main.ts` on Node 22 (erasable
// TypeScript only: plain JavaScript with type annotations).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): Clue => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

// ---------------------------------------------------------------------------
// Line solving. `cells` holds UNKNOWN/FILLED/EMPTY for one line of length L
// against `clue`. `out` receives the forced value of every cell (UNKNOWN
// where the line does not decide). Returns false on contradiction.
//
// Uses forward/backward placement DP:
//   fwd[j][i] = first j blocks fit in the prefix of length i
//   bwd[j][i] = blocks j..k-1 fit in the suffix starting at i
// A cell can be empty iff some split (j blocks before, rest after) works;
// it can be filled iff some block placement covers it. Prefix sums of
// known FILLED / EMPTY cells make every range test O(1).
// ---------------------------------------------------------------------------
class LineDP {
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private prefFilled: Int32Array;
  private prefEmpty: Int32Array;
  private fillDiff: Int32Array;
  private cnt: Int32Array;
  private cntF: Float64Array | null = null;
  private cntB: Float64Array | null = null;
  private maxL: number;
  private maxK: number;

  constructor(maxL: number, maxK: number) {
    this.maxL = maxL;
    this.maxK = maxK;
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.prefFilled = new Int32Array(maxL + 1);
    this.prefEmpty = new Int32Array(maxL + 1);
    this.fillDiff = new Int32Array(maxL + 1);
    this.cnt = new Int32Array((maxK + 1) * (maxL + 1));
  }

  private buildTables(cells: Uint8Array, clue: Clue): boolean {
    const L = cells.length;
    const k = clue.length;
    const W = this.maxL + 1;
    const { fwd, bwd, prefFilled, prefEmpty } = this;
    for (let i = 0; i < L; i++) {
      prefFilled[i + 1] = prefFilled[i] + (cells[i] === FILLED ? 1 : 0);
      prefEmpty[i + 1] = prefEmpty[i] + (cells[i] === EMPTY ? 1 : 0);
    }
    // fwd[0][i]: prefix of length i holds no filled cell.
    for (let i = 0; i <= L; i++) fwd[i] = prefFilled[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const row = j * W;
      const prev = (j - 1) * W;
      fwd[row] = 0;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (cells[i - 1] !== FILLED && fwd[row + i - 1] === 1) {
          v = 1; // cell i-1 empty, first j blocks in prefix i-1
        } else {
          const s = i - len;
          if (s >= 0 && prefEmpty[i] - prefEmpty[s] === 0) {
            if (s === 0) {
              if (fwd[prev] === 1) v = 1;
            } else if (cells[s - 1] !== FILLED && fwd[prev + s - 1] === 1) {
              v = 1; // block j-1 occupies [s, i), separator at s-1
            }
          }
        }
        fwd[row + i] = v;
      }
    }
    if (fwd[k * W + L] !== 1) return false;
    // bwd[k][i]: suffix from i holds no filled cell.
    for (let i = 0; i <= L; i++) bwd[k * W + i] = prefFilled[L] - prefFilled[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const row = j * W;
      const next = (j + 1) * W;
      bwd[row + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let v = 0;
        if (cells[i] !== FILLED && bwd[row + i + 1] === 1) {
          v = 1; // cell i empty, blocks j.. in suffix i+1
        } else {
          const e = i + len;
          if (e <= L && prefEmpty[e] - prefEmpty[i] === 0) {
            if (e === L) {
              if (bwd[next + L] === 1) v = 1;
            } else if (cells[e] !== FILLED && bwd[next + e + 1] === 1) {
              v = 1; // block j occupies [i, e), separator at e
            }
          }
        }
        bwd[row + i] = v;
      }
    }
    return true;
  }

  // Solve one line. `out` gets forced values. Returns false on contradiction.
  solve(cells: Uint8Array, clue: Clue, out: Uint8Array): boolean {
    const L = cells.length;
    const k = clue.length;
    const W = this.maxL + 1;
    const { fwd, bwd, prefEmpty, fillDiff } = this;
    if (!this.buildTables(cells, clue)) return false;
    // Cells a block placement can cover.
    for (let i = 0; i <= L; i++) fillDiff[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      const row = j * W;
      const next = (j + 1) * W;
      for (let s = 0; s + len <= L; s++) {
        if (prefEmpty[s + len] - prefEmpty[s] !== 0) continue;
        const leftOk = s === 0 ? fwd[row] === 1 : cells[s - 1] !== FILLED && fwd[row + s - 1] === 1;
        if (!leftOk) continue;
        const e = s + len;
        const rightOk = e === L ? bwd[next + L] === 1 : cells[e] !== FILLED && bwd[next + e + 1] === 1;
        if (!rightOk) continue;
        fillDiff[s]++;
        fillDiff[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillDiff[c];
      const canFill = run > 0;
      let canEmpty = false;
      if (cells[c] !== FILLED) {
        for (let j = 0; j <= k; j++) {
          if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
            canEmpty = true;
            break;
          }
        }
      }
      if (!canFill && !canEmpty) return false;
      out[c] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
    }
    return true;
  }

  // Number of placements of this line consistent with `cells`, capped at
  // cap + 1 (so a result > cap means "more than cap").
  countPlacements(cells: Uint8Array, clue: Clue, cap: number): number {
    const L = cells.length;
    const k = clue.length;
    const W = this.maxL + 1;
    const { cnt, prefFilled, prefEmpty } = this;
    for (let i = 0; i < L; i++) {
      prefFilled[i + 1] = prefFilled[i] + (cells[i] === FILLED ? 1 : 0);
      prefEmpty[i + 1] = prefEmpty[i] + (cells[i] === EMPTY ? 1 : 0);
    }
    const lim = cap + 1;
    for (let i = 0; i <= L; i++) cnt[i] = prefFilled[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const row = j * W;
      const prev = (j - 1) * W;
      cnt[row] = 0;
      for (let i = 1; i <= L; i++) {
        let v = cells[i - 1] !== FILLED ? cnt[row + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && prefEmpty[i] - prefEmpty[s] === 0) {
          if (s === 0) v += cnt[prev];
          else if (cells[s - 1] !== FILLED) v += cnt[prev + s - 1];
        }
        cnt[row + i] = v > lim ? lim : v;
      }
    }
    return cnt[k * W + L];
  }

  // Enumerate placements (full line assignments) consistent with `cells`,
  // in deterministic order, at most `cap` of them. Each placement is a
  // Uint8Array of FILLED/EMPTY of length L.
  enumeratePlacements(cells: Uint8Array, clue: Clue, cap: number): Uint8Array[] {
    const L = cells.length;
    const k = clue.length;
    const W = this.maxL + 1;
    const { fwd, bwd, prefEmpty } = this;
    if (!this.buildTables(cells, clue)) return [];
    const out: Uint8Array[] = [];
    const line = new Uint8Array(L).fill(EMPTY);
    const place = (j: number, from: number): void => {
      if (out.length >= cap) return;
      if (j === k) {
        // Remaining cells must hold no filled cell.
        for (let i = from; i < L; i++) if (cells[i] === FILLED) return;
        out.push(line.slice());
        return;
      }
      // First known-filled cell at or after `from`: some block from here
      // on must cover it, so a start past it is impossible. A block that
      // ends before it is still a valid start: a later block covers it.
      let pFirst = -1;
      for (let i = from; i < L; i++) {
        if (cells[i] === FILLED) {
          pFirst = i;
          break;
        }
      }
      const len = clue[j]!;
      for (let s = from; s + len <= L; s++) {
        if (out.length >= cap) return;
        if (pFirst >= 0 && s > pFirst) break;
        if (prefEmpty[s + len] - prefEmpty[s] !== 0) continue;
        const leftOk =
          s === 0
            ? fwd[j * W] === 1
            : cells[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
        if (!leftOk) continue;
        const e = s + len;
        const rightOk =
          e === L
            ? bwd[(j + 1) * W + L] === 1
            : cells[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
        if (!rightOk) continue;
        // Block j occupies [s, e). Cells before s stay EMPTY.
        for (let i = s; i < e; i++) line[i] = FILLED;
        place(j + 1, e + 1);
        for (let i = s; i < e; i++) line[i] = EMPTY;
      }
    };
    place(0, 0);
    return out;
  }
  // Per-cell marginal P(filled) over all placements consistent with
  // `cells`, via forward/backward counting DP (doubles: counts can be
  // astronomically large, but only their ratios matter). `out[c]` gets the
  // marginal for cell c. Returns false on contradiction (no placement).
  marginals(cells: Uint8Array, clue: Clue, out: Float64Array): boolean {
    const L = cells.length;
    const k = clue.length;
    const W = this.maxL + 1;
    const { prefFilled, prefEmpty } = this;
    const fwd = this.cntF ?? (this.cntF = new Float64Array((this.maxK + 1) * (this.maxL + 1)));
    const bwd = this.cntB ?? (this.cntB = new Float64Array((this.maxK + 1) * (this.maxL + 1)));
    for (let i = 0; i < L; i++) {
      prefFilled[i + 1] = prefFilled[i] + (cells[i] === FILLED ? 1 : 0);
      prefEmpty[i + 1] = prefEmpty[i] + (cells[i] === EMPTY ? 1 : 0);
    }
    for (let i = 0; i <= L; i++) fwd[i] = prefFilled[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const row = j * W;
      const prev = (j - 1) * W;
      fwd[row] = 0;
      for (let i = 1; i <= L; i++) {
        let v = cells[i - 1] !== FILLED ? fwd[row + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && prefEmpty[i] - prefEmpty[s] === 0) {
          if (s === 0) v += fwd[prev];
          else if (cells[s - 1] !== FILLED) v += fwd[prev + s - 1];
        }
        fwd[row + i] = v;
      }
    }
    const total = fwd[k * W + L];
    if (total === 0) return false;
    for (let i = 0; i <= L; i++) bwd[k * W + i] = prefFilled[L] - prefFilled[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const row = j * W;
      const next = (j + 1) * W;
      bwd[row + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let v = cells[i] !== FILLED ? bwd[row + i + 1] : 0;
        const e = i + len;
        if (e <= L && prefEmpty[e] - prefEmpty[i] === 0) {
          if (e === L) v += bwd[next + L];
          else if (cells[e] !== FILLED) v += bwd[next + e + 1];
        }
        bwd[row + i] = v;
      }
    }
    for (let c = 0; c < L; c++) {
      // The split below counts placements that avoid cell c; that is only
      // the "cell c is empty" count when c is not already known filled.
      if (cells[c] === FILLED) {
        out[c] = 1;
        continue;
      }
      if (cells[c] === EMPTY) {
        out[c] = 0;
        continue;
      }
      let empty = 0;
      for (let j = 0; j <= k; j++) empty += fwd[j * W + c] * bwd[j * W + c + 1];
      out[c] = 1 - empty / total;
    }
    return true;
  }

}

// ---------------------------------------------------------------------------
// Puzzle solver: propagation to a fixed point + DFS over line placements.
// ---------------------------------------------------------------------------
interface SolveResult {
  grid: Uint8Array; // best-effort grid (FILLED/EMPTY/UNKNOWN)
  solved: boolean;
  work: number; // line solves spent
  nodes: number; // search nodes spent
  overBudget: boolean;
}

// A line is branched on by its placements only while it has at most this
// many; more placements than that, and the search branches on one cell.
const PLACE_CAP = 32;
// Placement counts are computed only for the lines with the fewest
// unknown cells: at most this many candidates a node.
const PICK_CANDIDATES = 8;

interface Pick {
  isRow: boolean;
  index: number;
  count: number; // placements, capped at PLACE_CAP + 1
  cell: number; // first unknown cell of the line with fewest unknowns
}

class Solver {
  private puzzle: Puzzle;
  private dp: LineDP;
  private workBudget: number;
  private nodeBudget: number;
  private probeCap: number;
  private work = 0;
  private nodes = 0;
  private overBudget = false;
  private propChanged = 0; // cells the last propagate call determined
  private probeRd = new Uint8Array(0);
  private probeCd = new Uint8Array(0);
  private rowBuf: Uint8Array;
  private colBuf: Uint8Array;
  private rowOut: Uint8Array;
  private colOut: Uint8Array;
  private margBuf: Float64Array;

  constructor(puzzle: Puzzle, workBudget: number, nodeBudget: number, probeCap: number) {
    this.puzzle = puzzle;
    this.workBudget = workBudget;
    this.nodeBudget = nodeBudget;
    this.probeCap = probeCap;
    const maxL = Math.max(puzzle.width, puzzle.height);
    let maxK = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) maxK = Math.max(maxK, c.length);
    this.dp = new LineDP(maxL, maxK);
    this.rowBuf = new Uint8Array(puzzle.width);
    this.colBuf = new Uint8Array(puzzle.height);
    this.rowOut = new Uint8Array(puzzle.width);
    this.colOut = new Uint8Array(puzzle.height);
    this.margBuf = new Float64Array(Math.max(puzzle.width, puzzle.height));
    this.probeRd = new Uint8Array(puzzle.height);
    this.probeCd = new Uint8Array(puzzle.width);
  }

  // Propagate line solving to a fixed point. `rowDirty`/`colDirty` list the
  // lines to (re)check first; propagation marks further lines dirty as
  // cells are decided. Returns 'solved' | 'stuck' | 'contradiction' |
  // 'overbudget'. Mutates `grid` (and the dirty arrays, which end all 0).
  private propagate(
    grid: Uint8Array,
    rowDirty: Uint8Array,
    colDirty: Uint8Array,
  ): string {
    const { width: W, height: H, rows, cols } = this.puzzle;
    this.propChanged = 0;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x]!;
          this.rowBuf[x] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.workBudget) return 'overbudget';
        if (!this.dp.solve(this.rowBuf, rows[y]!, this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x]!;
            colDirty[x] = 1;
            more = true;
            this.propChanged++;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x]!;
          this.colBuf[y] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.workBudget) return 'overbudget';
        if (!this.dp.solve(this.colBuf, cols[x]!, this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y]!;
            rowDirty[y] = 1;
            more = true;
            this.propChanged++;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  private verify(grid: Uint8Array): boolean {
    const { width: W, height: H, rows, cols } = this.puzzle;
    const lineClue = (get: (i: number) => number, n: number): number[] => {
      const out: number[] = [];
      let run = 0;
      for (let i = 0; i < n; i++) {
        if (get(i) === FILLED) run++;
        else if (run > 0) {
          out.push(run);
          run = 0;
        }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a: number[], b: number[]): boolean =>
      a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      if (!same(lineClue((x) => grid[y * W + x]!, W), rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      if (!same(lineClue((y) => grid[y * W + x]!, H), cols[x]!)) return false;
    }
    return true;
  }

// The line with the fewest consistent placements, counted only among the
// lines with the fewest unknown cells (placement counts track unknown
// counts closely, and counting every line each node is the bottleneck).
// Also reports the first unknown cell of the fewest-unknown line, for
// cell branching. Null when no line has unknown cells.
  private pickLine(grid: Uint8Array): Pick | null {
    const { width: W, height: H, rows, cols } = this.puzzle;
    const cands: number[][] = []; // [unknown, isRow, index, firstCell]
    let fewestCell = -1;
    let fewestUnknown = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0) {
        cands.push([n, 1, y, first]);
        if (n < fewestUnknown) {
          fewestUnknown = n;
          fewestCell = first;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0) {
        cands.push([n, 0, x, first]);
        if (n < fewestUnknown) {
          fewestUnknown = n;
          fewestCell = first;
        }
      }
    }
    if (cands.length === 0) return null;
    cands.sort((a, b) => a[0]! - b[0]! || b[1]! - a[1]! || a[2]! - b[2]!);
    let best: Pick | null = null;
    const limit = Math.min(PICK_CANDIDATES, cands.length);
    for (let i = 0; i < limit; i++) {
      const cand = cands[i]!;
      const isRow = cand[1] === 1;
      const index = cand[2]!;
      let line: Uint8Array;
      if (isRow) {
        for (let x = 0; x < W; x++) this.rowBuf[x] = grid[index * W + x]!;
        line = this.rowBuf;
      } else {
        for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + index]!;
        line = this.colBuf;
      }
      const clue = isRow ? rows[index]! : cols[index]!;
      const c = this.dp.countPlacements(line, clue, PLACE_CAP);
      if (c === 0) return { isRow, index, count: 0, cell: fewestCell };
      if (!best || c < best.count) {
        best = { isRow, index, count: c, cell: fewestCell };
        if (c <= 2) return best;
      }
    }
    return best;
  }

  // Cell probing over the given unknown cells (one pass, no repeat):
  // try each cell both ways with propagation. A value that contradicts
  // is ruled out (the other trial's propagated grid is adopted); cells
  // both trials agree on are set. Returns 'solved' | 'stuck' |
  // 'contradiction' | 'overbudget'. Mutates `grid`.
  private probeCells(grid: Uint8Array, cells: number[]): string {
    const { width: W, height: H } = this.puzzle;
    let changed = false;
    for (const cell of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      if (this.overBudget) return 'overbudget';
      const gF = grid.slice();
      gF[cell] = FILLED;
      this.probeRd.fill(0);
      this.probeCd.fill(0);
      this.probeRd[(cell / W) | 0] = 1;
      this.probeCd[cell % W] = 1;
      const stF = this.propagate(gF, this.probeRd, this.probeCd);
      const changedF = this.propChanged;
      if (stF === 'overbudget') {
        this.overBudget = true;
        return 'overbudget';
      }
      if (stF === 'solved') {
        grid.set(gF);
        return 'solved';
      }
      const gE = grid.slice();
      gE[cell] = EMPTY;
      this.probeRd.fill(0);
      this.probeCd.fill(0);
      this.probeRd[(cell / W) | 0] = 1;
      this.probeCd[cell % W] = 1;
      const stE = this.propagate(gE, this.probeRd, this.probeCd);
      const changedE = this.propChanged;
      if (stE === 'overbudget') {
        this.overBudget = true;
        return 'overbudget';
      }
      if (stE === 'solved') {
        grid.set(gE);
        return 'solved';
      }
      if (stF === 'contradiction' && stE === 'contradiction') return 'contradiction';
      if (stF === 'contradiction') {
        grid.set(gE);
        changed = true;
        continue;
      }
      if (stE === 'contradiction') {
        grid.set(gF);
        changed = true;
        continue;
      }
      // Intersect only when both trials determined at least one cell:
      // otherwise they agree nowhere except the trial cell itself.
      if (changedF > 0 && changedE > 0) {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
            grid[i] = gF[i];
            changed = true;
          }
        }
      }
    }
    return changed ? 'changed' : 'stuck';
  }

  // Full probing to a fixed point: repeat probeCells over all unknown
  // cells until a pass moves nothing. Stops early at `probeCap` work
  // (returning 'stuck') so a big puzzle cannot spend the whole budget
  // probing; the total budget still bounds propagate.
  private probeFull(grid: Uint8Array, probeCap: number): string {
    const { width: W, height: H } = this.puzzle;
    for (let pass = 0; pass < 200; pass++) {
      if (this.work > probeCap) return 'stuck';
      const cells: number[] = [];
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
      if (cells.length === 0) return this.verify(grid) ? 'solved' : 'contradiction';
      const st = this.probeCells(grid, cells);
      if (st !== 'changed') return st;
      const rd = new Uint8Array(H).fill(1);
      const cd = new Uint8Array(W).fill(1);
      const st2 = this.propagate(grid, rd, cd);
      if (st2 === 'overbudget') {
        this.overBudget = true;
        return 'overbudget';
      }
      if (st2 !== 'stuck') return st2;
    }
    return 'stuck';
  }

  // Most-certain unknown cell by placement marginals, over the lines
  // with the fewest unknown cells (at most PICK_CANDIDATES of them):
  // P(filled) of each cell over that line's placements. Returns the cell
  // and its likelier value. Null when nothing is unknown.
  private pickMarginal(grid: Uint8Array): { cell: number; value: number } | null {
    const { width: W, height: H, rows, cols } = this.puzzle;
    const cands: number[][] = []; // [unknown, isRow, index]
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) cands.push([n, 1, y]);
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) cands.push([n, 0, x]);
    }
    if (cands.length === 0) return null;
    cands.sort((a, b) => a[0]! - b[0]! || b[1]! - a[1]! || a[2]! - b[2]!);
    let bestCell = -1;
    let bestValue = FILLED;
    let bestCert = -1;
    const limit = Math.min(PICK_CANDIDATES, cands.length);
    for (let i = 0; i < limit; i++) {
      const cand = cands[i]!;
      const isRow = cand[1] === 1;
      const index = cand[2]!;
      let line: Uint8Array;
      if (isRow) {
        for (let x = 0; x < W; x++) this.rowBuf[x] = grid[index * W + x]!;
        line = this.rowBuf;
      } else {
        for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + index]!;
        line = this.colBuf;
      }
      const clue = isRow ? rows[index]! : cols[index]!;
      if (!this.dp.marginals(line, clue, this.margBuf)) return null;
      if (isRow) {
        for (let x = 0; x < W; x++) {
          if (grid[index * W + x] !== UNKNOWN) continue;
          const m = this.margBuf[x]!;
          const cert = m >= 0.5 ? m : 1 - m;
          if (cert > bestCert) {
            bestCert = cert;
            bestCell = index * W + x;
            bestValue = m >= 0.5 ? FILLED : EMPTY;
          }
        }
      } else {
        for (let y = 0; y < H; y++) {
          if (grid[y * W + index] !== UNKNOWN) continue;
          const m = this.margBuf[y]!;
          const cert = m >= 0.5 ? m : 1 - m;
          if (cert > bestCert) {
            bestCert = cert;
            bestCell = y * W + index;
            bestValue = m >= 0.5 ? FILLED : EMPTY;
          }
        }
      }
    }
    if (bestCell < 0) return null;
    return { cell: bestCell, value: bestValue };
  }

  // Depth-first search. `grid` is propagated first when `rd`/`cd` mark
  // dirty lines (after propagation they are all 0, so a propagated child
  // skips that step). At each node the placements of the most constrained
  // line are tried: every surviving propagated child is kept, their
  // agreement is intersected back into this grid, and only when the
  // intersection moves nothing does the search branch into the children.
  // So placement probing and branching share the same trials.
  private search(grid: Uint8Array, rd: Uint8Array, cd: Uint8Array): Uint8Array | null {
    if (this.overBudget) return null;
    if (++this.nodes > this.nodeBudget) {
      this.overBudget = true;
      return null;
    }
    const { width: W, height: H } = this.puzzle;
    let dirty = false;
    for (let i = 0; i < rd.length; i++) {
      if (rd[i]) {
        dirty = true;
        break;
      }
    }
    if (!dirty) {
      for (let i = 0; i < cd.length; i++) {
        if (cd[i]) {
          dirty = true;
          break;
        }
      }
    }
    if (dirty) {
      const st = this.propagate(grid, rd, cd);
      if (st === 'overbudget') {
        this.overBudget = true;
        return null;
      }
      if (st === 'solved') return grid;
      if (st === 'contradiction') return null;
    }
    const pick = this.pickLine(grid);
    if (!pick) return this.verify(grid) ? grid : null;
    if (pick.count === 0 || pick.count === 1) return null;
    if (pick.count > PLACE_CAP) {
      // Too many placements to enumerate: branch on the most certain
      // cell by placement marginals, likelier value first.
      const choice = this.pickMarginal(grid);
      if (!choice) return this.verify(grid) ? grid : null;
      const cell = choice.cell;
      const first = choice.value;
      const second = first === FILLED ? EMPTY : FILLED;
      for (const value of [first, second]) {
        const g = grid.slice();
        g[cell] = value;
        const rd2 = new Uint8Array(H);
        const cd2 = new Uint8Array(W);
        rd2[(cell / W) | 0] = 1;
        cd2[cell % W] = 1;
        const r = this.search(g, rd2, cd2);
        if (r) return r;
        if (this.overBudget) return null;
      }
      return null;
    }
    // Try every placement of the chosen line.
    let line: Uint8Array;
    if (pick.isRow) {
      for (let x = 0; x < W; x++) this.rowBuf[x] = grid[pick.index * W + x]!;
      line = this.rowBuf;
    } else {
      for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + pick.index]!;
      line = this.colBuf;
    }
    const clue = pick.isRow ? this.puzzle.rows[pick.index]! : this.puzzle.cols[pick.index]!;
    const placements = this.dp.enumeratePlacements(line, clue, PLACE_CAP);
    const children: Uint8Array[] = [];
    for (const p of placements) {
      const g = grid.slice();
      const rd2 = new Uint8Array(H);
      const cd2 = new Uint8Array(W);
      if (pick.isRow) {
        rd2[pick.index] = 1;
        for (let x = 0; x < W; x++) {
          if (g[pick.index * W + x] !== p[x]) {
            g[pick.index * W + x] = p[x]!;
            cd2[x] = 1;
          }
        }
      } else {
        cd2[pick.index] = 1;
        for (let y = 0; y < H; y++) {
          if (g[y * W + pick.index] !== p[y]) {
            g[y * W + pick.index] = p[y]!;
            rd2[y] = 1;
          }
        }
      }
      const st = this.propagate(g, rd2, cd2);
      if (st === 'overbudget') {
        this.overBudget = true;
        return null;
      }
      if (st === 'solved') return g;
      if (st === 'stuck') children.push(g);
    }
    if (children.length === 0) return null;
    if (children.length === 1) {
      // Only one placement survives: it is forced.
      return this.search(children[0]!, new Uint8Array(H), new Uint8Array(W));
    }
    // Intersect the survivors: cells they all agree on are forced.
    const rd3 = new Uint8Array(H);
    const cd3 = new Uint8Array(W);
    let changed = false;
    const first = children[0]!;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const v = first[i]!;
      if (v === UNKNOWN) continue;
      let agree = true;
      for (let k = 1; k < children.length; k++) {
        if (children[k]![i] !== v) {
          agree = false;
          break;
        }
      }
      if (agree) {
        grid[i] = v;
        rd3[(i / W) | 0] = 1;
        cd3[i % W] = 1;
        changed = true;
      }
    }
    if (changed) return this.search(grid, rd3, cd3);
    for (const child of children) {
      const r = this.search(child, new Uint8Array(H), new Uint8Array(W));
      if (r) return r;
      if (this.overBudget) return null;
    }
    return null;
  }

  solve(): SolveResult {
    const { width: W, height: H } = this.puzzle;
    const grid = new Uint8Array(W * H);
    const rd = new Uint8Array(H).fill(1);
    const cd = new Uint8Array(W).fill(1);
    const st = this.propagate(grid, rd, cd);
    if (st === 'solved') {
      return { grid, solved: true, work: this.work, nodes: this.nodes, overBudget: false };
    }
    if (st === 'contradiction') {
      // Cannot happen for a puzzle that has a solution; fall through with
      // the partial grid as best effort.
      return { grid, solved: false, work: this.work, nodes: this.nodes, overBudget: false };
    }
    if (st === 'overbudget') {
      return { grid, solved: false, work: this.work, nodes: this.nodes, overBudget: true };
    }
    // Full probing at the root: cheap for small puzzles, and it collapses
    // the medium ones (i005: 1874 -> ~26 unknowns) before any branching.
    const pst = this.probeFull(grid, this.probeCap);
    if (pst === 'solved') {
      return { grid, solved: true, work: this.work, nodes: this.nodes, overBudget: false };
    }
    if (pst === 'contradiction') {
      return { grid, solved: false, work: this.work, nodes: this.nodes, overBudget: false };
    }
    if (pst === 'overbudget') {
      return { grid, solved: false, work: this.work, nodes: this.nodes, overBudget: true };
    }
    // Probing may have stopped early (probe cap): re-establish the
    // fixed point before searching.
    const rd2 = new Uint8Array(H).fill(1);
    const cd2 = new Uint8Array(W).fill(1);
    const st2 = this.propagate(grid, rd2, cd2);
    if (st2 === 'solved') {
      return { grid, solved: true, work: this.work, nodes: this.nodes, overBudget: false };
    }
    if (st2 === 'overbudget') {
      return { grid, solved: false, work: this.work, nodes: this.nodes, overBudget: true };
    }
    if (st2 === 'contradiction') {
      return { grid, solved: false, work: this.work, nodes: this.nodes, overBudget: false };
    }
    const best = grid.slice();
    const found = this.search(grid, new Uint8Array(H), new Uint8Array(W));
    if (found) {
      return { grid: found, solved: true, work: this.work, nodes: this.nodes, overBudget: false };
    }
    return { grid: best, solved: false, work: this.work, nodes: this.nodes, overBudget: this.overBudget };
  }
}

// Budgets are counted in work units, never in time, so the run is
// deterministic. A line solve is the unit; a 65x69 puzzle spends roughly
// a few hundred line solves per propagation pass.
function budgetsFor(cells: number): { work: number; nodes: number; probeCap: number } {
  if (cells <= 900) return { work: 2_000_000, nodes: 50_000, probeCap: 1_000_000 };
  if (cells <= 2_500) return { work: 4_000_000, nodes: 20_000, probeCap: 2_000_000 };
  // Big puzzles: exact DFS is node-limited and placement counts are in the
  // millions/billions, so the search cannot converge; probing determines
  // ~0 cells. Cap the wasted work so the solver fails fast and the total
  // stays well under the 60 s wall budget. (Verified: all four big practice
  // puzzles hit the node cap unsolved at 300 nodes.)
  return { work: 80_000, nodes: 120, probeCap: 50_000 };
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const { work, nodes, probeCap } = budgetsFor(puzzle.width * puzzle.height);
    const result = new Solver(puzzle, work, nodes, probeCap).solve();
    const lines: string[] = [];
    for (let y = 0; y < puzzle.height; y++) {
      let s = '';
      for (let x = 0; x < puzzle.width; x++) {
        s += result.grid[y * puzzle.width + x] === FILLED ? '#' : '.';
      }
      lines.push(s);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();


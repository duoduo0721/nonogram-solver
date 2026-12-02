// Nonogram solver for make.fun "Build the best nonogram solver, 2 December 2026".
// Written by Muse for @duoduo0721. Original implementation: exact DP line solving,
// propagation to a fixed point, and depth-first search that branches over whole line
// placements. No wall clock, no randomness, no network, no files outside /input and
// /output: the search budget is counted in line solves, so two runs write the same
// bytes. Usage (local): MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out
// node main.ts — the entry itself reads /input and writes /output/<id>/solution.txt.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget for the whole set, counted in line solves (one solveLine call = 1).
// Calibrated locally: a lean DP line solve runs at roughly 60,000 line solves
// a second, so this fits the 60-second wall on one CPU with room to spare,
// and it never depends on the clock.
const TOTAL_WORK = 1500000;
const ABORT = Symbol('abort');

/** Parse puzzle.txt: "<width> <height>", then height row clues, then width column clues. */
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

/**
 * Exact line solver. `line` holds UNKNOWN/FILLED/EMPTY cells, `clue` the block
 * lengths. Writes the cells every consistent arrangement agrees on into `out`
 * and returns true, or returns false when no arrangement fits. Scratch buffers
 * are owned by the caller and reused across calls, so a solve allocates nothing.
 */
class LineSolver {
  constructor(maxLen, maxBlocks) {
    const L = maxLen + 2;
    this.emptyBefore = new Int32Array(L + 1);
    this.filledBefore = new Int32Array(L + 1);
    this.fwd = new Uint8Array((maxBlocks + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxBlocks + 1) * (maxLen + 2));
    this.canEmpty = new Uint8Array(maxLen);
    this.fillMark = new Int32Array(maxLen + 1);
    this.cnt = new Int32Array((maxBlocks + 1) * (maxLen + 1));
    this.W1 = maxLen + 1;
    this.W2 = maxLen + 2;
  }

  solve(line, clue, out) {
    const L = line.length;
    const k = clue.length;
    const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark, W1, W2 } = this;
    // The tables are reused across calls: clear them, or cells past this
    // line's length keep a previous line's values (fwd[j][0] and bwd[j][L]
    // are read but never written below, and stale 1s there corrupt the DP).
    fwd.fill(0);
    bwd.fill(0);
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
    // fwd[j][i]: blocks 0..j-1 fit in line[0..i).
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          ok = j === 1 ? fwd[s] === 1
            : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    // bwd[j][i]: blocks j..k-1 fit in line[i..L).
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          ok = j === k - 1 ? bwd[k * W2 + e] === 1
            : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    // canEmpty[c]: some arrangement leaves c empty.
    canEmpty.fill(0, 0, L);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    // fillMark: difference array over the cells some block placement covers.
    fillMark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /** Number of consistent arrangements, capped at `cap` (0 means none). */
  count(line, clue, cap) {
    const L = line.length;
    const k = clue.length;
    const { emptyBefore, filledBefore, cnt, W1 } = this;
    cnt.fill(0);
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
    for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let n = line[i - 1] !== FILLED ? cnt[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          const add = j === 1 ? (noFilled(0, s) ? 1 : 0)
            : s >= 1 && line[s - 1] !== FILLED ? cnt[prev + s - 1] : 0;
          n += add;
          if (n > cap) n = cap;
        }
        cnt[base + i] = n;
      }
    }
    return cnt[k * W1 + L];
  }

  /**
   * Enumerate every consistent arrangement of `line` against `clue` as a list of
   * filled-cell masks (arrays of 0/1), at most `cap` of them. Uses the same
   * forward/backward tables as solve(); the caller runs solve() first.
   */
  enumerate(line, clue, cap) {
    const L = line.length;
    const k = clue.length;
    const { emptyBefore, fwd, bwd, W1, W2 } = this;
    const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
    const out = [];
    const placed = new Uint8Array(L);
    const rec = (j, from) => {
      if (out.length >= cap) return;
      if (j === k) {
        // Every filled cell of the line must be covered by this placement.
        for (let c = 0; c < L; c++) {
          if (line[c] === FILLED && placed[c] !== 1) return;
        }
        out.push(placed.slice());
        return;
      }
      const len = clue[j];
      for (let s = from; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        for (let c = s; c < e; c++) placed[c] = 1;
        rec(j + 1, e + 1);
        for (let c = s; c < e; c++) placed[c] = 0;
        if (out.length >= cap) return;
      }
    };
    rec(0, 0);
    return out;
  }
}

/** Whether a full grid satisfies every clue. */
function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(clueOf(col), cols[x])) return false;
  }
  return true;
}

/**
 * Line solving to a fixed point on `grid` (changed in place). `dirtyRows` /
 * `dirtyCols` seed the lines to solve (all of them by default): a trial that
 * sets one cell passes only its row and column, so a trial costs a few line
 * solves instead of a whole grid. Returns 'solved', 'stuck' or
 * 'contradiction', plus the line solves spent.
 */
function propagate(puzzle, grid, ls, dirtyRows = null, dirtyCols = null) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      work++;
      if (!ls.solve(rowBuf, rows[y], rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      work++;
      if (!ls.solve(colBuf, cols[x], colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  }
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

/**
 * Depth-first search for one solution. At a stuck node, branch over the whole
 * placements of the line with the fewest consistent arrangements when there
 * are few of them, or over one cell of that line when there are many.
 * `state.work` counts line solves against `state.budget`; when it runs out
 * the search aborts with ABORT, so the run stays deterministic.
 */
function search(puzzle, grid, ls, state) {
  const r = propagate(puzzle, grid, ls);
  state.work += r.work;
  if (state.work > state.budget) return ABORT;
  if (r.status === 'contradiction') return null;
  if (r.status === 'solved') return grid;

  const { width: W, height: H, rows, cols } = puzzle;
  // The line with the fewest consistent placements (at least 2: a line with
  // exactly 1 would already be settled by propagation). Counts are exact
  // (capped at a billion, far above any line's real count), never truncated:
  // a truncated count once picked a line with thousands of placements and
  // enumerated only its first 256, dropping the solution.
  const COUNT_CAP = 1000000000;
  let best = null;
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const scanLine = (buf, clue, isRow, index) => {
    let unknown = 0;
    for (let i = 0; i < buf.length; i++) if (buf[i] === UNKNOWN) unknown++;
    if (unknown === 0) return;
    const n = ls.count(buf, clue, COUNT_CAP);
    if (n >= 2 && (best === null || n < best.n)) {
      best = { n, isRow, index, clue };
    }
  };
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
    scanLine(rowBuf, rows[y], true, y);
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
    scanLine(colBuf, cols[x], false, x);
  }
  if (best === null) return null;

  // Branch over this line's placements when there are few, else over one cell.
  const line = best.isRow ? rowBuf : colBuf;
  if (best.isRow) {
    for (let x = 0; x < W; x++) line[x] = grid[best.index * W + x];
  } else {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + best.index];
  }
  const out = new Int8Array(line.length);
  if (!ls.solve(line, best.clue, out)) return null;
  if (best.n <= 24) {
    const placements = ls.enumerate(line, best.clue, best.n + 1);
    for (const p of placements) {
      const g = grid.slice();
      if (best.isRow) {
        for (let x = 0; x < W; x++) g[best.index * W + x] = p[x] ? FILLED : EMPTY;
      } else {
        for (let y = 0; y < H; y++) g[y * W + best.index] = p[y] ? FILLED : EMPTY;
      }
      const sol = search(puzzle, g, ls, state);
      if (sol === ABORT) return ABORT;
      if (sol) return sol;
    }
    return null;
  }
  const firstUnknown = line.findIndex((c) => c === UNKNOWN);
  const cell = best.isRow ? best.index * W + firstUnknown : firstUnknown * W + best.index;
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const sol = search(puzzle, g, ls, state);
    if (sol === ABORT) return ABORT;
    if (sol) return sol;
  }
  return null;
}

/**
 * Probing on `grid` (changed in place): line solving, then every unknown cell
 * tried both ways. A value that contradicts is ruled out; the cells both
 * trials agree on are forced; a trial that solves is the answer. Passes repeat
 * until one moves nothing. Returns 'solved' (grid holds the solution),
 * 'stuck' or 'contradiction'. Trials seed only their cell's row and column,
 * so each costs a few line solves. `cap` bounds the probe's total work.
 */
function probeGrid(puzzle, grid, ls, state, cap) {
  const { width: W, height: H } = puzzle;
  const start = state.work;
  const budgetLeft = () => cap - (state.work - start);
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (budgetLeft() <= 0) return 'stuck';
      const y = (cell / W) | 0;
      const x = cell % W;
      const trials = [];
      let solvedGrid = null;
      let contradicted = null;
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[y] = 1;
        dc[x] = 1;
        const t = propagate(puzzle, g, ls, dr, dc);
        state.work += t.work;
        if (t.status === 'solved') { solvedGrid = g; break; }
        if (t.status === 'contradiction') { contradicted = v; break; }
        trials.push(g);
        if (budgetLeft() <= 0) return 'stuck';
      }
      if (solvedGrid) {
        grid.set(solvedGrid);
        return 'solved';
      }
      if (contradicted !== null) {
        grid[cell] = contradicted === FILLED ? EMPTY : FILLED;
        const r2 = propagate(puzzle, grid, ls);
        state.work += r2.work;
        if (r2.status === 'solved') return 'solved';
        if (r2.status === 'contradiction') return 'contradiction';
        moved = true;
        continue;
      }
      let changed = false;
      for (let c = 0; c < grid.length; c++) {
        if (grid[c] === UNKNOWN && trials[0][c] !== UNKNOWN && trials[0][c] === trials[1][c]) {
          grid[c] = trials[0][c];
          changed = true;
        }
      }
      if (changed) {
        const r2 = propagate(puzzle, grid, ls);
        state.work += r2.work;
        if (r2.status === 'solved') return 'solved';
        if (r2.status === 'contradiction') return 'contradiction';
        moved = true;
      }
    }
  }
  return 'stuck';
}

/** Solve one puzzle within `budget` line solves; returns a full grid or null. */
function solvePuzzle(puzzle, ls, budget) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const state = { work: 0, budget };
  // Propagate, then probe (it may use up to the whole budget: on a puzzle
  // that answers to probing it settles almost everything, on one that does
  // not it stops after a pass that moves nothing), then depth-first search
  // on what is left.
  const r0 = propagate(puzzle, grid, ls);
  state.work += r0.work;
  if (r0.status === 'solved') return { grid, solved: true, work: state.work };
  if (r0.status === 'contradiction') return { grid, solved: false, work: state.work };
  const pr = probeGrid(puzzle, grid, ls, state, budget);
  if (pr === 'solved') return { grid, solved: true, work: state.work };
  if (pr === 'contradiction') return { grid, solved: false, work: state.work };
  const sol = search(puzzle, grid, ls, state);
  if (sol === ABORT || sol === null) return { grid, solved: false, work: state.work };
  return { grid: sol, solved: true, work: state.work };
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles = ids.map((id) => ({
    id,
    puzzle: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
  }));
  const totalCells = puzzles.reduce((s, p) => s + p.puzzle.width * p.puzzle.height, 0);
  let remaining = TOTAL_WORK;
  const maxLen = Math.max(...puzzles.map((p) => Math.max(p.puzzle.width, p.puzzle.height)));
  const maxBlocks = Math.max(
    ...puzzles.flatMap((p) => [...p.puzzle.rows, ...p.puzzle.cols].map((c) => c.length)),
  );
  const ls = new LineSolver(maxLen, maxBlocks);
  for (const { id, puzzle } of puzzles) {
    const cells = puzzle.width * puzzle.height;
    // Each puzzle gets a share of the remaining budget by its size, at least
    // 30,000 line solves; unsolved puzzles keep their partial grid.
    const budget = Math.max(30000, Math.floor((remaining * cells) / totalCells));
    const { grid, solved, work } = solvePuzzle(puzzle, ls, budget);
    remaining -= work;
    if (!solved) {
      // Fill what propagation settled; the rest stays empty: a valid answer
      // in the stated format, worth 0 unless it happens to satisfy the clues.
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
  }
}

main();

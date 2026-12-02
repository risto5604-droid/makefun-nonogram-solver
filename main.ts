// Nonogram solver — propagation plus search.
// Own design, written fresh for make.fun's "Build the best nonogram solver, 2 December 2026".
// Strategy: exact line solving by forward/backward reachability DP (no placement
// enumeration), iterated to a fixpoint through a work queue; on top of that,
// full probing to a fixpoint (try both values of every unknown cell in a line
// that gained a known cell, force the value whose alternative contradicts) —
// probing is what collapses random dense puzzles, where plain line solving
// leaves ~99% of cells unknown. When probing stalls, branch depth-first: whole
// placements of a line when it has few, otherwise the cell whose fill
// probability (from placement counts) is furthest from 1/2, likeliest value
// first. Budgets are counted in work (line-solve calls), never wall clock, so
// the two graded executions are byte-identical. Plain JavaScript in a .ts file
// (Node 22 runs it as-is); no dependencies, no network, no clock, no
// environment reads.

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Mount stand-ins (the kit's own contract): the grader's container leaves both
// unset, so /input and /output are used there; a run on this machine
// (grade-local --driver process) sets both to its temp dirs. These only say
// WHERE the inputs live, never what they contain, so the outputs are identical
// either way and the two graded executions stay byte-identical.
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const IDS = ['i001', 'i002', 'i003', 'i004', 'i005', 'i006', 'i007', 'i008', 'i009', 'i010'];

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function cluesOfGrid(grid, width, height) {
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) {
    const out = [];
    let run = 0;
    for (let x = 0; x < width; x++) {
      if (grid[y * width + x] === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    rows.push(out);
  }
  for (let x = 0; x < width; x++) {
    const out = [];
    let run = 0;
    for (let y = 0; y < height; y++) {
      if (grid[y * width + x] === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    cols.push(out);
  }
  return { rows, cols };
}

function sameClue(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function gridSatisfies(grid, puzzle) {
  const got = cluesOfGrid(grid, puzzle.width, puzzle.height);
  for (let y = 0; y < puzzle.height; y++) if (!sameClue(got.rows[y], puzzle.rows[y])) return false;
  for (let x = 0; x < puzzle.width; x++) if (!sameClue(got.cols[x], puzzle.cols[x])) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Line solving by reachability DP (methods on PuzzleSolver, sharing scratch
// buffers so the search allocates almost nothing per node).
//
// Two states per (position, blocks placed):
//   p0[i][j]: the first j blocks fit inside the first i cells, and either j = 0
//             or block j-1 ends at or before i-2 (its separator already consumed).
//   p1[i][j]: the first j blocks fit inside the first i cells with block j-1
//             ending exactly at i-1 (its separator still pending).
// A block may only be placed from state 0 (never directly after another block);
// from state 1 only the separator cell may be skipped. This makes the DP exact:
// every real placement induces a path, and every path is a real placement.
// ---------------------------------------------------------------------------

function allocTable(rows, cols) {
  const a = new Array(rows);
  for (let i = 0; i < rows; i++) a[i] = new Uint8Array(cols);
  return a;
}

function allocTableF(rows, cols) {
  const a = new Array(rows);
  for (let i = 0; i < rows; i++) a[i] = new Float64Array(cols);
  return a;
}

// ---------------------------------------------------------------------------
// Puzzle solver: propagation queue + DFS branching.
// ---------------------------------------------------------------------------

class PuzzleSolver {
  constructor(puzzle, workBudget) {
    this.w = puzzle.width;
    this.h = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    this.workBudget = workBudget;
    this.work = 0;
    this.nodesUsed = 0;
    this.exhausted = false;
    this.probeAtNodes = true;
    // Scratch buffers reused by every line solve (search allocates ~nothing).
    const maxLen = Math.max(this.w, this.h);
    let maxBlocks = 0;
    for (const c of this.rows) if (c.length > maxBlocks) maxBlocks = c.length;
    for (const c of this.cols) if (c.length > maxBlocks) maxBlocks = c.length;
    this.sc = {
      f0: allocTable(maxLen + 1, maxBlocks + 1),
      f1: allocTable(maxLen + 1, maxBlocks + 1),
      r0: allocTable(maxLen + 1, maxBlocks + 1),
      r1: allocTable(maxLen + 1, maxBlocks + 1),
      c0: allocTableF(maxLen + 1, maxBlocks + 1),
      c1: allocTableF(maxLen + 1, maxBlocks + 1),
      d0: allocTableF(maxLen + 1, maxBlocks + 1),
      d1: allocTableF(maxLen + 1, maxBlocks + 1),
      cells: new Int8Array(maxLen),
      rev: new Int8Array(maxLen),
      rblocks: new Array(maxBlocks),
      diff: new Int16Array(maxLen + 1),
      fdiff: new Float64Array(maxLen + 1),
      probs: new Float64Array(maxLen),
      emptyPref: new Int16Array(maxLen + 1),
      emptyPrefR: new Int16Array(maxLen + 1),
      canEmpty: new Uint8Array(maxLen),
      canFill: new Uint8Array(maxLen),
      forced: new Int16Array(2 * maxLen),
      probeGrid: new Int8Array(this.w * this.h),
      touched: new Uint8Array(this.h + this.w),
      dirty: new Uint8Array(this.h + this.w),
      nextDirty: new Uint8Array(this.h + this.w),
      inQueue: new Uint8Array(this.h + this.w),
      queue: [],
    };
  }

  // Fill p0/p1 with the two-state reachability DP for `cells[0..n)` vs blocks.
  reach(cells, n, blocks, k, p0, p1) {
    const ep = this.sc.emptyPrefR;
    ep[0] = 0;
    for (let i = 0; i < n; i++) ep[i + 1] = ep[i] + (cells[i] === EMPTY ? 1 : 0);
    for (let i = 0; i <= n; i++) {
      p0[i].fill(0, 0, k + 1);
      p1[i].fill(0, 0, k + 1);
    }
    p0[0][0] = 1;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= k; j++) {
        if (p0[i][j]) {
          if (cells[i] !== FILLED) p0[i + 1][j] = 1; // leave cell i empty
          if (j < k) {
            const b = blocks[j];
            if (i + b <= n && ep[i + b] - ep[i] === 0 && (i + b === n || cells[i + b] !== FILLED)) {
              p1[i + b][j + 1] = 1;
            }
          }
        }
        if (p1[i][j] && cells[i] !== FILLED) p0[i + 1][j] = 1; // pending separator
      }
    }
  }

  // Forced cells of one line. `cells` is scratch (first n entries valid).
  // Returns the number of forced pairs written to this.sc.forced ([pos, value]
  // pairs), or -1 on contradiction.
  lineForced(cells, n, blocks) {
    this.work++;
    const k = blocks.length;
    const sc = this.sc;
    const f0 = sc.f0;
    const f1 = sc.f1;
    const r0 = sc.r0;
    const r1 = sc.r1;
    this.reach(cells, n, blocks, k, f0, f1);
    if (!f0[n][k] && !f1[n][k]) return -1; // no placement at all
    for (let i = 0; i < n; i++) sc.rev[i] = cells[n - 1 - i];
    const rb = sc.rblocks;
    for (let j = 0; j < k; j++) rb[j] = blocks[k - 1 - j];
    this.reach(sc.rev, n, rb, k, r0, r1);
    const canEmpty = sc.canEmpty;
    const canFill = sc.canFill;
    canEmpty.fill(0, 0, n);
    canFill.fill(0, 0, n);
    for (let i = 0; i < n; i++) {
      if (cells[i] !== UNKNOWN) continue;
      for (let j = 0; j <= k; j++) {
        if ((f0[i][j] || f1[i][j]) && (r0[n - i - 1][k - j] || r1[n - i - 1][k - j])) {
          canEmpty[i] = 1;
          break;
        }
      }
    }
    const diff = sc.diff;
    const ep = sc.emptyPref;
    ep[0] = 0;
    for (let i = 0; i < n; i++) ep[i + 1] = ep[i] + (cells[i] === EMPTY ? 1 : 0);
    for (let j = 0; j < k; j++) {
      const b = blocks[j];
      diff.fill(0, 0, n + 1);
      for (let s = 0; s + b <= n; s++) {
        if (!f0[s][j]) continue; // separator before the block already consumed
        if (ep[s + b] - ep[s] !== 0) continue;
        const after = s + b;
        if (after === n) {
          if (j + 1 !== k) continue;
        } else {
          if (cells[after] === FILLED) continue; // separator cell must be empty
          if (!r0[n - after - 1][k - j - 1] && !r1[n - after - 1][k - j - 1]) continue;
        }
        diff[s] += 1;
        diff[s + b] -= 1;
      }
      let run = 0;
      for (let i = 0; i < n; i++) {
        run += diff[i];
        if (run > 0) canFill[i] = 1;
      }
    }
    const forced = sc.forced;
    let count = 0;
    for (let i = 0; i < n; i++) {
      if (cells[i] !== UNKNOWN) continue;
      if (!canFill[i] && !canEmpty[i]) return -1; // no placement covers this cell
      if (canFill[i] && !canEmpty[i]) {
        forced[count * 2] = i;
        forced[count * 2 + 1] = FILLED;
        count++;
      } else if (canEmpty[i] && !canFill[i]) {
        forced[count * 2] = i;
        forced[count * 2 + 1] = EMPTY;
        count++;
      }
    }
    return count;
  }

  // Propagate from a queue of line ids (0..h-1 rows, h..h+w-1 cols).
  // Mutates grid in place. Returns false on contradiction. When `touched` is
  // given, every line that gains a known cell here is marked in it (used by
  // probing to know which lines may have become forceable).
  propagate(grid, queue, touched) {
    const w = this.w;
    const h = this.h;
    const inQueue = this.sc.inQueue;
    inQueue.fill(0);
    const q = this.sc.queue;
    q.length = 0;
    for (const id of queue) { q.push(id); inQueue[id] = 1; }
    let head = 0;
    const cells = this.sc.cells;
    while (head < q.length) {
      const id = q[head++];
      inQueue[id] = 0;
      let clue;
      let len;
      if (id < h) {
        clue = this.rows[id];
        len = w;
        const base = id * w;
        for (let x = 0; x < w; x++) cells[x] = grid[base + x];
      } else {
        clue = this.cols[id - h];
        len = h;
        const x = id - h;
        for (let y = 0; y < h; y++) cells[y] = grid[y * w + x];
      }
      const forcedCount = this.lineForced(cells, len, clue);
      if (forcedCount < 0) return false;
      const forced = this.sc.forced;
      for (let f = 0; f < forcedCount; f++) {
        const pos = forced[f * 2];
        const val = forced[f * 2 + 1];
        let idx;
        let rowId;
        let colId;
        if (id < h) {
          idx = id * w + pos;
          rowId = id;
          colId = h + pos;
        } else {
          idx = pos * w + (id - h);
          rowId = pos;
          colId = id;
        }
        if (grid[idx] === UNKNOWN) {
          grid[idx] = val;
          if (touched) { touched[rowId] = 1; touched[colId] = 1; }
          if (!inQueue[rowId]) { inQueue[rowId] = 1; q.push(rowId); }
          if (!inQueue[colId]) { inQueue[colId] = 1; q.push(colId); }
        } else if (grid[idx] !== val) {
          return false;
        }
      }
    }
    return true;
  }

  // Counting twin of reach(): c0/c1 hold the NUMBER of placements (floats;
  // counts here stay far below 2^53). Same transitions, sums instead of OR.
  countReach(cells, n, blocks, k, c0, c1) {
    this.work++;
    const ep = this.sc.emptyPrefR;
    ep[0] = 0;
    for (let i = 0; i < n; i++) ep[i + 1] = ep[i] + (cells[i] === EMPTY ? 1 : 0);
    for (let i = 0; i <= n; i++) {
      c0[i].fill(0, 0, k + 1);
      c1[i].fill(0, 0, k + 1);
    }
    c0[0][0] = 1;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= k; j++) {
        const a = c0[i][j];
        if (a) {
          if (cells[i] !== FILLED) c0[i + 1][j] += a;
          if (j < k) {
            const b = blocks[j];
            if (i + b <= n && ep[i + b] - ep[i] === 0 && (i + b === n || cells[i + b] !== FILLED)) {
              c1[i + b][j + 1] += a;
            }
          }
        }
        const c = c1[i][j];
        if (c && cells[i] !== FILLED) c0[i + 1][j] += c;
      }
    }
  }

  // P(cell filled) for every cell of one line, over all its placements
  // consistent with the known cells. Writes into this.sc.probs; returns false
  // when the line has no placement (contradiction).
  cellProbabilities(cells, n, blocks) {
    const k = blocks.length;
    const sc = this.sc;
    this.countReach(cells, n, blocks, k, sc.c0, sc.c1);
    const total = sc.c0[n][k] + sc.c1[n][k];
    if (total <= 0) return false;
    for (let i = 0; i < n; i++) sc.rev[i] = cells[n - 1 - i];
    const rb = sc.rblocks;
    for (let j = 0; j < k; j++) rb[j] = blocks[k - 1 - j];
    this.countReach(sc.rev, n, rb, k, sc.d0, sc.d1);
    const diff = sc.fdiff;
    diff.fill(0, 0, n + 1);
    const ep = sc.emptyPref;
    ep[0] = 0;
    for (let i = 0; i < n; i++) ep[i + 1] = ep[i] + (cells[i] === EMPTY ? 1 : 0);
    for (let j = 0; j < k; j++) {
      const b = blocks[j];
      for (let s = 0; s + b <= n; s++) {
        const pre = sc.c0[s][j];
        if (!pre) continue;
        if (ep[s + b] - ep[s] !== 0) continue;
        const after = s + b;
        let suf;
        if (after === n) {
          if (j + 1 !== k) continue;
          suf = 1;
        } else {
          if (cells[after] === FILLED) continue;
          suf = sc.d0[n - after - 1][k - j - 1] + sc.d1[n - after - 1][k - j - 1];
          if (!suf) continue;
        }
        const wgt = (pre * suf) / total;
        diff[s] += wgt;
        diff[s + b] -= wgt;
      }
    }
    const probs = sc.probs;
    let run = 0;
    for (let i = 0; i < n; i++) {
      run += diff[i];
      probs[i] = run;
    }
    return true;
  }

  // Branch cell by probability: on the most-constrained line, the unknown
  // cell whose fill-probability is furthest from 1/2 (the guess most likely
  // to be right). Returns { cell, value } or null.
  pickProbBranch(grid) {
    const w = this.w;
    const h = this.h;
    let bestId = -1;
    let bestCount = Infinity;
    for (let y = 0; y < h; y++) {
      let c = 0;
      const base = y * w;
      for (let x = 0; x < w; x++) if (grid[base + x] === UNKNOWN) c++;
      if (c > 0 && c < bestCount) { bestCount = c; bestId = y; }
    }
    for (let x = 0; x < w; x++) {
      let c = 0;
      for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) c++;
      if (c > 0 && c < bestCount) { bestCount = c; bestId = h + x; }
    }
    if (bestId < 0) return null;
    const cells = this.sc.cells;
    let clue;
    let len;
    if (bestId < h) {
      clue = this.rows[bestId];
      len = w;
      const base = bestId * w;
      for (let x = 0; x < w; x++) cells[x] = grid[base + x];
    } else {
      clue = this.cols[bestId - h];
      len = h;
      const x = bestId - h;
      for (let y = 0; y < h; y++) cells[y] = grid[y * w + x];
    }
    if (!this.cellProbabilities(cells, len, clue)) return { contradiction: true };
    const probs = this.sc.probs;
    let bestCell = -1;
    let bestScore = -1;
    let bestVal = FILLED;
    for (let i = 0; i < len; i++) {
      if (cells[i] !== UNKNOWN) continue;
      const score = Math.abs(probs[i] - 0.5);
      if (score > bestScore) {
        bestScore = score;
        bestVal = probs[i] >= 0.5 ? FILLED : EMPTY;
        bestCell = bestId < h ? bestId * w + i : i * w + (bestId - h);
      }
    }
    if (bestCell < 0) return null;
    return { cell: bestCell, value: bestVal };
  }

  // Enumerate every placement of one line consistent with its known cells,
  // in a fixed deterministic order (place a block first, then skip). Uses the
  // reversed reachability tables to prune dead partial placements, so the walk
  // only visits prefixes of real placements. Returns null when the count
  // exceeds `cap`, [] on contradiction, otherwise the placements (each an
  // Int8Array of FILLED/EMPTY of length n).
  enumeratePlacements(cells, n, blocks, cap) {
    const k = blocks.length;
    const sc = this.sc;
    this.reach(cells, n, blocks, k, sc.f0, sc.f1);
    if (!sc.f0[n][k] && !sc.f1[n][k]) return [];
    for (let i = 0; i < n; i++) sc.rev[i] = cells[n - 1 - i];
    const rb = sc.rblocks;
    for (let j = 0; j < k; j++) rb[j] = blocks[k - 1 - j];
    this.reach(sc.rev, n, rb, k, sc.r0, sc.r1);
    const r0 = sc.r0;
    const r1 = sc.r1;
    // Suffix blocks j..k-1 fit inside cells [i, n)?
    const sufAny = (i, j) => (r0[n - i][k - j] || r1[n - i][k - j]);
    const ep = sc.emptyPref;
    ep[0] = 0;
    for (let i = 0; i < n; i++) ep[i + 1] = ep[i] + (cells[i] === EMPTY ? 1 : 0);
    const out = [];
    const place = new Int8Array(n);
    let over = false;
    const walk = (i, j, state) => {
      if (over) return;
      if (out.length >= cap) { over = true; return; }
      if (i === n) {
        if (j === k) out.push(place.slice());
        return;
      }
      if (state === 1) {
        // Just placed a block: cell i is the forced separator.
        if (cells[i] !== FILLED && sufAny(i + 1, j)) {
          place[i] = EMPTY;
          walk(i + 1, j, 0);
        }
        return;
      }
      // State 0: try placing block j at i first, then skipping cell i.
      if (j < k) {
        const b = blocks[j];
        if (i + b <= n && ep[i + b] - ep[i] === 0 && (i + b === n || cells[i + b] !== FILLED)) {
          const after = i + b;
          const sufOk = after === n ? (j + 1 === k) : (cells[after] !== FILLED && sufAny(after + 1, j + 1));
          if (sufOk) {
            for (let t = i; t < i + b; t++) place[t] = FILLED;
            walk(after, j + 1, 1);
          }
        }
      }
      if (cells[i] !== FILLED && sufAny(i + 1, j)) {
        place[i] = EMPTY;
        walk(i + 1, j, 0);
      }
    };
    walk(0, 0, 0);
    if (over) return null;
    return out;
  }

  // Find a line to branch on by whole placements: the most constrained lines
  // first (fewest unknown cells), first one with 2..128 placements. Returns
  // { lineId, placements } or null.
  pickPlacementBranch(grid) {
    const w = this.w;
    const h = this.h;
    const order = [];
    for (let y = 0; y < h; y++) {
      let c = 0;
      const base = y * w;
      for (let x = 0; x < w; x++) if (grid[base + x] === UNKNOWN) c++;
      if (c > 0) order.push({ id: y, unk: c });
    }
    for (let x = 0; x < w; x++) {
      let c = 0;
      for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) c++;
      if (c > 0) order.push({ id: h + x, unk: c });
    }
    order.sort((a, b) => (a.unk - b.unk) || (a.id - b.id));
    const cells = this.sc.cells;
    const tried = Math.min(order.length, 5);
    for (let t = 0; t < tried; t++) {
      const id = order[t].id;
      let clue;
      let len;
      if (id < h) {
        clue = this.rows[id];
        len = w;
        const base = id * w;
        for (let x = 0; x < w; x++) cells[x] = grid[base + x];
      } else {
        clue = this.cols[id - h];
        len = h;
        const x = id - h;
        for (let y = 0; y < h; y++) cells[y] = grid[y * w + x];
      }
      const placements = this.enumeratePlacements(cells, len, clue, 129);
      if (placements === null) continue; // too many placements: try next line
      if (placements.length === 0) return { lineId: id, placements, contradiction: true };
      return { lineId: id, placements };
    }
    return null;
  }

  // Full probing to a fixpoint. `dirty` marks the lines whose unknown cells
  // may have become forceable (a line is dirty when it gained a known cell
  // since those cells were last probed). For every unknown cell in a dirty
  // line, try both values with propagation on a scratch copy; if one
  // contradicts, force the other in `grid` and propagate the grid, marking
  // every line that gains a cell dirty for the next pass. Returns false on
  // contradiction, true at the fixpoint (or when the work budget is spent,
  // in which case branching takes over). This is the inference that makes
  // random dense puzzles tractable: plain line solving leaves ~99% unknown,
  // probing to a fixpoint collapses it to a handful of cells.
  probeAll(grid, dirty) {
    const w = this.w;
    const h = this.h;
    const probeGrid = this.sc.probeGrid;
    const touched = this.sc.touched;
    const nextDirty = this.sc.nextDirty;
    for (;;) {
      let anyDirty = false;
      for (let i = 0; i < h + w; i++) {
        if (dirty[i]) { anyDirty = true; break; }
      }
      if (!anyDirty) return true;
      nextDirty.fill(0);
      let forcedAny = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (this.work > this.workBudget) return true; // budget spent: branch
        if (grid[cell] !== UNKNOWN) continue;
        const y = Math.floor(cell / w);
        const x = cell - y * w;
        if (!dirty[y] && !dirty[h + x]) continue;
        const rowId = y;
        const colId = h + x;
        probeGrid.set(grid);
        probeGrid[cell] = FILLED;
        const fillOk = this.propagate(probeGrid, [rowId, colId]);
        probeGrid.set(grid);
        probeGrid[cell] = EMPTY;
        const emptyOk = this.propagate(probeGrid, [rowId, colId]);
        if (!fillOk && !emptyOk) return false;
        if (!fillOk || !emptyOk) {
          grid[cell] = fillOk ? FILLED : EMPTY;
          forcedAny = true;
          nextDirty[rowId] = 1;
          nextDirty[colId] = 1;
          touched.fill(0);
          if (!this.propagate(grid, [rowId, colId], touched)) return false;
          for (let i = 0; i < h + w; i++) if (touched[i]) nextDirty[i] = 1;
        }
      }
      if (!forcedAny) return true;
      dirty.set(nextDirty);
    }
  }

  isSolved(grid) {
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
    return true;
  }

  // Pick a branch cell: first unknown cell of the row/column with the fewest
  // unknown cells (> 0). Deterministic tie-break by line index.
  pickBranchCell(grid) {
    const w = this.w;
    const h = this.h;
    let bestCount = Infinity;
    let bestRow = -1;
    let bestCol = -1;
    for (let y = 0; y < h; y++) {
      let c = 0;
      const base = y * w;
      for (let x = 0; x < w; x++) if (grid[base + x] === UNKNOWN) c++;
      if (c > 0 && c < bestCount) { bestCount = c; bestRow = y; bestCol = -1; }
    }
    for (let x = 0; x < w; x++) {
      let c = 0;
      for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) c++;
      if (c > 0 && c < bestCount) { bestCount = c; bestRow = -1; bestCol = x; }
    }
    if (bestRow >= 0) {
      const base = bestRow * w;
      for (let x = 0; x < w; x++) if (grid[base + x] === UNKNOWN) return base + x;
    }
    if (bestCol >= 0) {
      for (let y = 0; y < h; y++) if (grid[y * w + bestCol] === UNKNOWN) return y * w + bestCol;
    }
    return -1;
  }

  // Depth-first search. `queue` holds the lines to (re)solve first: every line
  // for the root call, just the two lines through the guessed cell deeper down.
  // Returns a solved grid, or null (contradiction / budget).
  search(grid, queue) {
    this.nodesUsed++;
    if (this.work > this.workBudget) { this.exhausted = true; return null; }
    const w = this.w;
    const h = this.h;
    const dirty = this.sc.dirty;
    dirty.fill(0);
    if (!this.propagate(grid, queue, dirty)) return null;
    if (this.isSolved(grid)) return grid;
    // Full probing to a fixpoint (dirty lines only): this is what collapses
    // the ambiguity; plain line solving leaves ~99% of cells unknown here.
    if (this.probeAtNodes && !this.probeAll(grid, dirty)) return null;
    if (this.isSolved(grid)) return grid;
    // Branch on a whole line's placements when a line has few enough of them:
    // one placement fixes the entire line and propagation cascades from it.
    const branch = this.pickPlacementBranch(grid);
    if (branch) {
      if (branch.contradiction) return null;
      const lineId = branch.lineId;
      const q = [lineId];
      if (lineId < h) {
        for (let x = 0; x < w; x++) q.push(h + x);
      } else {
        for (let y = 0; y < h; y++) q.push(y);
      }
      for (const pl of branch.placements) {
        const next = grid.slice();
        if (lineId < h) {
          const base = lineId * w;
          for (let x = 0; x < w; x++) next[base + x] = pl[x];
        } else {
          const x = lineId - h;
          for (let y = 0; y < h; y++) next[y * w + x] = pl[y];
        }
        const found = this.search(next, q);
        if (found) return found;
        if (this.exhausted) return null;
      }
      return null;
    }
    const pb = this.pickProbBranch(grid);
    if (pb && pb.contradiction) return null;
    const cell = pb ? pb.cell : this.pickBranchCell(grid);
    if (cell < 0) return null;
    const rowId = Math.floor(cell / w);
    const colId = h + (cell % w);
    // Try the more probable value first (from pickProbBranch), else FILLED.
    const order = pb ? [pb.value, 1 - pb.value] : [FILLED, EMPTY];
    for (const val of order) {
      const next = grid.slice();
      next[cell] = val;
      const found = this.search(next, [rowId, colId]);
      if (found) return found;
      if (this.exhausted) return null;
    }
    return null;
  }

  solve() {
    const grid = new Int8Array(this.w * this.h).fill(UNKNOWN);
    const all = [];
    for (let i = 0; i < this.h + this.w; i++) all.push(i);
    const puzzle = { width: this.w, height: this.h, rows: this.rows, cols: this.cols };
    let found = null;
    if (this.propagate(grid, all)) {
      // Root probing starts with every line dirty: nothing has been probed yet.
      const dirty = this.sc.dirty;
      dirty.fill(1);
      if (this.probeAll(grid, dirty) && this.isSolved(grid)) {
        found = grid;
      } else if (this.work <= this.workBudget) {
        found = this.search(grid, all);
      }
    }
    if (found && gridSatisfies(found, puzzle)) return { grid: found, solved: true };
    // Budget exhausted or search failed: return the best-effort grid we have
    // (unknowns as empty) so the answer is at least correctly formatted.
    return { grid: this.fallbackGrid(grid), solved: false };
  }

  fallbackGrid(grid) {
    const out = new Int8Array(this.w * this.h);
    for (let i = 0; i < out.length; i++) out[i] = grid[i] === FILLED ? FILLED : EMPTY;
    return out;
  }
}

function workBudgetFor(width, height) {
  // Work units are line-solve calls; larger lines cost more wall per unit, so
  // large puzzles get fewer units. Calibrated on the practice set (i005, the
  // hardest solvable one, needs ~92k; small ones need <1k): the whole set
  // must stay far inside the 60 s wall even on a slower grader sandbox.
  const side = Math.max(width, height);
  if (side <= 30) return 30000;
  if (side <= 50) return 150000;
  return 60000;
}

function solvePuzzle(puzzle) {
  const solver = new PuzzleSolver(puzzle, workBudgetFor(puzzle.width, puzzle.height));
  return solver.solve();
}

function gridToText(grid, width, height) {
  const lines = [];
  for (let y = 0; y < height; y++) {
    let line = '';
    const base = y * width;
    for (let x = 0; x < width; x++) line += grid[base + x] === FILLED ? '#' : '.';
    lines.push(line);
  }
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Main: solve all ten instances.
// ---------------------------------------------------------------------------

function main() {
  for (const id of IDS) {
    const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    const puzzle = parsePuzzle(text);
    const { grid } = solvePuzzle(puzzle);
    const outDir = join(OUTPUT_DIR, id);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, 'solution.txt'), gridToText(grid, puzzle.width, puzzle.height), 'utf8');
  }
}

main();

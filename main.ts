// Nonogram solver: exact line solving (forward/backward DP over block
// placements) to a fixed point, full cell probing, placement probing on the
// most constrained lines, then depth-first search branching on whole line
// placements (falling back to single-cell branching when no line has few
// placements). Deterministic by construction: no clock reads, no randomness;
// all search is cut off by a counted work budget (line solves), never by
// time, so two runs agree byte for byte. A puzzle that exhausts its budget
// is answered with its partial grid (unknown cells empty), which keeps the
// answer in the stated format.
//
// Usage: node /bot/main.ts — reads /input/<id>/puzzle.txt, writes
// /output/<id>/solution.txt. MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
// override the directories for local runs; MAKEFUN_DEBUG=1 logs per-puzzle
// status and work to stderr.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height!; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width!; x++) cols.push(clue(lines[1 + height! + x]));
  return { width: width!, height: height!, rows, cols };
}

type LineScratch = {
  preF: Int32Array;
  preE: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canE: Uint8Array;
  diff: Int32Array;
};

function makeLineScratch(maxL: number, maxK: number): LineScratch {
  return {
    preF: new Int32Array(maxL + 1),
    preE: new Int32Array(maxL + 1),
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    canE: new Uint8Array(maxL),
    diff: new Int32Array(maxL + 1),
  };
}

// One line solved exactly: every placement of the blocks consistent with the
// line's known cells is weighed; `out` gets the cells every placement agrees
// on. Returns false when no placement fits (a contradiction). `S` is scratch
// space reused across calls (sized for the longest line / most blocks).
function solveLine(line: Int8Array, clue: number[], out: Int8Array, S: LineScratch): boolean {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const preF = S.preF.subarray(0, L + 1);
  const preE = S.preE.subarray(0, L + 1);
  preF[0] = 0;
  preE[0] = 0;
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noF = (a: number, b: number): boolean => preF[b]! - preF[a]! === 0;
  const noE = (a: number, b: number): boolean => preE[b]! - preE[a]! === 0;

  // fwd[j * W + i]: blocks 0..j-1 fit inside [0, i). The DP loops below
  // never write fwd[j * W + 0] (j >= 1) or bwd[j * W + L] (j < k), which
  // must read 0, so clear the scratch first (it is reused across calls).
  const fwd = S.fwd.subarray(0, (k + 1) * W);
  fwd.fill(0);
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const row = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[row + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
      const s = i - len;
      if (ok === 0 && s >= 0 && noE(s, i)) {
        if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1 ? 1 : 0;
      }
      fwd[row + i] = ok;
    }
  }
  if (fwd[k * W + L] !== 1) return false;

  // bwd[j * W + i]: blocks j..k-1 fit inside [i, L).
  const bwd = S.bwd.subarray(0, (k + 1) * W);
  bwd.fill(0);
  for (let i = 0; i <= L; i++) bwd[k * W + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const row = j * W;
    const next = (j + 1) * W;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[row + i + 1] === 1) ok = 1;
      const e = i + len;
      if (ok === 0 && e <= L && noE(i, e)) {
        if (j === k - 1) ok = bwd[k * W + e] === 1 ? 1 : 0;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1 ? 1 : 0;
      }
      bwd[row + i] = ok;
    }
  }

  // A cell can be empty when some split of the blocks leaves it out.
  const canE = S.canE.subarray(0, L);
  canE.fill(0);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
        canE[c] = 1;
        break;
      }
    }
  }
  // A cell can be filled when some block placement covers it (difference array).
  const diff = S.diff.subarray(0, L + 1);
  diff.fill(0);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      let left: boolean;
      if (j === 0) left = fwd[s] === 1;
      else left = s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      let right: boolean;
      if (j === k - 1) right = bwd[k * W + e] === 1;
      else right = e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c]!;
    const f = run > 0;
    const e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// All placements of a line's blocks consistent with its known cells, each as
// the list of block start positions. Returns null when there are more than
// `cap` of them (the caller treats that as "too many to count").
function placements(line: Int8Array, clue: number[], cap: number): number[][] | null {
  const L = line.length;
  const k = clue.length;
  const out: number[][] = [];
  const starts: number[] = [];
  const rec = (j: number, pos: number): void => {
    if (out.length > cap) return;
    if (j === k) {
      // The cell just before pos is the separator after the last block; it
      // must be empty too (pos is one past it), so check from pos - 1.
      for (let i = Math.max(0, pos - 1); i < L; i++) if (line[i] === FILLED) return;
      out.push(starts.slice());
      return;
    }
    const len = clue[j]!;
    let minRest = 0;
    for (let t = j + 1; t < k; t++) minRest += clue[t]! + 1;
    for (let s = pos; s + len + minRest <= L; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) {
        if (line[i] === FILLED) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
      for (let i = s; i < s + len; i++) {
        if (line[i] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      if (j < k - 1 && (s + len >= L || line[s + len] === FILLED)) continue;
      starts.push(s);
      rec(j + 1, s + len + 1);
      starts.pop();
      if (out.length > cap) return;
    }
  };
  rec(0, 0);
  return out.length > cap ? null : out;
}

type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

class Solver {
  p: Puzzle;
  work = 0;
  limit: number;
  scratch: LineScratch;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;

  constructor(p: Puzzle, limit: number) {
    this.p = p;
    this.limit = limit;
    let maxK = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
    this.scratch = makeLineScratch(Math.max(p.width, p.height), maxK);
    this.rowDirty = new Uint8Array(p.height);
    this.colDirty = new Uint8Array(p.width);
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
  }

  // Line solving to a fixed point. `grid` is changed in place. When seed
  // dirty sets are given, only those lines are solved first (a trial that
  // changed one cell seeds its row and column); otherwise every line.
  propagate(grid: Int8Array, seedRows: Uint8Array | null = null, seedCols: Uint8Array | null = null): Status {
    const { width: W, height: H, rows, cols } = this.p;
    const rd = this.rowDirty;
    const cd = this.colDirty;
    if (seedRows === null) rd.fill(1);
    else rd.set(seedRows);
    if (seedCols === null) cd.fill(1);
    else cd.set(seedCols);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (rd[y] === 0) continue;
        rd[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x]!;
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.limit) return 'budget';
        if (!solveLine(this.rowBuf, rows[y]!, this.rowOut, this.scratch)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x]!;
            cd[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (cd[x] === 0) continue;
        cd[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x]!;
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.limit) return 'budget';
        if (!solveLine(this.colBuf, cols[x]!, this.colOut, this.scratch)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y]!;
            rd[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid: Int8Array): boolean {
    const { width: W, height: H, rows, cols } = this.p;
    for (let y = 0; y < H; y++) {
      if (!sameClue(lineClueOf(grid, y * W, 1, W), rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      if (!sameClue(lineClueOf(grid, x, W, H), cols[x]!)) return false;
    }
    return true;
  }

  unknownCount(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  // Full cell probing: every unknown cell tried filled and empty (each trial
  // propagated from just its row and column). A value that contradicts is
  // ruled out; the cells both trials agree on are fixed. Repeats until a
  // full pass moves nothing. Only used on boards small enough for the
  // O(unknowns x cells) intersection pass to stay cheap.
  probe(grid: Int8Array): Status {
    const { width: W, height: H } = this.p;
    const seedR = new Uint8Array(H);
    const seedC = new Uint8Array(W);
    for (let pass = 0; pass < 12; pass++) {
      let moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const y = (cell / W) | 0;
        const x = cell % W;
        seedR.fill(0);
        seedC.fill(0);
        seedR[y] = 1;
        seedC[x] = 1;
        const gA = grid.slice();
        gA[cell] = FILLED;
        const rA = this.propagate(gA, seedR, seedC);
        if (rA === 'budget') return 'budget';
        if (rA === 'solved') {
          grid.set(gA);
          return 'solved';
        }
        const gB = grid.slice();
        gB[cell] = EMPTY;
        const rB = this.propagate(gB, seedR, seedC);
        if (rB === 'budget') return 'budget';
        if (rB === 'solved') {
          grid.set(gB);
          return 'solved';
        }
        if (rA === 'contradiction' && rB === 'contradiction') return 'contradiction';
        if (rA === 'contradiction') {
          grid.set(gB);
          moved = true;
          continue;
        }
        if (rB === 'contradiction') {
          grid.set(gA);
          moved = true;
          continue;
        }
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
            grid[i] = gA[i]!;
            changed = true;
          }
        }
        if (changed) {
          moved = true;
          const r = this.propagate(grid);
          if (r !== 'stuck') return r;
        }
        if (this.work > this.limit) return 'budget';
      }
      if (!moved) break;
    }
    return 'stuck';
  }

  // The line with the fewest placements (>1): its kind, index and placements.
  // Returns null when every line is already forced or has too many placements.
  bestLine(grid: Int8Array): { isRow: boolean; index: number; pls: number[][] } | null {
    const { width: W, height: H, rows, cols } = this.p;
    let best: { isRow: boolean; index: number; pls: number[][] } | null = null;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let unknown = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unknown++;
      if (unknown === 0) continue;
      for (let x = 0; x < W; x++) this.rowBuf[x] = grid[y * W + x]!;
      const pls = placements(this.rowBuf.subarray(0, W), rows[y]!, 512);
      if (pls === null || pls.length <= 1) continue;
      if (pls.length < bestCount) {
        bestCount = pls.length;
        best = { isRow: true, index: y, pls };
        if (bestCount === 2) return best;
      }
    }
    for (let x = 0; x < W; x++) {
      let unknown = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unknown++;
      if (unknown === 0) continue;
      for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + x]!;
      const pls = placements(this.colBuf.subarray(0, H), cols[x]!, 512);
      if (pls === null || pls.length <= 1) continue;
      if (pls.length < bestCount) {
        bestCount = pls.length;
        best = { isRow: false, index: x, pls };
        if (bestCount === 2) return best;
      }
    }
    return best;
  }

  // First unknown cell of the line (row or column) with the fewest unknowns.
  branchCell(grid: Int8Array): number {
    const { width: W, height: H } = this.p;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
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
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  // Try every placement of the chosen line with propagation behind it: drop
  // the ones that contradict, fix the cells every survivor agrees on. Returns
  // 'solved' | 'stuck' (nothing moved) | 'contradiction' | 'budget' | 'moved'.
  probeLine(grid: Int8Array, line: { isRow: boolean; index: number; pls: number[][] }): Status | 'moved' {
    const { width: W, height: H } = this.p;
    const clue = line.isRow ? this.p.rows[line.index]! : this.p.cols[line.index]!;
    const survivors: Int8Array[] = [];
    for (const starts of line.pls) {
      const g = grid.slice();
      applyPlacement(g, W, H, line.isRow, line.index, clue, starts);
      const r = this.propagate(g);
      if (r === 'budget') return 'budget';
      if (r === 'contradiction') continue;
      if (r === 'solved') {
        grid.set(g);
        return 'solved';
      }
      survivors.push(g);
    }
    if (survivors.length === 0) return 'contradiction';
    if (survivors.length === 1) {
      grid.set(survivors[0]!);
      return 'moved';
    }
    let moved = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const v = survivors[0]![i]!;
      if (v === UNKNOWN) continue;
      let same = true;
      for (let s = 1; s < survivors.length; s++) {
        if (survivors[s]![i] !== v) {
          same = false;
          break;
        }
      }
      if (same) {
        grid[i] = v;
        moved = true;
      }
    }
    return moved ? 'moved' : 'stuck';
  }

  // Depth-first search over line placements (single-cell branching when no
  // line has few placements). `grid` is changed in place and holds a
  // solution on 'solved'.
  search(grid: Int8Array, depth: number): Status {
    let probed = false;
    for (;;) {
      const r = this.propagate(grid);
      if (r !== 'stuck') return r;
      // Full probing once at the root, on boards small enough for it.
      if (depth === 0 && !probed && grid.length <= 2600) {
        probed = true;
        const pr = this.probe(grid);
        if (pr !== 'stuck') return pr;
        continue;
      }
      const line = this.bestLine(grid);
      if (line !== null) {
        // Shallow placement probing: test the most constrained line's
        // placements before branching, so the cells every survivor agrees
        // on are fixed for free.
        if (depth <= 1 && line.pls.length <= 32) {
          const pr = this.probeLine(grid, line);
          if (pr === 'solved' || pr === 'contradiction' || pr === 'budget') return pr;
          if (pr === 'moved') continue;
        }
        const { width: W, height: H } = this.p;
        const clue = line.isRow ? this.p.rows[line.index]! : this.p.cols[line.index]!;
        for (const starts of line.pls) {
          const g = grid.slice();
          applyPlacement(g, W, H, line.isRow, line.index, clue, starts);
          const s = this.search(g, depth + 1);
          if (s === 'solved') {
            grid.set(g);
            return 'solved';
          }
          if (s === 'budget') return 'budget';
        }
        return 'stuck';
      }
      const cell = this.branchCell(grid);
      if (cell < 0) return 'stuck';
      // Single-cell branching on a big board is hopeless (both values
      // survive line solving almost everywhere, so the tree explodes):
      // leave the partial grid rather than burn the set's wall budget.
      if (grid.length > 2600) return 'stuck';
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const s = this.search(g, depth + 1);
        if (s === 'solved') {
          grid.set(g);
          return 'solved';
        }
        if (s === 'budget') return 'budget';
      }
      return 'stuck';
    }
  }
}

// Write one placement into a grid: the line's cells become filled exactly on
// the blocks, empty elsewhere.
function applyPlacement(
  grid: Int8Array,
  W: number,
  H: number,
  isRow: boolean,
  index: number,
  clue: number[],
  starts: number[],
): void {
  const L = isRow ? W : H;
  for (let i = 0; i < L; i++) {
    const cell = isRow ? index * W + i : i * W + index;
    grid[cell] = EMPTY;
  }
  for (let j = 0; j < clue.length; j++) {
    for (let i = 0; i < clue[j]!; i++) {
      const pos = starts[j]! + i;
      const cell = isRow ? index * W + pos : pos * W + index;
      grid[cell] = FILLED;
    }
  }
}

function lineClueOf(grid: Int8Array, start: number, step: number, n: number): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (grid[start + i * step] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget in line solves, per puzzle: small and medium boards get enough
// for full probing plus search; the big boards get a small budget (line
// solving there settles almost nothing, and a deep search would only burn
// the set's 60 s wall). The budget is counted, never clocked, so the run
// is deterministic.
const PER_PUZZLE_WORK = (p: Puzzle): number =>
  p.width * p.height <= 2600 ? 400000 : 60000;

for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle, PER_PUZZLE_WORK(puzzle));
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const status = solver.search(grid, 0);
  if (process.env.MAKEFUN_DEBUG === '1') {
    console.error(`${id}: ${status} work=${solver.work} unknown=${solver.unknownCount(grid)}`);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}

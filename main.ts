// Nonogram solver: each puzzle encoded to SAT (cell variables + block-start variables) and solved by a
// small CDCL solver (two watched literals, binary implication lists, VSIDS, 1-UIP learning with minimisation,
// Luby restarts, phase saving, LBD-based clause deletion). Work is counted in propagation steps, never the clock,
// so two runs write the same bytes.
import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const OPT = { glu: 1, decay0: 0.8 }; // glucose-style restarts, VSIDS decay ramping 0.80 -> 0.95
const TOTAL_WORK = 1.8e8; // propagation steps for the whole set

function parse(text) {
  const L = text.split('\n');
  const [W, H] = L[0].trim().split(/\s+/).map(Number);
  const cl = (s) => (s ?? '0').trim().split(/\s+/).map(Number).filter((x) => x > 0);
  const rows = [], cols = [];
  for (let y = 0; y < H; y++) rows.push(cl(L[1 + y]));
  for (let x = 0; x < W; x++) cols.push(cl(L[1 + H + x]));
  return { W, H, rows, cols };
}

// ---------------------------------------------------------------- CDCL
class Solver {
  constructor() {
    this.n = 0;
    this.pending = []; // clauses before init
    this.units = [];
    this.unsat = false;
    this.work = 0;
    // clause arena: [size, flags(1 learnt, 2 deleted), lbd, lits...]
    this.ar = new Int32Array(1 << 20); this.top = 0;
    this.learnts = [];
  }
  newVar() { return this.n++; }
  addClause(lits) {
    if (lits.length === 0) { this.unsat = true; return; }
    if (lits.length === 1) { this.units.push(lits[0]); return; }
    this.pending.push(lits);
  }
  alloc(lits, learnt, lbd) {
    const need = this.top + lits.length + 3;
    if (need > this.ar.length) { let m = this.ar.length * 2; while (m < need) m *= 2; const a = new Int32Array(m); a.set(this.ar.subarray(0, this.top)); this.ar = a; }
    const c = this.top, ar = this.ar;
    ar[c] = lits.length; ar[c + 1] = learnt ? 1 : 0; ar[c + 2] = lbd;
    for (let i = 0; i < lits.length; i++) ar[c + 3 + i] = lits[i];
    this.top = need;
    return c;
  }
  init() {
    const n = this.n, N2 = 2 * n;
    this.assign = new Int8Array(n);
    this.level = new Int32Array(n);
    this.reason = new Int32Array(n).fill(-1);
    this.trail = new Int32Array(n); this.tl = 0; this.qhead = 0;
    this.lim = [];
    this.act = new Float64Array(n); this.inc = 1;
    this.phase = new Int8Array(n);
    this.seen = new Uint8Array(n);
    this.heap = new Int32Array(n); this.hpos = new Int32Array(n).fill(-1); this.hn = 0;
    this.watches = new Array(N2); this.bins = new Array(N2);
    for (let i = 0; i < N2; i++) { this.watches[i] = []; this.bins[i] = []; }
    this.nDec = OPT.cells ? this.nCells : n;
    for (let v = 0; v < this.nDec; v++) this.heapInsert(v);
    for (const lits of this.pending) this.attach(this.alloc(lits, false, 0));
    this.pending = null;
    for (const u of this.units) {
      const val = this.lv(u);
      if (val === -1) { this.unsat = true; return; }
      if (val === 0) this.enqueue(u, -1);
    }
    if (this.propagate() !== -1) this.unsat = true;
  }
  attach(c) {
    const ar = this.ar, a = ar[c + 3], b = ar[c + 4];
    if (ar[c] === 2) { this.bins[a].push(b, c); this.bins[b].push(a, c); }
    else { this.watches[a].push(c, b); this.watches[b].push(c, a); }
  }
  lv(l) { const a = this.assign[l >> 1]; return l & 1 ? -a : a; }
  enqueue(l, r) {
    const v = l >> 1;
    this.assign[v] = l & 1 ? -1 : 1;
    this.level[v] = this.lim.length;
    this.reason[v] = r;
    this.trail[this.tl++] = l;
  }
  propagate() {
    const assign = this.assign, level = this.level, reason = this.reason, trail = this.trail, watches = this.watches, bins = this.bins;
    const ar = this.ar;
    const dl = this.lim.length;
    let tl = this.tl, qhead = this.qhead, work = 0, confl = -1;
    outer: while (qhead < tl) {
      const p = trail[qhead++];
      const f = p ^ 1;
      const bl = bins[f];
      work += 1 + (bl.length >> 3);
      for (let i = 0; i < bl.length; i += 2) {
        const q = bl[i];
        const a = assign[q >> 1];
        if (a === 0) { const v = q >> 1; assign[v] = q & 1 ? -1 : 1; level[v] = dl; reason[v] = bl[i + 1]; trail[tl++] = q; continue; }
        if ((q & 1 ? -a : a) === -1) { confl = bl[i + 1]; break outer; }
      }
      const ws = watches[f];
      let i = 0, j = 0;
      const n = ws.length;
      while (i < n) {
        const cr = ws[i], blk = ws[i + 1];
        i += 2;
        let a = assign[blk >> 1];
        if ((blk & 1 ? -a : a) === 1) { ws[j++] = cr; ws[j++] = blk; continue; }
        if (ar[cr + 1] & 2) continue; // deleted
        work++;
        const c0 = cr + 3;
        if (ar[c0] === f) { ar[c0] = ar[c0 + 1]; ar[c0 + 1] = f; }
        const first = ar[c0];
        a = assign[first >> 1];
        if (first !== blk && (first & 1 ? -a : a) === 1) { ws[j++] = cr; ws[j++] = first; continue; }
        const end = c0 + ar[cr];
        let found = false;
        for (let k = c0 + 2; k < end; k++) {
          const q = ar[k];
          const b = assign[q >> 1];
          if ((q & 1 ? -b : b) !== -1) { ar[c0 + 1] = q; ar[k] = f; watches[q].push(cr, first); found = true; break; }
        }
        if (found) continue;
        ws[j++] = cr; ws[j++] = first;
        if (a === 0) { const v = first >> 1; assign[v] = first & 1 ? -1 : 1; level[v] = dl; reason[v] = cr; trail[tl++] = first; }
        else {
          confl = cr;
          while (i < n) ws[j++] = ws[i++];
          ws.length = j;
          break outer;
        }
      }
      ws.length = j;
    }
    this.work += work;
    this.tl = tl;
    this.qhead = confl === -1 ? qhead : tl;
    return confl;
  }
  heapUp(i) {
    const h = this.heap, pos = this.hpos, act = this.act;
    const v = h[i];
    while (i > 0) {
      const p = (i - 1) >> 1;
      const u = h[p];
      if (act[u] > act[v] || (act[u] === act[v] && u < v)) break;
      h[i] = u; pos[u] = i; i = p;
    }
    h[i] = v; pos[v] = i;
  }
  heapDown(i) {
    const h = this.heap, pos = this.hpos, act = this.act, n = this.hn;
    const v = h[i];
    for (;;) {
      let c = 2 * i + 1;
      if (c >= n) break;
      if (c + 1 < n) {
        const a = h[c], b = h[c + 1];
        if (act[b] > act[a] || (act[b] === act[a] && b < a)) c++;
      }
      const u = h[c];
      if (act[v] > act[u] || (act[v] === act[u] && v < u)) break;
      h[i] = u; pos[u] = i; i = c;
    }
    h[i] = v; pos[v] = i;
  }
  heapInsert(v) { if (this.hpos[v] >= 0) return; this.heap[this.hn] = v; this.hpos[v] = this.hn; this.hn++; this.heapUp(this.hn - 1); }
  heapPop() {
    const h = this.heap, v = h[0];
    this.hpos[v] = -1;
    this.hn--;
    if (this.hn > 0) { h[0] = h[this.hn]; this.hpos[h[0]] = 0; this.heapDown(0); }
    return v;
  }
  bump(v) {
    if ((this.act[v] += this.inc) > 1e100) {
      for (let i = 0; i < this.n; i++) this.act[i] *= 1e-100;
      this.inc *= 1e-100;
    }
    if (this.hpos[v] >= 0) this.heapUp(this.hpos[v]);
  }
  cancelUntil(lvl) {
    if (this.lim.length <= lvl) return;
    const stop = this.lim[lvl];
    for (let i = this.tl - 1; i >= stop; i--) {
      const l = this.trail[i], v = l >> 1;
      this.assign[v] = 0;
      this.reason[v] = -1;
      this.phase[v] = l & 1 ? 0 : 1;
      if (v < this.nDec) this.heapInsert(v);
    }
    this.tl = stop; this.qhead = stop;
    this.lim.length = lvl;
  }
  analyze(confl) {
    const seen = this.seen, level = this.level, reason = this.reason, trail = this.trail, ar = this.ar;
    const dl = this.lim.length;
    const learnt = [0];
    const toClear = [];
    let pathC = 0, p = -1, idx = this.tl - 1;
    do {
      const sz = ar[confl], c0 = confl + 3;
      for (let k = 0; k < sz; k++) {
        const q = ar[c0 + k], v = q >> 1;
        if (p !== -1 && v === p >> 1) continue;
        if (!seen[v] && level[v] > 0) {
          seen[v] = 1; toClear.push(v);
          this.bump(v);
          if (level[v] >= dl) pathC++; else learnt.push(q);
        }
      }
      while (!seen[trail[idx] >> 1]) idx--;
      p = trail[idx--];
      confl = reason[p >> 1];
      seen[p >> 1] = 0;
      pathC--;
    } while (pathC > 0);
    learnt[0] = p ^ 1;
    let j = 1;
    if (OPT.rmin !== 0) {
      let abs = 0;
      for (let i = 1; i < learnt.length; i++) abs |= 1 << (level[learnt[i] >> 1] & 31);
      const stack = [];
      for (let i = 1; i < learnt.length; i++) {
        const v0 = learnt[i] >> 1;
        if (reason[v0] === -1) { learnt[j++] = learnt[i]; continue; }
        // litRedundant
        stack.length = 0; stack.push(v0);
        const top = toClear.length;
        let red = true;
        while (stack.length && red) {
          const v = stack.pop();
          const r = reason[v], sz = ar[r], c0 = r + 3;
          for (let k = 0; k < sz; k++) {
            const u = ar[c0 + k] >> 1;
            if (u === v || seen[u] || level[u] === 0) continue;
            if (reason[u] !== -1 && (abs & (1 << (level[u] & 31))) !== 0) { seen[u] = 1; stack.push(u); toClear.push(u); }
            else { red = false; break; }
          }
        }
        if (!red) { for (let t = toClear.length - 1; t >= top; t--) seen[toClear[t]] = 0; toClear.length = top; learnt[j++] = learnt[i]; }
      }
    } else
    for (let i = 1; i < learnt.length; i++) {
      const v = learnt[i] >> 1;
      const r = reason[v];
      if (r === -1) { learnt[j++] = learnt[i]; continue; }
      const sz = ar[r], c0 = r + 3;
      let keep = false;
      for (let k = 0; k < sz; k++) {
        const u = ar[c0 + k] >> 1;
        if (u === v) continue;
        if (!seen[u] && level[u] > 0) { keep = true; break; }
      }
      if (keep) learnt[j++] = learnt[i];
    }
    learnt.length = j;
    for (const v of toClear) seen[v] = 0;
    let bt = 0;
    if (learnt.length > 1) {
      let mi = 1;
      for (let i = 2; i < learnt.length; i++) if (level[learnt[i] >> 1] > level[learnt[mi] >> 1]) mi = i;
      const t = learnt[1]; learnt[1] = learnt[mi]; learnt[mi] = t;
      bt = level[learnt[1] >> 1];
    }
    let lbd = 0;
    const stamp = this.lbdStamp ?? (this.lbdStamp = new Int32Array(this.n + 1));
    this.lbdT = (this.lbdT ?? 0) + 1;
    for (const l of learnt) { const lv = level[l >> 1]; if (stamp[lv] !== this.lbdT) { stamp[lv] = this.lbdT; lbd++; } }
    return { learnt, bt, lbd };
  }
  reduce() {
    const ar = this.ar;
    const ids = this.learnts.filter((c) => !(ar[c + 1] & 2));
    ids.sort((a, b) => ar[b + 2] - ar[a + 2] || a - b);
    const half = ids.length >> 1;
    const keep = [];
    for (let i = 0; i < ids.length; i++) {
      const c = ids[i];
      const locked = this.reason[ar[c + 3] >> 1] === c || this.reason[ar[c + 4] >> 1] === c;
      if (i < half && ar[c + 2] > 2 && ar[c] > 2 && !locked) ar[c + 1] |= 2;
      else keep.push(c);
    }
    this.learnts = keep;
  }
  solve(budget) {
    if (this.unsat) return false;
    const stopAt = this.work + budget;
    const luby = (x) => { let size = 1, seq = 0; while (size < x + 1) { seq++; size = 2 * size + 1; } while (size - 1 !== x) { size = (size - 1) >> 1; seq--; x = x % size; } return 1 << seq; };
    if (this.restartAt === undefined) { this.conflicts = 0; this.restarts = 0; this.nextReduce = 2000; this.reduces = 0; this.sinceRestart = 0; this.restartAt = 100; this.fastE = 0; this.slowE = 0; this.decay = OPT.decay0 ?? 0.95; this.bestTl = 0; this.target = new Int8Array(this.n).fill(2); }
    for (;;) {
      const confl = this.propagate();
      if (confl !== -1) {
        this.conflicts++; this.sinceRestart++;
        if (this.lim.length === 0) return false;
        const { learnt, bt, lbd } = this.analyze(confl);
        this.cancelUntil(bt);
        if (learnt.length === 1) this.enqueue(learnt[0], -1);
        else {
          const c = this.alloc(learnt, true, lbd);
          if (learnt.length > 2) this.learnts.push(c);
          this.attach(c);
          this.enqueue(learnt[0], c);
        }
        this.fastE += (lbd - this.fastE) / 32; this.slowE += (lbd - this.slowE) / 4096;
        this.decay = Math.min(OPT.decayMax ?? 0.95, this.decay + (this.conflicts % 5000 === 0 ? 0.01 : 0));
        this.inc /= this.decay;
        if (this.conflicts >= this.nextReduce) { this.reduces++; this.nextReduce = this.conflicts + 2000 + 300 * this.reduces; this.reduce(); }
        continue;
      }
      if (this.work > stopAt) return null;
      if (OPT.glu ? (this.sinceRestart >= 50 && this.fastE * (OPT.K ?? 0.8) > this.slowE) : this.sinceRestart >= this.restartAt) {
        this.restarts++; this.sinceRestart = 0; this.restartAt = 100 * luby(this.restarts);
        this.cancelUntil(0);
        if (OPT.tgt && this.restarts % (OPT.tgtR ?? 20) === 0) this.bestTl = 0;
        continue;
      }
      if (OPT.tgt && this.tl > this.bestTl) {
        this.bestTl = this.tl;
        for (let i = 0; i < this.tl; i++) { const l = this.trail[i]; this.target[l >> 1] = l & 1 ? 0 : 1; }
      }
      let v = -1;
      while (this.hn > 0) { const u = this.heapPop(); if (this.assign[u] === 0) { v = u; break; } }
      if (v < 0) { for (let u = this.nDec; u < this.n; u++) if (this.assign[u] === 0) { v = u; break; } }
      if (v < 0) return true;
      this.lim.push(this.tl);
      this.enqueue(2 * v + ((OPT.tgt && this.target[v] !== 2 ? this.target[v] : this.phase[v]) ? 0 : 1), -1);
    }
  }
}

// ---------------------------------------------------------------- line marginals
const MAXL = 128, MAXK = 70;
const F = new Float64Array((MAXK + 1) * (MAXL + 2));
const B = new Float64Array((MAXK + 1) * (MAXL + 2));
const eB = new Int32Array(MAXL + 2), fB = new Int32Array(MAXL + 2);
const cov = new Float64Array(MAXL + 2);
const emp = new Float64Array(MAXL + 2);
function lineProb(line, L, clue, prob) {
  const k = clue.length;
  eB[0] = 0; fB[0] = 0;
  for (let i = 0; i < L; i++) { eB[i + 1] = eB[i] + (line[i] === 2 ? 1 : 0); fB[i + 1] = fB[i] + (line[i] === 1 ? 1 : 0); }
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) F[i] = fB[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, pb = (j - 1) * W1;
    F[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== 1 ? F[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && eB[i] - eB[s] === 0) {
        if (j === 1) v += F[s];
        else if (s >= 1 && line[s - 1] !== 1) v += F[pb + s - 1];
      }
      F[base + i] = v;
    }
  }
  const total = F[k * W1 + L];
  if (!(total > 0)) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) B[k * W2 + i] = fB[L] - fB[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, nb = (j + 1) * W2;
    B[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== 1 ? B[base + i + 1] : 0;
      const e = i + len;
      if (e <= L && eB[e] - eB[i] === 0) {
        if (j === k - 1) v += B[nb + e];
        else if (e < L && line[e] !== 1) v += B[nb + e + 1];
      }
      B[base + i] = v;
    }
  }
  for (let i = 0; i <= L; i++) cov[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      if (eB[e] - eB[s] !== 0) continue;
      let left;
      if (j === 0) left = F[s]; else left = s >= 1 && line[s - 1] !== 1 ? F[j * W1 + s - 1] : 0;
      if (left === 0) continue;
      let right;
      if (j === k - 1) right = B[k * W2 + e]; else right = e < L && line[e] !== 1 ? B[(j + 1) * W2 + e + 1] : 0;
      if (right === 0) continue;
      const w = left * right;
      cov[s] += w; cov[e] -= w;
    }
  }
  let run = 0;
  const inv = 1 / total;
  for (let c = 0; c < L; c++) {
    run += cov[c];
    let p = run * inv;
    if (line[c] === 1) p = 1; else if (line[c] === 2) p = 0;
    else { if (p < 1e-12) p = 0; else if (p > 1 - 1e-12) p = 1; }
    prob[c] = p;
  }
  return true;
}


// ---------------------------------------------------------------- encoding
function encode(P) {
  const { W, H, rows, cols } = P;
  const S = new Solver();
  for (let i = 0; i < W * H; i++) S.newVar();
  S.nCells = W * H;
  const T = -1, F = -2; // constant literals
  const add = (lits) => {
    const out = [];
    for (const l of lits) { if (l === T) return; if (l === F) continue; out.push(l); }
    S.addClause(out);
  };
  const not = (l) => (l === T ? F : l === F ? T : l ^ 1);
  // Order encoding: B(j, s) = "block j starts at or before s".
  const line = (cells, clue) => {
    const L = cells.length, k = clue.length;
    const lo = [], hi = new Array(k);
    let p = 0;
    for (const b of clue) { lo.push(p); p += b + 1; }
    p = L;
    for (let j = k - 1; j >= 0; j--) { p -= clue[j]; hi[j] = p; p -= 1; }
    const base = [];
    for (let j = 0; j < k; j++) { base.push(S.n); for (let s = lo[j]; s < hi[j]; s++) S.newVar(); }
    const B = (j, s) => {
      if (j < 0) return T;
      if (j >= k) return F;
      if (s < lo[j]) return F;
      if (s >= hi[j]) return T;
      return 2 * (base[j] + s - lo[j]);
    };
    const x = (c) => 2 * cells[c];
    for (let j = 0; j < k; j++) {
      for (let s = lo[j]; s < hi[j]; s++) add([not(B(j, s)), B(j, s + 1)]);
      if (j + 1 < k) for (let t = lo[j + 1]; t < hi[j + 1]; t++) add([not(B(j + 1, t)), B(j, t - clue[j] - 1)]);
      for (let c = lo[j]; c < hi[j] + clue[j]; c++) add([not(B(j, c)), B(j, c - clue[j]), x(c)]);
    }
    for (let j = -1; j < k; j++) {
      for (let c = 0; c < L; c++) {
        const ended = j < 0 ? T : B(j, c - clue[j]);
        add([not(ended), B(j + 1, c), x(c) ^ 1]);
      }
    }
  };
  for (let y = 0; y < H; y++) line(Array.from({ length: W }, (_, x) => y * W + x), rows[y]);
  for (let x = 0; x < W; x++) line(Array.from({ length: H }, (_, y) => y * W + x), cols[x]);
  S.init();
  if (OPT.mphase || OPT.mact) {
    const pr = new Float64Array(W), pc = new Float64Array(H);
    const pR = new Float64Array(W * H);
    for (let y = 0; y < H; y++) { lineProb(new Int8Array(W), W, rows[y], pr); for (let x = 0; x < W; x++) pR[y * W + x] = pr[x]; }
    for (let x = 0; x < W; x++) {
      lineProb(new Int8Array(H), H, cols[x], pc);
      for (let y = 0; y < H; y++) {
        const i = y * W + x, a = pR[i], b = pc[y];
        const f = a * b, e = (1 - a) * (1 - b), p = f + e > 0 ? f / (f + e) : 0.5;
        if (OPT.mphase) S.phase[i] = p > 0.5 ? 1 : 0;
        if (OPT.mact) { S.act[i] = Math.abs(p - 0.5) * OPT.mact; if (S.hpos[i] >= 0) S.heapUp(S.hpos[i]); }
      }
    }
  }
  return S;
}

function clueOf(get, n) {
  const out = []; let r = 0;
  for (let i = 0; i < n; i++) { if (get(i)) r++; else if (r) { out.push(r); r = 0; } }
  if (r) out.push(r);
  return out;
}
function verify(P, g) {
  const { W, H, rows, cols } = P;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(clueOf((i) => g[y * W + i], W), rows[y])) return false;
  for (let x = 0; x < W; x++) if (!same(clueOf((i) => g[i * W + x], H), cols[x])) return false;
  return true;
}

// ---------------------------------------------------------------- main
const ids = [];
for (let k = 1; k <= 10; k++) ids.push('i' + String(k).padStart(3, '0'));
const jobs = [];
for (const id of ids) {
  const f = join(INPUT, id, 'puzzle.txt');
  if (!existsSync(f)) continue;
  const P = parse(readFileSync(f, 'utf8'));
  jobs.push({ id, P, grid: new Uint8Array(P.W * P.H), done: false, S: null });
}
const write = (j) => {
  const { W, H } = j.P;
  let s = '';
  for (let y = 0; y < H; y++) { for (let x = 0; x < W; x++) s += j.grid[y * W + x] ? '#' : '.'; s += '\n'; }
  mkdirSync(join(OUTPUT, j.id), { recursive: true });
  writeFileSync(join(OUTPUT, j.id, 'solution.txt'), s);
};
for (const j of jobs) write(j); // a well-formed answer for every instance first

// Round-robin: every unsolved puzzle gets a slice, slices double each round, until the work runs out.
let spent = 0;
let slice = 4e6;
const log = () => {};
while (spent < TOTAL_WORK) {
  const open = jobs.filter((j) => !j.done);
  if (open.length === 0) break;
  for (const j of open) {
    if (spent >= TOTAL_WORK) break;
    if (!j.S) { j.S = encode(j.P); }
    const before = j.S.work;
    const r = j.S.solve(Math.min(slice, TOTAL_WORK - spent));
    spent += j.S.work - before;
    if (r === true) {
      const n = j.P.W * j.P.H;
      for (let i = 0; i < n; i++) j.grid[i] = j.S.assign[i] === 1 ? 1 : 0;
      if (verify(j.P, j.grid)) { j.done = true; write(j); }
      else j.grid.fill(0);
      j.S = null;
      if (!j.done) j.done = true; // never retried; keeps the answer well-formed
    } else if (r === false) { j.done = true; j.S = null; }
    log(j.id, r, 'work', j.S ? j.S.work : '-', 'confl', j.S ? j.S.conflicts : '-', 'spent', spent);
  }
  slice *= 2;
}

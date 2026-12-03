// Nonogram solver: each puzzle encoded to SAT (cell variables + block-start variables) and solved by a
// small CDCL solver (two watched literals, binary implication lists, VSIDS, 1-UIP learning with minimisation,
// Luby restarts, phase saving, LBD-based clause deletion). Work is counted in propagation steps, never the clock,
// so two runs write the same bytes.
import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const OPT = { glu: 1, decay0: 0.8, tier: 1 }; // glucose restarts, VSIDS decay 0.80 -> 0.95, three-tier learnt clause database
const TOTAL_WORK = 2.9e8; // propagation steps for the whole set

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
    this.val = new Int8Array(2 * n);
    this.level = new Int32Array(n);
    this.reason = new Int32Array(n).fill(-1);
    this.trail = new Int32Array(n); this.tl = 0; this.qhead = 0;
    this.lim = [];
    this.act = new Float64Array(n); this.inc = 1;
    this.phase = new Int8Array(n).fill(OPT.ph1 ? 1 : 0);
    this.seen = new Uint8Array(n);
    this.heap = new Int32Array(n); this.hpos = new Int32Array(n).fill(-1); this.hn = 0;
    this.watches = new Array(N2); this.bins = new Array(N2); this.wl = new Int32Array(N2);
    for (let i = 0; i < N2; i++) { this.watches[i] = new Int32Array(4); this.bins[i] = []; }
    this.nDec = OPT.cells ? this.nCells : n;
    for (let v = 0; v < this.nDec; v++) this.heapInsert(v);
    // original binary and ternary clauses live in static CSR lists, the rest in watch lists
    const bc = new Int32Array(N2 + 1), tc = new Int32Array(N2 + 1);
    const refs = [];
    for (const lits of this.pending) {
      const c = this.alloc(lits, false, 0);
      refs.push(c);
      if (lits.length === 2) { bc[lits[0]] += 2; bc[lits[1]] += 2; }
      else if (lits.length === 3 && OPT.ter !== 0) { tc[lits[0]] += 3; tc[lits[1]] += 3; tc[lits[2]] += 3; }
      else this.attach(c);
    }
    const bs = new Int32Array(N2 + 1), ts = new Int32Array(N2 + 1);
    for (let i = 0; i < N2; i++) { bs[i + 1] = bs[i] + bc[i]; ts[i + 1] = ts[i] + tc[i]; }
    const bd = new Int32Array(bs[N2]), td = new Int32Array(ts[N2]);
    const bp = bs.slice(0, N2), tp = ts.slice(0, N2);
    const ar = this.ar;
    for (const c of refs) {
      const sz = ar[c];
      if (sz === 2) { const a = ar[c + 3], b = ar[c + 4]; bd[bp[a]++] = b; bd[bp[a]++] = c; bd[bp[b]++] = a; bd[bp[b]++] = c; }
      else if (sz === 3 && OPT.ter !== 0) {
        const a = ar[c + 3], b = ar[c + 4], d = ar[c + 5];
        td[tp[a]++] = b; td[tp[a]++] = d; td[tp[a]++] = c;
        td[tp[b]++] = a; td[tp[b]++] = d; td[tp[b]++] = c;
        td[tp[d]++] = a; td[tp[d]++] = b; td[tp[d]++] = c;
      }
    }
    this.bs = bs; this.bd = bd; this.ts = ts; this.td = td;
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
    else { this.wpush(a, c, b); this.wpush(b, c, a); }
  }
  wpush(l, c, b) {
    let w = this.watches[l]; const n = this.wl[l];
    if (n + 2 > w.length) { const x = new Int32Array(w.length * 2); x.set(w); this.watches[l] = w = x; }
    w[n] = c; w[n + 1] = b; this.wl[l] = n + 2;
  }
  lv(l) { const a = this.assign[l >> 1]; return l & 1 ? -a : a; }
  enqueue(l, r) {
    const v = l >> 1;
    this.assign[v] = l & 1 ? -1 : 1;
    this.val[l] = 1; this.val[l ^ 1] = -1;
    this.level[v] = this.lim.length;
    this.reason[v] = r;
    this.trail[this.tl++] = l;
  }
  propagate() {
    const val = this.val, assign = this.assign, level = this.level, reason = this.reason, trail = this.trail, watches = this.watches, bins = this.bins;
    const bs = this.bs, bd = this.bd, ts = this.ts, td = this.td, wl = this.wl;
    const ar = this.ar;
    const dl = this.lim.length;
    let tl = this.tl, qhead = this.qhead, work = 0, confl = -1;
    outer: while (qhead < tl) {
      const p = trail[qhead++];
      const f = p ^ 1;
      work += 1 + ((bs[f + 1] - bs[f] + bins[f].length) >> 3);
      for (let i = bs[f], e = bs[f + 1]; i < e; i += 2) {
        const q = bd[i];
        const vq = val[q];
        if (vq === 0) { const v = q >> 1; val[q] = 1; val[q ^ 1] = -1; assign[v] = q & 1 ? -1 : 1; level[v] = dl; reason[v] = bd[i + 1]; trail[tl++] = q; continue; }
        if (vq === -1) { confl = bd[i + 1]; break outer; }
      }
      const bl = bins[f];
      for (let i = 0; i < bl.length; i += 2) {
        const q = bl[i];
        const vq = val[q];
        if (vq === 0) { const v = q >> 1; val[q] = 1; val[q ^ 1] = -1; assign[v] = q & 1 ? -1 : 1; level[v] = dl; reason[v] = bl[i + 1]; trail[tl++] = q; continue; }
        if (vq === -1) { confl = bl[i + 1]; break outer; }
      }
      {
        const e = ts[f + 1];
        for (let i = ts[f]; i < e; i += 3) {
          const qa = td[i];
          const va = val[qa];
          if (va === 1) continue;
          const qb = td[i + 1];
          const vb = val[qb];
          if (vb === 1) continue;
          if (va === -1) {
            if (vb === -1) { confl = td[i + 2]; break outer; }
            val[qb] = 1; val[qb ^ 1] = -1; const v = qb >> 1; assign[v] = qb & 1 ? -1 : 1; level[v] = dl; reason[v] = td[i + 2]; trail[tl++] = qb;
          } else if (vb === -1) {
            val[qa] = 1; val[qa ^ 1] = -1; const v = qa >> 1; assign[v] = qa & 1 ? -1 : 1; level[v] = dl; reason[v] = td[i + 2]; trail[tl++] = qa;
          }
        }
      }
      const ws = watches[f];
      let i = 0, j = 0;
      const n = wl[f];
      while (i < n) {
        const cr = ws[i], blk = ws[i + 1];
        i += 2;
        if (val[blk] === 1) { ws[j++] = cr; ws[j++] = blk; continue; }
        const fl = ar[cr + 1];
        if (fl & 10) { if (fl & 2) continue; ws[j++] = cr; ws[j++] = blk; continue; }
        const c0 = cr + 3;
        if (ar[c0] === f) { ar[c0] = ar[c0 + 1]; ar[c0 + 1] = f; }
        const first = ar[c0];
        const vf = val[first];
        if (first !== blk && vf === 1) { ws[j++] = cr; ws[j++] = first; continue; }
        const end = c0 + ar[cr];
        let found = false;
        let k = c0 + 2;
        for (; k < end; k++) {
          const q = ar[k];
          if (val[q] !== -1) {
            ar[c0 + 1] = q; ar[k] = f;
            let w = watches[q]; const m = wl[q];
            if (m + 2 > w.length) { const x = new Int32Array(w.length * 2); x.set(w); watches[q] = w = x; }
            w[m] = cr; w[m + 1] = first; wl[q] = m + 2;
            found = true; break;
          }
        }
        work += (k - c0) >> 4;
        if (found) continue;
        ws[j++] = cr; ws[j++] = first;
        if (vf === 0) { val[first] = 1; val[first ^ 1] = -1; const v = first >> 1; assign[v] = first & 1 ? -1 : 1; level[v] = dl; reason[v] = cr; trail[tl++] = first; }
        else {
          confl = cr;
          while (i < n) ws[j++] = ws[i++];
          wl[f] = j;
          break outer;
        }
      }
      wl[f] = j;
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
      this.assign[v] = 0; this.val[l] = 0; this.val[l ^ 1] = 0;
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
    let pathC = 0, p = -1, idx = this.tl - 1, aw = 0;
    do {
      if (ar[confl + 1] & 1) {
        ar[confl + 1] |= 4;
        if (OPT.dlbd && ar[confl + 2] > 2) {
          const stamp = this.lbdStamp ?? (this.lbdStamp = new Int32Array(this.n + 1));
          const T = (this.lbdT = (this.lbdT ?? 0) + 1);
          let nl = 0; const sz0 = ar[confl];
          for (let k = 0; k < sz0; k++) { const lv = level[ar[confl + 3 + k] >> 1]; if (stamp[lv] !== T) { stamp[lv] = T; nl++; } }
          if (nl + 1 < ar[confl + 2]) ar[confl + 2] = nl;
        }
      }
      const sz = ar[confl], c0 = confl + 3;
      aw += 2 + (sz >> 1);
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
    this.work += 2 * aw + 2 * toClear.length;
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
    if (OPT.tier) return this.reduceTier();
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
  reduceTier() {
    const ar = this.ar, keep = [], local = [];
    const T2 = OPT.tier2 ?? 6;
    for (const c of this.learnts) {
      if (ar[c + 1] & 2) continue;
      const lbd = ar[c + 2];
      if (lbd <= 2) { keep.push(c); continue; }
      if (lbd <= T2 && (ar[c + 1] & 4)) { ar[c + 1] &= ~4; keep.push(c); continue; }
      local.push(c);
    }
    local.sort((a, b) => (ar[a + 1] & 4) - (ar[b + 1] & 4) || ar[b + 2] - ar[a + 2] || a - b);
    const cut = local.length >> 1;
    for (let i = 0; i < local.length; i++) {
      const c = local[i];
      const locked = this.reason[ar[c + 3] >> 1] === c || this.reason[ar[c + 4] >> 1] === c;
      if (i < cut && !locked) ar[c + 1] |= 2;
      else { ar[c + 1] &= ~4; keep.push(c); }
    }
    this.learnts = keep;
  }
  // failed-literal probing at level 0 over cell variables; also units implied by both phases
  probe(maxRounds) {
    if (this.unsat || this.lim.length) return 0;
    let found = 0;
    const mark = new Int32Array(2 * this.n); let stamp = 0;
    for (let round = 0; round < maxRounds; round++) {
      let changed = 0;
      for (let v = 0; v < this.nCells; v++) {
        if (this.assign[v] !== 0) continue;
        const units = [];
        this.lim.push(this.tl); const base = this.tl;
        this.enqueue(2 * v, -1);
        let c = this.propagate();
        stamp++;
        if (c === -1) for (let i = base + 1; i < this.tl; i++) mark[this.trail[i]] = stamp;
        this.cancelUntil(0);
        if (c !== -1) units.push(2 * v + 1);
        else {
          this.lim.push(this.tl);
          this.enqueue(2 * v + 1, -1);
          const c2 = this.propagate();
          if (c2 !== -1) units.push(2 * v);
          else for (let i = base + 1; i < this.tl; i++) if (mark[this.trail[i]] === stamp) units.push(this.trail[i]);
          this.cancelUntil(0);
        }
        for (const u of units) {
          if (this.lv(u) === 1) continue;
          if (this.lv(u) === -1) { this.unsat = true; return found; }
          this.enqueue(u, -1); found++; changed++;
          if (this.propagate() !== -1) { this.unsat = true; return found; }
        }
      }
      if (!changed) break;
    }
    return found;
  }
  vivify(maxWork) {
    if (this.lim.length) return;
    const ar = this.ar, stop = this.work + maxWork;
    const cand = this.learnts.filter((c) => !(ar[c + 1] & 18) && ar[c + 2] <= (OPT.vivT ?? 6));
    cand.sort((a, b) => ar[a + 2] - ar[b + 2] || b - a);
    const keep = new Set(), add = [];
    for (const c of cand) {
      if (this.work > stop) break;
      if (ar[c + 1] & 2) continue;
      ar[c + 1] |= 16 | 8;
      const sz = ar[c], lits = [];
      for (let k = 0; k < sz; k++) lits.push(ar[c + 3 + k]);
      let sat = false;
      for (const l of lits) if (this.val[l] === 1 && this.level[l >> 1] === 0) sat = true;
      if (sat) { ar[c + 1] = (ar[c + 1] & ~8) | 2; continue; }
      const nw = [];
      let shorten = false;
      for (const l of lits) {
        const v = this.val[l];
        if (v === 1) { nw.push(l); shorten = nw.length < sz; break; }
        if (v === -1) { if (this.level[l >> 1] > 0) shorten = true; continue; }
        nw.push(l);
        this.lim.push(this.tl);
        this.enqueue(l ^ 1, -1);
        if (this.propagate() !== -1) { shorten = nw.length < sz; break; }
      }
      this.cancelUntil(0);
      ar[c + 1] &= ~8;
      if (!shorten) {
        // drop literals false at level 0 only matter little; keep clause
        continue;
      }
      ar[c + 1] |= 2;
      this.vivShort = (this.vivShort ?? 0) + 1;
      if (nw.length === 0) { this.unsat = true; return; }
      if (nw.length === 1) {
        if (this.val[nw[0]] === 0) { this.enqueue(nw[0], -1); if (this.propagate() !== -1) { this.unsat = true; return; } }
        continue;
      }
      // put non-false literals first for watching
      nw.sort((a, b) => (this.val[a] === -1) - (this.val[b] === -1));
      const nc = this.alloc(nw, true, Math.min(ar[c + 2], nw.length - 1));
      ar[nc + 1] |= 16;
      if (nw.length > 2) add.push(nc);
      if (nw.length === 2) { this.bins[nw[0]].push(nw[1], nc); this.bins[nw[1]].push(nw[0], nc); }
      else this.attach(nc);
      if (this.val[nw[1]] === -1 && this.val[nw[0]] === 0) { this.enqueue(nw[0], nc); if (this.propagate() !== -1) { this.unsat = true; return; } }
    }
    for (const c of add) this.learnts.push(c);
  }
  solve(budget) {
    if (this.unsat) return false;
    const stopAt = this.work + budget;
    const luby = (x) => { let size = 1, seq = 0; while (size < x + 1) { seq++; size = 2 * size + 1; } while (size - 1 !== x) { size = (size - 1) >> 1; seq--; x = x % size; } return 1 << seq; };
    if (this.restartAt === undefined) { this.conflicts = 0; this.restarts = 0; this.nextReduce = OPT.r0 ?? 2000; this.reduces = 0; this.sinceRestart = 0; this.restartAt = 100; this.fastE = 0; this.slowE = 0; this.decay = OPT.decay0 ?? 0.95; this.bestTl = 0; this.target = new Int8Array(this.n).fill(2); this.stable = false; this.modeLen = OPT.modeLen ?? 3000; this.modeEnd = OPT.modes ? this.modeLen : Infinity; this.sRestarts = 0; }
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
        this.inc /= this.stable ? (OPT.sDecay ?? 0.95) : this.decay;
        if (this.conflicts >= this.nextReduce) { this.vivPending = true; this.reduces++; this.nextReduce = this.conflicts + (OPT.r0 ?? 2000) + (OPT.r1 ?? 300) * this.reduces; this.reduce(); }
        continue;
      }
      if (this.work > stopAt) return null;
      if (this.conflicts >= this.modeEnd) {
        this.stable = !this.stable;
        if (!this.stable) this.modeLen = Math.floor(this.modeLen * (OPT.modeGrow ?? 1.5));
        this.modeEnd = this.conflicts + this.modeLen;
        this.sinceRestart = 0; this.sRestarts = 0; this.bestTl = 0;
        this.cancelUntil(0);
        continue;
      }
      if (this.stable) {
        if (this.sinceRestart >= (OPT.sBase ?? 512) * luby(this.sRestarts)) {
          this.sRestarts++; this.sinceRestart = 0;
          this.cancelUntil(0);
          continue;
        }
      } else if (OPT.glu ? (this.sinceRestart >= 50 && this.fastE * (OPT.K ?? 0.8) > this.slowE) : this.sinceRestart >= this.restartAt) {
        this.restarts++; this.sinceRestart = 0; this.restartAt = 100 * luby(this.restarts);
        this.cancelUntil(0);
        if (OPT.viv && this.vivPending) { this.vivPending = false; this.vivify(OPT.viv); if (this.unsat) return false; }
        if (OPT.tgt && this.restarts % (OPT.tgtR ?? 20) === 0) this.bestTl = 0;
        continue;
      }
      const useT = OPT.tgt || (this.stable && OPT.stgt !== 0);
      if (useT && this.tl > this.bestTl) {
        this.bestTl = this.tl;
        for (let i = 0; i < this.tl; i++) { const l = this.trail[i]; this.target[l >> 1] = l & 1 ? 0 : 1; }
      }
      let v = -1;
      while (this.hn > 0) { const u = this.heapPop(); if (this.assign[u] === 0) { v = u; break; } }
      if (v < 0) { for (let u = this.nDec; u < this.n; u++) if (this.assign[u] === 0) { v = u; break; } }
      if (v < 0) return true;
      this.lim.push(this.tl);
      this.enqueue(2 * v + ((useT && this.target[v] !== 2 ? this.target[v] : this.phase[v]) ? 0 : 1), -1);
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
function encodeReg(P) {
  const { W, H, rows, cols } = P;
  const S = new Solver();
  for (let i = 0; i < W * H; i++) S.newVar();
  S.nCells = W * H;
  const line = (cells, clue) => {
    const L = cells.length, k = clue.length;
    if (k === 0) { for (const c of cells) S.addClause([2 * c + 1]); return; }
    // states: 0 = G0; then per block: F states, then G_j
    const isF = [false];
    for (const b of clue) { for (let t = 0; t < b; t++) isF.push(true); isF.push(false); }
    const T = isF.length; // accept: T-2 (last F) and T-1 (G_k)
    const lo = (q) => q, hi = (q) => (q === T - 1 ? L : L - (T - 2 - q));
    // var E[i][q] for i in 0..L
    const E = [];
    for (let i = 0; i <= L; i++) {
      const row = new Int32Array(T).fill(-1);
      for (let q = 0; q < T; q++) if (i >= lo(q) && i <= hi(q)) row[q] = S.newVar();
      E.push(row);
    }
    const e = (i, q) => (q < 0 || q >= T ? -1 : E[i][q]);
    S.addClause([2 * e(0, 0)]);
    for (let q = 0; q < T; q++) if (E[L][q] >= 0 && q < T - 2) S.addClause([2 * E[L][q] + 1]);
    for (let i = 0; i < L; i++) {
      const x = 2 * cells[i];
      const fl = [x + 1], gl = [x];
      for (let q = 0; q < T; q++) {
        const v = E[i + 1][q];
        if (v >= 0) {
          (isF[q] ? fl : gl).push(2 * v);
          // type of state after reading cell i fixes the cell
          S.addClause([2 * v + 1, isF[q] ? x : x + 1]);
          // backward support
          const preds = [];
          if (isF[q]) { if (e(i, q - 1) >= 0) preds.push(2 * e(i, q - 1)); }
          else { if (e(i, q) >= 0) preds.push(2 * e(i, q)); if (q > 0 && e(i, q - 1) >= 0) preds.push(2 * e(i, q - 1)); }
          S.addClause([2 * v + 1, ...preds]);
        }
        const u = E[i][q];
        if (u < 0) continue;
        // forward
        if (isF[q]) {
          const nxt = isF[q + 1];
          const t = e(i + 1, q + 1);
          if (nxt) { S.addClause(t >= 0 ? [2 * u + 1, 2 * t] : [2 * u + 1]); }
          else { S.addClause(t >= 0 ? [2 * u + 1, 2 * t] : [2 * u + 1]); }
        } else {
          const stay = e(i + 1, q), go = e(i + 1, q + 1);
          S.addClause(stay >= 0 ? [2 * u + 1, x, 2 * stay] : [2 * u + 1, x]);
          S.addClause(go >= 0 && isF[q + 1] ? [2 * u + 1, x + 1, 2 * go] : [2 * u + 1, x + 1]);
        }
      }
      S.addClause(fl); S.addClause(gl);
    }
  };
  for (let y = 0; y < H; y++) line(Array.from({ length: W }, (_, x) => y * W + x), rows[y]);
  for (let x = 0; x < W; x++) line(Array.from({ length: H }, (_, y) => y * W + x), cols[x]);
  S.init();
  return S;
}

function encode(P) {
  if (OPT.enc === 'reg') return encodeReg(P);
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
    if (OPT.enc === 'ord2') {
      const cov = Array.from({ length: L }, () => [x(0) ^ 1]);
      for (let c = 0; c < L; c++) cov[c] = [x(c) ^ 1];
      for (let j = 0; j < k; j++) for (let c = lo[j]; c < hi[j] + clue[j]; c++) {
        const y = 2 * S.newVar();
        add([y ^ 1, B(j, c)]); add([y ^ 1, not(B(j, c - clue[j]))]); add([not(B(j, c)), B(j, c - clue[j]), y]);
        add([y ^ 1, x(c)]);
        cov[c].push(y);
      }
      for (let c = 0; c < L; c++) add(cov[c]);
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

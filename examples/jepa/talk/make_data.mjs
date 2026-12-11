// The talk's recording (data/talk.rec) from a run's replay.bin and the
// lives and map the talk's converter took from talk.txt (talk-data.json):
//   node make_data.mjs replay.bin talk-data.json data/talk.rec
// The rules of pacenv.ent again, to find the action of each step (a
// blocked step's is not in replay.bin: the one with which the ghosts go
// as they were recorded), and each life's count of steps before it.
// ---------- the maze and the game's rules (examples/jepa/pacenv.ent) ----------
const MAZE = [
"############################","#............##............#","#.####.#####.##.#####.####.#","#o####.#####.##.#####.####o#","#.####.#####.##.#####.####.#",
"#..........................#","#.####.##.########.##.####.#","#.####.##.########.##.####.#","#......##....##....##......#","######.##### ## #####.######",
"     #.##### ## #####.#     ","     #.##          ##.#     ","     #.## ###--### ##.#     ","######.## #      # ##.######","      .   #      #   .      ",
"######.## #      # ##.######","     #.## ######## ##.#     ","     #.##          ##.#     ","     #.## ######## ##.#     ","######.## ######## ##.######",
"#............##............#","#.####.#####.##.#####.####.#","#.####.#####.##.#####.####.#","#o..##.......  .......##..o#","###.##.##.########.##.##.###",
"###.##.##.########.##.##.###","#......##....##....##......#","#.##########.##.##########.#","#.##########.##.##########.#","#..........................#","############################"];
const DX = [1, 0, -1, 0], DY = [0, 1, 0, -1];
const wrap = c => (c + 28) % 28;
const tileAt = (c, r) => (r < 0 || r > 30) ? '#' : MAZE[r][wrap(c)];
const isOpen = (c, r) => { const t = tileAt(c, r); return t !== '#' && t !== '-'; };
const isFree = (c, r, w) => isOpen(c + DX[w], r + DY[w]);
const far2 = (ax, ay, bx, by) => (ax - bx) * (ax - bx) + (ay - by) * (ay - by);
function allDots() { const s = new Set(); for (let r = 0; r < 31; r++) for (let c = 0; c < 28; c++) { const t = MAZE[r][c]; if (t === '.' || t === 'o') s.add(r * 28 + c); } return s; }
function newGame() {
  return { dots: allDots(), pac: { c: 13, r: 23, pc: 13, pr: 23, face: 2 }, scatter: true, left: 56, t: 0, over: '',
    ghosts: [0, 1, 2, 3].map(k => ({ kind: k, c: 13, r: 11, pc: 13, pr: 11, dir: 2, wait: k === 0 ? 0 : k * 32 - 24, out: k === 0 })) };
}
function ghostTarget(g, G, bc, br) {
  const p = G.pac, cc = (g.kind === 0 || g.kind === 2) ? 26 : 1, cr = (g.kind === 0 || g.kind === 1) ? 0 : 30;
  if (G.scatter) return [cc, cr];
  if (g.kind === 0) return [p.c, p.r];
  if (g.kind === 1) return [p.c + 4 * DX[p.face], p.r + 4 * DY[p.face]];
  if (g.kind === 2) return [2 * (p.c + 2 * DX[p.face]) - bc, 2 * (p.r + 2 * DY[p.face]) - br];
  return far2(g.c, g.r, p.c, p.r) > 64 ? [p.c, p.r] : [cc, cr];
}
function gameStep(G, action) {
  const p = G.pac; p.pc = p.c; p.pr = p.r;
  if (isFree(p.c, p.r, action)) { p.c = wrap(p.c + DX[action]); p.r += DY[action]; }
  p.face = action;
  G.dots.delete(p.r * 28 + p.c);
  const bc = G.ghosts[0].c, br = G.ghosts[0].r;
  G.left -= 1; if (G.left <= 0) { G.scatter = !G.scatter; G.left = G.scatter ? 56 : 160; }
  let caught = false;
  for (const g of G.ghosts) {
    g.pc = g.c; g.pr = g.r;
    if (!g.out) { g.wait -= 1; if (g.wait <= 0) g.out = true; continue; }
    const tunnel = g.r === 14 && (g.c < 6 || g.c > 21);
    const stands = tunnel ? G.t % 2 === 1 : G.t % 8 === 7;
    if (!stands) {
      const [tc, tr] = ghostTarget(g, G, bc, br);
      let best = 1e9, pick = (g.dir + 2) % 4;
      for (let k = 0; k < 4; k++) { const w = 3 - k, c = wrap(g.c + DX[w]), r = g.r + DY[w];
        if (w !== (g.dir + 2) % 4 && isOpen(c, r)) { const d = far2(c, r, tc, tr); if (d < best) { best = d; pick = w; } } }
      g.c = wrap(g.c + DX[pick]); g.r += DY[pick]; g.dir = pick;
    }
    if ((g.c === p.c && g.r === p.r) || (g.c === p.pc && g.r === p.pr && g.pc === p.c && g.pr === p.r)) caught = true;
  }
  G.t += 1;
  if (caught) G.over = 'caught'; else if (G.dots.size === 0) G.over = 'cleared';
}



import fs from "node:fs";
const [, , replay, json, out] = process.argv;
const d = fs.readFileSync(replay), n = Math.floor(d.length / 13), D = JSON.parse(fs.readFileSync(json));
const clone = g => ({ ...g, dots: new Set(g.dots), pac: { ...g.pac }, ghosts: g.ghosts.map(x => ({ ...x })) });
const same = (g, r) => g.pac.c === r[2] && g.pac.r === r[3] && g.ghosts.every((x, k) => x.out ? (x.c === r[5 + 2 * k] && x.r === r[6 + 2 * k]) : r[5 + 2 * k] === 255);
const lives = []; let cur = [];
for (let i = 0; i < n; i++) { const r = d.subarray(13 * i, 13 * i + 13); if (r[0] + 256 * r[1] === 0 && cur.length) { lives.push(cur); cur = []; } cur.push(r); }
lives.push(cur);
function actions(L, t0) { let Gs = [{ g: Object.assign(newGame(), { t: t0 }), a: -1, up: null }];
  for (let i = 0; i < L.length; i++) { const next = [];
    for (const S of Gs) for (let a = 0; a < 4; a++) { const t = clone(S.g); gameStep(t, a); if (same(t, L[i]) && !next.some(o => o.g.pac.face === t.pac.face)) next.push({ g: t, a, up: S }); }
    if (!next.length) throw new Error("no action gives step " + i); Gs = next; }
  const acts = []; for (let S = Gs[0]; S.up; S = S.up) acts.unshift(S.a); return acts; }
const o = [D.placeDims, D.pts.length];
for (const p of D.pts) o.push(p ? p[0] : -99, p ? p[1] : -99);
o.push(D.edges.length); for (const e of D.edges) o.push(e[0], e[1]);
o.push(D.walk.length, ...D.walk);
const keys = ["first", "clear"]; o.push(keys.length);
for (const k of keys) { const L = D.lives[k], R = lives[L.n - 1]; let t0 = 0; for (let i = 0; i < L.n - 1; i++) t0 += lives[i].length;
  const acts = actions(R, t0); o.push(L.n, t0, L.end === "cleared" ? 1 : 0, R.length);
  for (let i = 0; i < R.length; i++) { const s = L.steps[i + 1]; o.push(acts[i], ...s, L.place[i + 1], L.known[i + 1]); }
  console.log(k, "life", L.n, "steps", R.length, "before it", t0); }
fs.writeFileSync(out, o.join(" ") + "\n"); console.log(out, o.length, "numbers");

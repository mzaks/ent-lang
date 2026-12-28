// A small model of finding the nearest ten to a place (tools/pages/posters/
// find): the same points, looked at one by one, or through a grid, a Morton
// index or a k-d tree, the nearest cell first, until no other can have a
// nearer one. It counts at how many points each has to look.
const N = 400, K = 10, SIDE = 11
function points(bunched) {
  let s = 7
  const random = () => { s = (s * 1103515245 + 12345) % 2147483648; return s / 2147483648 }
  return Array.from({ length: N }, () => {
    if (!bunched || random() < 0.12) return [random(), random()]
    const a = random() * 2 * Math.PI, r = 0.13 * random() ** 1.6
    return [0.62 + r * Math.cos(a), 0.4 + r * Math.sin(a)]
  })
}
const around = them => ({ them, x0: Math.min(...them.map(p => p[0])), x1: Math.max(...them.map(p => p[0])), y0: Math.min(...them.map(p => p[1])), y1: Math.max(...them.map(p => p[1])) })
// The cells of an index: each with its points and its box.
function cells(all, kind) {
  if (kind === 'none') return [{ them: all, x0: 0, x1: 1, y0: 0, y1: 1 }]
  if (kind === 'grid') {
    const side = SIDE, out = []
    for (let i = 0; i < side * side; i++) out.push({ them: [], x0: i % side / side, x1: (i % side + 1) / side, y0: Math.floor(i / side) / side, y1: (Math.floor(i / side) + 1) / side })
    for (const p of all) out[Math.min(side - 1, Math.floor(p[1] * side)) * side + Math.min(side - 1, Math.floor(p[0] * side))].them.push(p)
    return out
  }
  const LEAF = 8, out = []
  if (kind === 'morton') {
    const split = (them, x, y, size) => {
      if (!them.length) return
      if (them.length <= LEAF || size < 1e-6) { out.push({ them, x0: x, x1: x + size, y0: y, y1: y + size }); return }
      const h = size / 2
      for (const [i, j] of [[0, 0], [1, 0], [0, 1], [1, 1]]) split(them.filter(p => (p[0] >= x + h) === !!i && (p[1] >= y + h) === !!j), x + i * h, y + j * h, h)
    }
    split(all, 0, 0, 1)
  } else {
    const split = them => {
      const box = around(them)
      if (them.length <= LEAF) { out.push(box); return }
      const side = box.x1 - box.x0 >= box.y1 - box.y0 ? 0 : 1, order = [...them].sort((a, b) => a[side] - b[side]), half = Math.floor(order.length / 2)
      split(order.slice(0, half)); split(order.slice(half))
    }
    split(all)
  }
  return out
}
function nearest(all, kind, x, y) {
  const made = cells(all, kind), off = (v, lo, hi) => Math.max(lo - v, 0, v - hi), far = p => Math.hypot(p[0] - x, p[1] - y)
  const cell = c => Math.hypot(off(x, c.x0, c.x1), off(y, c.y0, c.y1))
  const open = [], asked = []
  let found = []
  for (const c of made.filter(c => c.them.length).sort((a, b) => cell(a) - cell(b))) {
    if (found.length === K && cell(c) > far(found[K - 1])) break
    open.push(c)
    asked.push(...c.them)
    found = [...found, ...c.them].sort((a, b) => far(a) - far(b)).slice(0, K)
  }
  return { made, open, asked, found, reach: far(found[K - 1]) }
}
// The picture of it, `size` wide.
function draw(all, kind, x, y, size) {
  const r = nearest(all, kind, x, y), f = v => (v * size).toFixed(1), dot = size > 300 ? 1 : 0.72, asked = new Set(r.asked), found = new Set(r.found)
  const box = (c, fill) => `<rect x="${f(c.x0)}" y="${f(c.y0)}" width="${f(c.x1 - c.x0)}" height="${f(c.y1 - c.y0)}" fill="${fill}" stroke="#aab4b9" stroke-width="1"/>`
  return `<rect width="${size}" height="${size}" fill="#fff" stroke="#15191c" stroke-width="2"/>` +
    r.made.map(c => kind === 'none' ? '' : box(c, r.open.includes(c) ? '#e3f0f3' : 'none')).join('') +
    all.map(p => `<circle cx="${f(p[0])}" cy="${f(p[1])}" r="${((found.has(p) ? 3.4 : asked.has(p) ? 2.6 : 1.7) * dot).toFixed(1)}" fill="${found.has(p) ? '#0a6b86' : asked.has(p) ? '#d1431c' : '#aab4b9'}"/>`).join('') +
    `<circle cx="${f(x)}" cy="${f(y)}" r="${f(r.reach)}" fill="none" stroke="#15191c" stroke-width="2"/>`
}
if (typeof document !== 'undefined') {
  const $ = i => document.getElementById(i)
  let kind = 'none', x = 0.62, y = 0.4
  const show = () => {
    const all = points($('spread').value === 'bunched'), r = nearest(all, kind, x, y)
    $('map').innerHTML = draw(all, kind, x, y, 400)
    $('looked').textContent = `Looked at ${r.asked.length} of ${N}, found the nearest ${r.found.length}.`
    document.querySelectorAll('[data-kind]').forEach(b => b.setAttribute('aria-pressed', b.dataset.kind === kind))
  }
  document.querySelectorAll('[data-kind]').forEach(b => { b.onclick = () => { kind = b.dataset.kind; show() } })
  $('spread').onchange = show
  $('map').onclick = e => { const b = $('map').getBoundingClientRect(); x = (e.clientX - b.left) / b.width; y = (e.clientY - b.top) / b.height; show() }
  show()
}
if (typeof module !== 'undefined') module.exports = { points, nearest, draw, N }

// A small model of `ent test` for one rule (tools/pages/posters/break): a
// potion heals, right or with a mistake in it, and three tests look at it.
// The second makes up worlds, and a world that fails is made smaller.
const RULES = {
  right: { code: 'where h.hp > 0 { h.hp = min(h.hp + by, h.full) }', heal: (h, by) => h.hp > 0 ? Math.min(h.hp + by, h.full) : h.hp },
  full: { code: 'where h.hp > 0 { h.hp += by }', heal: (h, by) => h.hp > 0 ? h.hp + by : h.hp },
  dead: { code: 'where h.hp >= 0 { h.hp = min(h.hp + by, h.full) }', heal: (h, by) => h.hp >= 0 ? Math.min(h.hp + by, h.full) : h.hp },
  minus: { code: 'where h.hp > 0 { h.hp = min(h.hp - by, h.full) }', heal: (h, by) => h.hp > 0 ? Math.min(h.hp - by, h.full) : h.hp },
}
const fails = (rule, w) => w.men.some(h => RULES[rule].heal(h, w.by) > h.full)
// Trial 1 has the smallest numbers, 2 the largest, 3 zeros where there can
// be one, and all others are drawn.
function world(trial, seed = 42) {
  let s = (seed * 7919 + trial * 104729) >>> 0
  const draw = (lo, hi) => {
    if (trial === 1) return lo
    if (trial === 2) return hi
    s = (s + 0x6d2b79f5) >>> 0
    let t = Math.imul(s ^ s >>> 15, 1 | s)
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t
    const n = lo + ((t ^ t >>> 14) >>> 0) % (hi - lo + 1)
    return trial === 3 && lo <= 0 ? 0 : n
  }
  const count = draw(1, 8), by = draw(0, 50), men = []
  for (let i = 0; i < count; i++) { const full = draw(1, 100); men.push({ full, hp: draw(0, full) }) }
  return { by, men }
}
const copy = w => ({ by: w.by, men: w.men.map(h => ({ ...h })) })
// Every number in turn: first the smallest it may be, then by halves. What
// still fails is kept. All again until nothing gets smaller. Gives the
// worlds that were kept.
function smaller(rule, first) {
  let w = copy(first), tried = 0
  const kept = []
  const attempt = (what, set) => { const v = copy(w); set(v); tried++; if (!fails(rule, v)) return false; w = v; kept.push({ what, world: copy(v), tried }); return true }
  const shrink = (what, get, set, lo) => {
    if (get() <= lo || attempt(what, v => set(v, lo))) return
    for (let low = lo + 1; low < get();) { const mid = Math.floor((low + get()) / 2); if (!attempt(what, v => set(v, mid))) low = mid + 1 }
  }
  for (let before = -1; before !== kept.length;) {
    before = kept.length
    shrink('fewer fighters', () => w.men.length, (v, n) => { v.men.length = n }, 1)
    shrink('a smaller potion', () => w.by, (v, n) => { v.by = n }, 0)
    for (let i = 0; i < w.men.length; i++) {
      shrink('a smaller full', () => w.men[i].full, (v, n) => { v.men[i].full = n; v.men[i].hp = Math.min(v.men[i].hp, n) }, 1)
      shrink('less health', () => w.men[i].hp, (v, n) => { v.men[i].hp = n }, 0)
    }
  }
  return { kept, tried, world: w }
}
function tests(rule, seed) {
  const one = RULES[rule].heal, a = one({ hp: 50, full: 100 }, 20), b = one({ hp: 0, full: 100 }, 20)
  let trial = 1
  while (trial <= 100 && !fails(rule, world(trial, seed))) trial++
  return [a === 70 ? '' : `has ${a}, not 70`, trial > 100 ? '' : `world ${trial} of 100`, b === 0 ? '' : `has ${b}, not 0`]
}
if (typeof document !== 'undefined') {
  const $ = i => document.getElementById(i)
  let rule = 'full', trial = 2, w = null, path = null, at = 0
  const show = () => {
    document.querySelectorAll('[data-rule]').forEach(b => b.setAttribute('aria-pressed', b.dataset.rule === rule))
    $('rule').textContent = `for h: mut Health ${RULES[rule].code}`
    tests(rule).forEach((t, i) => { $('test' + i).textContent = t ? `fails: ${t}` : 'passes'; $('test' + i).className = t ? 'bad' : '' })
    $('less').disabled = $('other').disabled = !w || !path
    $('less').disabled ||= at >= path?.kept.length
    if (!w) { $('men').innerHTML = ''; $('told').textContent = 'None of the made-up worlds fails, so there is nothing to make smaller.'; return }
    const most = Math.max(...w.men.map(h => Math.max(h.full, RULES[rule].heal(h, w.by))))
    $('men').innerHTML = w.men.map(h => {
      const after = RULES[rule].heal(h, w.by), p = n => 100 * n / most
      return `<div class="man"><div class="tube"><i style="height: ${p(Math.min(after, h.full))}%"></i><u style="bottom: ${p(h.full)}%; height: ${p(Math.max(0, after - h.full))}%"></u><s style="height: ${p(h.full)}%"></s></div><small>${h.hp} + ${w.by}<br><b>${after}</b> of ${h.full}</small></div>`
    }).join('')
    const n = 2 + 2 * w.men.length
    $('told').textContent = at === 0 ? `World ${trial}: ${n} numbers. Red is too much.` : `${path.kept[at - 1].what}: ${n} numbers, and it still fails.${at === path.kept.length ? ' It does not get any smaller.' : ''}`
    if (at) $('told').textContent = $('told').textContent.replace(/^./, c => c.toUpperCase())
  }
  const start = from => {
    at = 0; w = path = null
    for (trial = from; trial <= 100 && !fails(rule, world(trial)); trial++);
    if (trial <= 100) { w = world(trial); path = smaller(rule, w) }
    show()
  }
  document.querySelectorAll('[data-rule]').forEach(b => { b.onclick = () => { rule = b.dataset.rule; start(1) } })
  $('less').onclick = () => { w = path.kept[at++].world; show() }
  $('other').onclick = () => start(trial + 1 > 100 ? 1 : trial + 1)
  start(1)
}
if (typeof module !== 'undefined') module.exports = { tests, smaller, world, fails }

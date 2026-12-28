// A small model of a step (tools/pages/posters/step): eight in a row, each
// shoots the next, and who has been hit does not shoot. A shot lands at
// once, or, as in ent-lang, when everyone has had their turn.
const MEN = 8
const ORDERS = { front: [0, 1, 2, 3, 4, 5, 6, 7], back: [7, 6, 5, 4, 3, 2, 1, 0], mixed: [5, 0, 3, 6, 1, 4, 7, 2] }
function begin() { return { hp: Array(MEN).fill(1), noted: [], turn: 0, done: false } }
// One turn, or after the last one the end of the step.
function next(w, order, atOnce) {
  if (w.done) return w
  if (w.turn === MEN) {
    for (const t of w.noted) w.hp[t]--
    w.noted = []
    w.done = true
    return w
  }
  const i = ORDERS[order][w.turn++]
  if (w.hp[i] > 0 && i + 1 < MEN) { if (atOnce) w.hp[i + 1]--; else w.noted.push(i + 1) }
  return w
}
const standing = w => w.hp.flatMap((hp, i) => hp > 0 ? [i + 1] : [])
function all(order, atOnce) { const w = begin(); while (!w.done) next(w, order, atOnce); return standing(w) }
if (typeof document !== 'undefined') {
  const $ = i => document.getElementById(i), names = { front: 'From the front', back: 'From the back', mixed: 'Mixed' }
  let order = 'front', atOnce = true, w = begin(), timer = 0
  const results = { once: {}, end: {} }
  const show = () => {
    const now = w.turn && !w.done ? ORDERS[order][w.turn - 1] : -1
    $('men').innerHTML = w.hp.map((hp, i) => `<div class="man${hp > 0 ? '' : ' down'}${i === now ? ' now' : ''}"><b>${i + 1}</b><small>${hp <= 0 ? 'fallen' : w.noted.includes(i) ? 'shot on its way' : 'stands'}</small></div>`).join('')
    $('told').textContent = w.done ? `Still standing: ${standing(w).join(', ')}.` : !w.turn ? 'Each aims at the next one. Nobody has fired yet.' : w.turn === MEN ? 'Everyone has had a turn. Now the step ends.' : `${now + 1} ${w.hp[now] > 0 ? now + 1 < MEN ? 'fires' : 'has nobody to aim at' : 'has fallen and does not fire'}.`
    if (w.done) results[atOnce ? 'once' : 'end'][order] = standing(w).join(', ')
    for (const m of ['once', 'end']) for (const o in ORDERS) $(`${m}-${o}`).textContent = results[m][o] || '–'
    document.querySelectorAll('[data-order]').forEach(b => b.setAttribute('aria-pressed', b.dataset.order === order))
    document.querySelectorAll('[data-lands]').forEach(b => b.setAttribute('aria-pressed', (b.dataset.lands === 'once') === atOnce))
    $('one').disabled = w.done
  }
  const reset = () => { clearInterval(timer); w = begin(); show() }
  document.querySelectorAll('[data-order]').forEach(b => { b.onclick = () => { order = b.dataset.order; reset() } })
  document.querySelectorAll('[data-lands]').forEach(b => { b.onclick = () => { atOnce = b.dataset.lands === 'once'; reset() } })
  $('one').onclick = () => { clearInterval(timer); next(w, order, atOnce); show() }
  $('go').onclick = () => { reset(); timer = setInterval(() => { next(w, order, atOnce); show(); if (w.done) clearInterval(timer) }, 350) }
  show()
}
if (typeof module !== 'undefined') module.exports = { all }

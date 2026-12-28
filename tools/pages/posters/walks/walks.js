// A small model of the tree on the poster (tools/pages/posters/walks):
// who is whose relative, and the four exact orders. family.ent asks
// ent-lang the same.
const UP = { B: 'A', C: 'A', D: 'B', E: 'B', F: 'B', G: 'C', H: 'E', I: 'E' }, NAMES = [...'ABCDEFGHI']
const PLACE = { A: [200, 28], B: [130, 98], C: [310, 98], D: [50, 168], E: [130, 168], F: [210, 168], G: [310, 168], H: [95, 238], I: [165, 238] }
const children = n => NAMES.filter(c => UP[c] === n)
const beside = (n, by) => n && UP[n] ? children(UP[n])[children(UP[n]).indexOf(n) + by] : undefined
const RELATIVES = {
  parent: n => [UP[n]], grandparent: n => [UP[UP[n]]], tint: n => [n === 'A' ? undefined : 'A'],
  before: n => [beside(n, -1)], after: n => [beside(n, 1)], 'parent’s next': n => [beside(UP[n], 1)], children
}
const relative = (n, what) => RELATIVES[what](n).filter(Boolean)
const under = n => [n, ...children(n).flatMap(under)], after = n => [...children(n).flatMap(after), n]
const levels = (row = ['A']) => row.length ? [...row, ...levels(row.flatMap(children))] : []
const WALKS = { 'top down bfs': levels(), 'bottom up bfs': levels().reverse(), 'top down dfs': under('A'), 'bottom up dfs': after('A') }
if (typeof document !== 'undefined') {
  const $ = i => document.getElementById(i)
  const tree = (fill, label, ring) => NAMES.filter(n => UP[n]).map(n => `<line x1="${PLACE[n][0]}" y1="${PLACE[n][1]}" x2="${PLACE[UP[n]][0]}" y2="${PLACE[UP[n]][1]}" stroke="#aab4b9" stroke-width="2"/>`).join('') +
    NAMES.map(n => `<g data-node="${n}" style="cursor: pointer"><circle cx="${PLACE[n][0]}" cy="${PLACE[n][1]}" r="21" fill="${fill(n)[0]}" stroke="${ring === n ? '#d1431c' : '#15191c'}" stroke-width="${ring === n ? 5 : 2}"/><text x="${PLACE[n][0]}" y="${PLACE[n][1] + 6}" text-anchor="middle" fill="${fill(n)[1]}" style="font: 600 17px Barlow">${label(n)}</text></g>`).join('')
  let me = 'E', what = 'parent', walk = 'top down dfs', step = 4, timer = 0
  const showWho = () => {
    const found = relative(me, what)
    $('who-map').innerHTML = tree(n => found.includes(n) ? ['#0a6b86', '#fff'] : ['#fff', '#15191c'], n => n, me)
    $('who-says').textContent = found.length ? `${me}: ${found.join(', ')}.` : `${me} has none, so the for does not visit it.`
    if (what === 'children' && !found.length) $('who-says').textContent = `${me} has none, so the inner for does nothing.`
    document.querySelectorAll('[data-what]').forEach(b => b.setAttribute('aria-pressed', b.dataset.what === what))
    document.querySelectorAll('#who-map [data-node]').forEach(g => { g.onclick = () => { me = g.dataset.node; showWho() } })
  }
  const showWalk = () => {
    const order = WALKS[walk]
    $('walk-map').innerHTML = tree(n => order.indexOf(n) < step ? (order[step - 1] === n ? ['#d1431c', '#fff'] : ['#0a6b86', '#fff']) : ['#fff', '#15191c'], n => order.indexOf(n) < step ? order.indexOf(n) + 1 : n)
    $('walk-says').textContent = order.slice(0, step).join(' ')
    $('walk-step').value = step
    document.querySelectorAll('[data-walk]').forEach(b => b.setAttribute('aria-pressed', b.dataset.walk === walk))
  }
  const stop = () => { clearInterval(timer); timer = 0; $('walk-play').textContent = 'Play' }
  document.querySelectorAll('[data-what]').forEach(b => { b.onclick = () => { what = b.dataset.what; showWho() } })
  document.querySelectorAll('[data-walk]').forEach(b => { b.onclick = () => { walk = b.dataset.walk; showWalk() } })
  $('walk-step').oninput = e => { stop(); step = +e.target.value; showWalk() }
  $('walk-play').onclick = () => {
    if (timer) return stop()
    step = 0; showWalk(); $('walk-play').textContent = 'Stop'
    timer = setInterval(() => { step++; showWalk(); if (step >= NAMES.length) stop() }, 600)
  }
  showWho(); showWalk()
}
if (typeof module !== 'undefined') module.exports = { WALKS, relative, NAMES, UP, PLACE }

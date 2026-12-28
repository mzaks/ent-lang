// A small model of how ent-lang stores who lives where (tools/pages/
// posters/arrows): the same six people and three houses as a field, as a
// relation and as a tree, and which entries are looked at to find who
// lives in a house.
const PEOPLE = ['Ada', 'Ben', 'Cem', 'Dora', 'Eli', 'Fay'], HOUSES = [1, 2, 3]
// `home[p]`: the house of person p; `order`: the people in the order they
// were connected.
function look(home, order, house) {
  const by = [...PEOPLE.keys()], ends = [...by].sort((a, b) => home[a] - home[b] || a - b)
  const live = order.filter(p => home[p] === house)
  return {
    field: { rows: by.map(p => ({ p, house: home[p] })), asked: by, found: by.filter(p => home[p] === house) },
    relation: { rows: ends.map(p => ({ p, house: home[p] })), asked: ends.filter(p => home[p] === house), found: ends.filter(p => home[p] === house) },
    tree: { rows: by.map(p => { const all = order.filter(q => home[q] === home[p]); return { p, house: home[p], next: all[all.indexOf(p) + 1] } }), first: HOUSES.map(h => order.find(p => home[p] === h)), asked: live, found: live }
  }
}
if (typeof document !== 'undefined') {
  const $ = i => document.getElementById(i), name = p => p === undefined ? '-' : PEOPLE[p]
  let home = [2, 1, 2, 3, 1, 2], order = [0, 1, 2, 3, 4, 5], who = 0, house = 2
  const table = (heads, rows) => `<table><tr>${heads.map(h => `<th>${h}</th>`).join('')}</tr>${rows.map(([hit, ...c]) => `<tr${hit ? ' class="hit"' : ''}>${c.map(x => `<td>${x}</td>`).join('')}</tr>`).join('')}</table>`
  const show = () => {
    const r = look(home, order, house), hit = (k, p) => r[k].asked.includes(p)
    document.querySelectorAll('[data-who]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.who === who))
    document.querySelectorAll('[data-house]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.house === house))
    $('field').innerHTML = table(['person', 'home'], r.field.rows.map(x => [hit('field', x.p), name(x.p), x.house]))
    $('relation').innerHTML = table(['house', 'person'], r.relation.rows.map(x => [hit('relation', x.p), x.house, name(x.p)]))
    $('tree').innerHTML = table(['person', 'parent', 'next'], r.tree.rows.map(x => [hit('tree', x.p), name(x.p), x.house, name(x.next)])) + `<p>First of house 1, 2, 3: ${r.tree.first.map(name).join(', ')}</p>`
    for (const k of ['field', 'relation', 'tree']) $(k + '-n').textContent = `Looked at ${r[k].asked.length}`
    $('answer').textContent = `In house ${house}: ${r.field.found.map(name).join(', ') || 'nobody'}.`
  }
  document.querySelectorAll('[data-who]').forEach(b => { b.onclick = () => { who = +b.dataset.who; show() } })
  document.querySelectorAll('[data-house]').forEach(b => { b.onclick = () => { house = +b.dataset.house; show() } })
  $('move').onclick = () => { if (home[who] !== house) { home[who] = house; order = [...order.filter(p => p !== who), who] } show() }
  show()
}
if (typeof module !== 'undefined') module.exports = { look, PEOPLE, HOUSES }

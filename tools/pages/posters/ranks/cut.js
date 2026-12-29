// A small world cut into parts (tools/pages/posters/ranks): 16 towns of 200
// people, one in five of whom works in the next town. Each part has only its
// own people and towns. What it wants of another part's town it asks for
// before a loop, and what it tells one goes there as a message after it.
const TOWNS = 16, PEOPLE = 200, DAYS = 30
const roll = (day, n) => {            // the same number for the same day and person
  let x = Math.imul(n + 1, 0x9E3779B1) ^ Math.imul(day + 1, 0x85EBCA77)
  x = Math.imul(x ^ x >>> 15, 0x2C1B3C6D); x = Math.imul(x ^ x >>> 12, 0x297A2D39)
  return ((x ^ x >>> 15) >>> 0) / 4294967296
}
const cards = [0, 7, 10, 13, 2, 5, 8, 15, 1, 4, 11, 14, 3, 6, 9, 12]   // the towns, mixed
const run = (parts, mixed) => {
  const each = TOWNS / parts
  const partOf = t => Math.floor((mixed ? cards.indexOf(t) : t) / each)
  const own = Array.from({ length: parts }, () => ({ people: [], towns: new Map() }))
  for (let t = 0; t < TOWNS; t++) {
    const part = own[partOf(t)]
    part.towns.set(t, 0)
    for (let i = 0; i < PEOPLE; i++)
      part.people.push({ home: t, work: i % 5 ? t : (t + 1) % TOWNS, number: t * PEOPLE + i, ill: i % 100 ? 0 : 5 })
  }
  let sent = 0, notes = 0, asked = 0
  const days = []
  for (let day = 0; day < DAYS; day++) {
    // meet: what is said to another part's town waits until the loop is done
    const post = own.map(() => [])
    for (const p of own) for (const t of p.towns.keys()) p.towns.set(t, 0)
    own.forEach((p, me) => p.people.forEach(q => {
      if (q.ill > 0) for (const t of [q.home, q.work]) {
        notes++
        if (partOf(t) === me) p.towns.set(t, p.towns.get(t) + 1)
        else { post[partOf(t)].push(t); sent++ }
      }
    }))
    own.forEach((p, me) => post[me].forEach(t => p.towns.set(t, p.towns.get(t) + 1)))
    // catch: first ask the other parts how many are ill in their towns
    const known = own.map((p, me) => {
      const wanted = new Set(p.people.map(q => q.work).filter(t => partOf(t) !== me))
      asked += wanted.size
      return new Map([...wanted].map(t => [t, own[partOf(t)].towns.get(t)]))
    })
    own.forEach((p, me) => p.people.forEach(q => {
      if (q.ill > 0) q.ill = q.ill === 1 ? -1 : q.ill - 1
      else if (q.ill === 0 && roll(day, q.number) * PEOPLE * 3 < (known[me].get(q.work) ?? p.towns.get(q.work))) q.ill = 5
    }))
    // count: each part its own, then one sum
    days.push(own.map(p => p.people.filter(q => q.ill > 0).length).reduce((a, b) => a + b))
  }
  const ever = own.map(p => p.people.filter(q => q.ill !== 0).length).reduce((a, b) => a + b)
  return { own, sent, notes, asked, days, ever }
}
if (typeof document === 'undefined') {
  for (const m of [false, true]) for (const n of [1, 2, 4, 8, 16]) { const r = run(n, m); console.log(m, n, r.sent, r.notes, r.asked, r.ever, r.days.join()) }
} else {
  let parts = 4, mixed = false
  const show = () => {
    const r = run(parts, mixed), id = x => document.getElementById(x)
    id('parts').innerHTML = r.own.map((p, i) => `<tr><td>${i}</td><td>${[...p.towns.keys()].sort((a, b) => a - b).join(', ')}</td><td>${p.people.length}</td></tr>`).join('')
    id('out').innerHTML = `<b>${r.sent.toLocaleString('en')}</b> of ${r.notes.toLocaleString('en')} messages go to another part. ${r.asked.toLocaleString('en')} times a part asks for another part’s town.<br>Ill on days 5, 10, 15, 20: <b>${[4, 9, 14, 19].map(d => r.days[d]).join(', ')}</b>. Ever ill: <b>${r.ever}</b>.`
    document.querySelectorAll('[data-n]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.n === parts))
    document.querySelectorAll('[data-m]').forEach(b => b.setAttribute('aria-pressed', (b.dataset.m === '1') === mixed))
  }
  document.querySelectorAll('[data-n]').forEach(b => b.onclick = () => { parts = +b.dataset.n; show() })
  document.querySelectorAll('[data-m]').forEach(b => b.onclick = () => { mixed = b.dataset.m === '1'; show() })
  show()
}

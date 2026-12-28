// A small model of how a reactive system finds what changed
// (tools/pages/posters/changed): 40 ships, a number that counts up, the
// number at which each ship was last hit, and a short list of who was hit.
// Two systems read the list, each from where it stopped the time before.
const SHIPS = 40, PLACES = SHIPS / 8
function fresh() {
  return { now: 1, hp: Array(SHIPS).fill(100), at: Array(SHIPS).fill(0), list: [], read: { bars: { since: 1, upto: 0 }, repair: { since: 1, upto: 0 } } }
}
// A ship is hit: the number is noted with it, and once for each number it
// goes on the list.
function hit(w, i) {
  w.hp[i] = Math.max(10, w.hp[i] - 10)
  if (w.at[i] !== w.now) w.list.push({ who: i, at: w.now })
  w.at[i] = w.now
}
// A system runs: through what is new on the list, or, where more came
// than the list has places, through all ships, by their numbers.
function run(w, name) {
  const r = w.read[name], fresh_ones = w.list.slice(r.upto), full = fresh_ones.length > PLACES
  const found = full ? w.at.flatMap((at, i) => at >= r.since ? [i] : []) : fresh_ones.filter(e => w.at[e.who] === e.at).map(e => e.who)
  w.now++
  r.since = w.now
  r.upto = w.list.length
  return { found, looked: full ? SHIPS : fresh_ones.length, full }
}
if (typeof document !== 'undefined') {
  const $ = i => document.getElementById(i), label = { bars: 'Draw the bars', repair: 'Call the workshop' }
  let w = fresh(), found = [], said = 'Click some ships to hit them. Then run a system.'
  const show = () => {
    $('ships').replaceChildren(...w.hp.map((hp, i) => {
      const b = document.createElement('button')
      b.type = 'button'
      b.className = 'ship' + (found.includes(i) ? ' found' : '')
      b.setAttribute('aria-label', `Ship ${i + 1}, hp ${hp}, last hit at ${w.at[i] || 'no time'}`)
      b.innerHTML = `${i + 1}<small>${w.at[i] ? 'at ' + w.at[i] : '–'}</small>`
      b.onclick = () => { hit(w, i); found = []; said = `Ship ${i + 1} was hit at ${w.now}.`; show(); $('ships').children[i].focus() }
      return b
    }))
    const last = w.list.slice(-PLACES)
    $('list').innerHTML = Array.from({ length: PLACES }, (_, k) => last[k] ? `<div class="cell full">${last[k].who + 1}</div>` : '<div class="cell">free</div>').join('')
    for (const n of ['bars', 'repair']) {
      const waits = w.list.length - w.read[n].upto
      $(n + '-waits').textContent = waits > PLACES ? `${waits} new, more than the list holds` : `${waits} new on the list`
    }
    $('clock').textContent = w.now
    $('found').textContent = said
  }
  for (const n of ['bars', 'repair']) $(n).onclick = () => {
    const r = run(w, n)
    found = r.found
    said = !r.looked ? `“${label[n]}”: nothing new, nothing done.` : r.full ? `“${label[n]}”: more came than the list holds. Looked at all ${SHIPS}, and found the same ${found.length} by their numbers.` : `“${label[n]}”: looked at ${r.looked}, worked for ${found.length}.`
    show()
  }
  $('volley').onclick = () => { for (let k = 0; k < 12; k++) hit(w, (k * 7 + w.now) % SHIPS); found = []; said = 'Twelve ships were hit.'; show() }
  $('anew').onclick = () => { w = fresh(); found = []; said = 'As at the start.'; show() }
  show()
}
if (typeof module !== 'undefined') module.exports = { fresh, hit, run, SHIPS, PLACES }

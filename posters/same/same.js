// The things to try (tools/pages/posters/same). `run` is one `for` over six
// atoms, on so many threads that take turns at random: each atom looks up
// the places of three others, sends each of them a fraction, and sets a field
// of its own. `broken` leaves out a rule: 'live' looks up the field that is
// being set, 'arrive' adds what is sent when it comes.
const ATOMS = 6
const start = () => ({
  x: [3.1, 1.7, 8.3, 5.9, 2.2, 7.4].map(Math.fround), v: [1, 2, 3, 4, 5, 6], pull: Array(ATOMS).fill(0)
})
function run(threads, broken, random = Math.random) {
  const world = start(), sent = [], lanes = Array.from({ length: threads }, () => [])
  const todo = Array.from({ length: ATOMS }, (_, i) => i)
  for (let i = ATOMS - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [todo[i], todo[j]] = [todo[j], todo[i]] }
  function* body(i) {
    const field = broken === 'live' ? 'v' : 'x', to = [1, 2, 3].map(d => (i + d) % ATOMS), seen = []
    for (const o of to) { seen.push(world[field][o]); yield }
    for (let k = 0; k < 3; k++) {
      const value = Math.fround((seen[k] - 4.4) * 1.4 ** ((i * 5 + k * 4) % 8))
      if (broken === 'arrive') world.pull[to[k]] = Math.fround(world.pull[to[k]] + value)
      else sent.push({ site: k, from: i, to: to[k], value })
      yield
    }
    world.v[i] = Math.fround(world.v[i] * 0.5 + seen[0] + seen[1] - seen[2])
  }
  const busy = lanes.map(() => null)
  let time = 0
  while (todo.length || busy.some(b => b)) {
    const t = Math.floor(random() * threads)
    if (!busy[t] && todo.length) { const i = todo.shift(); busy[t] = body(i); lanes[t].push({ atom: i, from: time, to: time + 1 }) }
    if (!busy[t]) continue
    time++
    lanes[t].at(-1).to = time
    if (busy[t].next().done) busy[t] = null
  }
  // The end of the `for`: by the place in the program, then by the sender.
  sent.sort((a, b) => a.site - b.site || a.from - b.from)
  for (const m of sent) world.pull[m.to] = Math.fround(world.pull[m.to] + m.value)
  return { lanes, time, result: [...world.v, ...world.pull] }
}

if (typeof document !== 'undefined') {
  const $ = i => document.getElementById(i)
  let broken = '', seen = new Set(), runs = 0
  const again = times => {
    const threads = +$('threads').value
    let last
    for (let i = 0; i < times; i++) { last = run(threads, broken); seen.add(last.result.join()); runs++ }
    $('lanes').innerHTML = last.lanes.map((l, t) => `<div class="lane"><small>thread ${t + 1}</small><div>${l.map(b =>
      `<i style="left: ${b.from / last.time * 100}%; width: ${(b.to - b.from) / last.time * 100}%">${b.atom + 1}</i>`).join('')}</div></div>`).join('')
    $('result').textContent = 'v     ' + last.result.slice(0, 6).map(x => x.toPrecision(5)).join('  ') + '\npull  ' + last.result.slice(6).map(x => x.toPrecision(9)).join('  ')
    $('count').textContent = `${runs} run${runs > 1 ? 's' : ''}, ${seen.size} result${seen.size > 1 ? 's' : ''}.`
  }
  const fresh = () => { seen = new Set(); runs = 0; again(1) }
  $('once').onclick = () => again(1)
  $('often').onclick = () => again(100)
  $('threads').onchange = fresh
  document.querySelectorAll('[data-rule]').forEach(b => { b.onclick = () => {
    broken = b.dataset.rule
    document.querySelectorAll('[data-rule]').forEach(o => o.setAttribute('aria-pressed', o === b))
    fresh()
  } })
  fresh()

  const WANT = $('live').dataset.want
  $('go').onclick = () => {
    $('go').disabled = true
    $('live').textContent = ''
    $('verdict').textContent = 'Running …'
    const from = performance.now(), lines = []
    const end = said => { $('verdict').textContent = said; $('go').disabled = false; worker.terminate() }
    const worker = new Worker('run.js')
    worker.onerror = () => end('It does not run here. This page has to come from a web server, and the browser has to know WebAssembly.')
    worker.onmessage = m => {
      lines.push(m.data)
      $('live').textContent = lines.join('\n')
      if (!m.data.startsWith('step 100: ')) return
      const same = m.data === 'step 100: ' + WANT, ms = Math.round(performance.now() - from)
      end(same ? `The number on the poster, from your machine, in ${ms} ms.` : 'Another number than on the poster. Please tell us: that is a bug.')
    }
  }
}
if (typeof module !== 'undefined') module.exports = { run, start }

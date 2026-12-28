// What the viewer in examples/pictures does, for the things to try
// (tools/pages/posters/unfold): which tiles a view needs (`lay` in
// gallery.ent), and what a log of actions comes to (`fold` in changes.ent).
const cells = level => 2 ** -level
function folder(count) {
  let wide = 1, least = 0
  while (wide * wide < count) { wide *= 2; least-- }
  return { count, wide, least, rows: Math.ceil(count / wide) }
}
const whole = (f, w, h) => Math.min(w / f.wide, h / f.rows)
// The middle of the screen shows (mx, my), counted in pictures.
function tiles(f, mx, my, scale, w, h) {
  let level = 0
  while (level < 6 && scale > cells(-level) * 362) level++
  while (level > f.least && scale < cells(-level) * 181) level--
  const cell = cells(level), x = mx - w / scale / 2, y = my - h / scale / 2
  const across = (from, size, end) => {
    const a = Math.max(0, Math.floor(from / cell)), b = Math.min(Math.ceil(end / cell) - 1, Math.floor((from + size / scale) / cell))
    return Math.max(0, b - a + 1)
  }
  return { level, count: across(x, w, f.wide) * across(y, h, f.rows) }
}
function merge(log) {
  const into = []
  for (const e of log) {
    const old = into.find(o => o.kind === e.kind && o.key === e.key)
    if (!old) into.push({ ...e })
    else old.value = e.kind === 'Tag' ? old.value ^ e.value : e.value
  }
  return into.filter(e => e.kind === 'Tag' ? e.value !== 0 : e.value !== e.was)
}
function replay(log) {
  const state = { shows: [0, 1, 2, 3], tags: [0, 0, 0, 0] }
  for (const e of log) if (e.kind === 'Tag') state.tags[e.key] ^= e.value; else state.shows[e.key] = e.value
  return state
}
if (typeof document !== 'undefined') {
  const $ = i => document.getElementById(i), n = x => x.toLocaleString('en')
  const zoom = () => {
    const f = folder(+$('many').value), from = whole(f, 1280, 800), scale = from * (12000 / from) ** ($('near').value / 100)
    const t = tiles(f, f.wide / 2, f.rows / 2, scale, 1280, 800), across = 1280 / scale
    $('zoomsay').textContent = `${across >= f.wide ? 'All of them are on the screen' : across >= 1.5 ? `About ${n(Math.round(across))} pictures side by side` : 'Part of one picture'}: level ${t.level}, ${t.count} tiles.`
    $('need').style.width = Math.max(.4, t.count / 1024 * 100) + '%'
  }
  $('many').onchange = $('near').oninput = zoom
  zoom()
  let log = [], step = 0
  const letter = i => 'ABCD'[i], say = e => e.kind === 'Tag' ? `picture ${letter(e.key)}: tag switched` : `place ${e.key + 1} shows ${letter(e.value)}`
  const look = s => s.shows.map((p, i) => `<div class="cell full">${letter(p)}${s.tags[p] ? ' ●' : ''}</div>`).join('')
  const show = () => {
    const less = merge(log), a = replay(log), b = replay(less)
    $('state').innerHTML = look(a)
    $('log').textContent = log.map(say).join('\n') || 'nothing yet'
    $('less').textContent = less.map(say).join('\n') || 'nothing'
    $('mergesay').textContent = `${log.length} entries, merged ${less.length}. Replayed, both give ${JSON.stringify(a) === JSON.stringify(b) ? 'the same' : 'something else'}.`
  }
  document.querySelectorAll('[data-swap]').forEach(b => { b.onclick = () => {
    const i = +b.dataset.swap, now = replay(log).shows
    log.push({ kind: 'Show', key: i, value: now[i + 1], was: now[i] }, { kind: 'Show', key: i + 1, value: now[i], was: now[i + 1] })
    show()
  } })
  document.querySelectorAll('[data-tag]').forEach(b => { b.onclick = () => { log.push({ kind: 'Tag', key: +b.dataset.tag, value: 1, was: 0 }); show() } })
  $('again').onclick = () => { log = []; show() }
  show()
}
if (typeof module !== 'undefined') module.exports = { folder, whole, tiles, merge, replay }

// A small model of one loop on four threads (tools/pages/posters/threads).
// The first begins it, the others need a moment to come, and one may be held
// up by another program. OpenMP gives each thread its share; with ent-lang's
// threads whoever is there takes the next piece.
const THREADS = 4, COMING = 2, HELD = 60
const SIZES = { tiny: 2, middle: 24, big: 120 }
function run(way, size, held) {
  const work = SIZES[size], piece = work / THREADS, comes = [0, COMING, COMING, held ? HELD : COMING]
  if (way === 'one') return { end: work, parts: [{ thread: 0, from: 0, to: work, piece: 0 }], comes: [0] }
  const parts = []
  if (way === 'openmp') comes.forEach((c, i) => parts.push({ thread: i, from: c, to: c + piece, piece: i }))
  else {
    // Whoever is free first: its own piece, else the first that is left.
    const free = [...comes], left = new Set(comes.keys())
    while (left.size) {
      const i = free.indexOf(Math.min(...free)), p = left.has(i) ? i : Math.min(...left)
      left.delete(p)
      parts.push({ thread: i, from: free[i], to: free[i] + piece, piece: p })
      free[i] += piece
    }
  }
  return { end: Math.max(...parts.map(p => p.to)), parts, comes }
}
if (typeof document !== 'undefined') {
  const $ = i => document.getElementById(i), names = { one: 'One core', openmp: 'OpenMP', ent: 'ent-lang’s threads' }
  let size = 'middle', held = false
  const show = () => {
    const all = Object.keys(names).map(w => [w, run(w, size, held)]), most = Math.max(...all.map(([, r]) => r.end)), best = Math.min(...all.map(([, r]) => r.end))
    $('runs').innerHTML = all.map(([w, r]) => `<h3>${names[w]}: <span class="${r.end === best ? 'best' : ''}">${r.end}</span></h3>` + r.comes.map((c, i) => {
      const at = x => 100 * x / most, mine = r.parts.filter(p => p.thread === i)
      return `<div class="lane">${c && c < r.end ? `<i style="left: 0; width: ${at(c)}%"></i>` : ''}${mine.map(p => `<b style="left: ${at(p.from)}%; width: ${at(p.to - p.from)}%"></b>`).join('')}<u style="left: calc(${at(r.end)}% - 3px)"></u></div>`
    }).join('')).join('')
    document.querySelectorAll('[data-size]').forEach(b => b.setAttribute('aria-pressed', b.dataset.size === size))
    document.querySelectorAll('[data-held]').forEach(b => b.setAttribute('aria-pressed', (b.dataset.held === 'yes') === held))
  }
  document.querySelectorAll('[data-size]').forEach(b => { b.onclick = () => { size = b.dataset.size; show() } })
  document.querySelectorAll('[data-held]').forEach(b => { b.onclick = () => { held = b.dataset.held === 'yes'; show() } })
  show()
}
if (typeof module !== 'undefined') module.exports = { run }

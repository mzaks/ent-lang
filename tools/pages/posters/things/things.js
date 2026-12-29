// A thing that does something, said with a sum type and with components
// (tools/pages/posters/things).
const doing = new Set(), runs = { Walking: 'walk', Burning: 'burn', Frozen: 'thaw' }
let last = 'Idle'
const show = () => {
  const has = Object.keys(runs).filter(k => doing.has(k)), $ = i => document.getElementById(i)
  $('as-sum').textContent = last + (has.length > 1 ? `. Only one: it is no longer ${has.filter(k => k !== last).join(' or ')}.` : '')
  $('as-cards').textContent = has.join(' and ') || 'none of them'
  $('as-runs').textContent = has.map(k => runs[k]).join(', ') || 'none'
  document.querySelectorAll('[data-do]').forEach(b => b.setAttribute('aria-pressed', doing.has(b.dataset.do)))
}
document.querySelectorAll('[data-do]').forEach(b => { b.onclick = () => {
  const k = b.dataset.do
  if (doing.delete(k)) { if (last === k) last = [...doing].pop() || 'Idle' } else { doing.add(k); last = k }
  show()
} })
show()

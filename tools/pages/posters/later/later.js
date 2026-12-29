// Four requests over the ticks (tools/pages/posters/later): when each had
// its answer, or was given up, in a run of answers.ent.
const asks = [['/300', 20, 'Got'], ['/100', 8, 'Got'], ['/200', 14, 'Got'], ['/5000', 60, 'Late']]
const at = document.getElementById('at')
const show = () => {
  const t = +at.value, state = asks.map(([url, end, how]) => [url, 'Ask' + (t > 0 ? ', Sent' : '') + (t >= end ? ', ' + how : '')])
  document.getElementById('now').textContent = t
  document.getElementById('asks').innerHTML = state.map(([u, s]) => `<tr><td><code>${u}</code></td><td>${s}</td></tr>`).join('')
  const out = state.filter(([, s]) => s === 'Ask, Sent').length
  document.getElementById('out').textContent = t === 0 ? 'Nobody has been sent yet.' : out ? `${out} still out. The ticks go on.` : 'All done. The program ends.'
}
at.oninput = show
show()

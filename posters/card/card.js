// The measured times of one loop (tools/pages/posters/card): microseconds on
// one core, on all cores and on the graphics card, 29 December 2026.
const cases = [["10,000, a step", 1.1, 1.2, 5.6], ["100,000, a step", 12.0, 4.5, 8.8], ["1,000,000, a step", 208.0, 30.0, 34.0], ["4,000,000, a step", 1770.0, 1450.0, 833.0], ["1,000,000, and the CPU reads", 814.0, 1310.0, 1130.0], ["10,000, 200 rounds", 1960.0, 157.0, 9.0], ["1,000,000, 200 rounds", 197000.0, 14600.0, 540.0]]
const who = ['One core', 'All cores', 'The card'], $ = i => document.getElementById(i)
const pick = i => {
  const t = cases[i].slice(1), most = Math.max(...t), least = Math.min(...t), best = t.indexOf(least)
  $('bars').innerHTML = t.map((v, k) => `<b>${who[k]}<small>${v.toLocaleString('en')} µs</small></b><div class="track"><i style="width: ${Math.max(100 * v / most, .4)}%; background: var(--${k === best ? 'ram' : 'line'})"></i></div>`).join('')
  const next = Math.min(...t.filter((_, k) => k !== best)) / least
  $('verdict').textContent = `${who[best]} ${best === 1 ? 'are' : 'is'} fastest, ${next < 1.3 ? 'but only just' : next.toFixed(next < 10 ? 1 : 0) + ' times as fast as the next'}.`
  document.querySelectorAll('#cases button').forEach((b, k) => b.setAttribute('aria-pressed', k === i))
}
cases.forEach(([name], i) => {
  const b = document.createElement('button')
  b.type = 'button'; b.textContent = name; b.onclick = () => pick(i)
  $('cases').append(b)
})
pick(2)

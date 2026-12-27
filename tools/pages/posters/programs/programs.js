// The main file of a program around the warehouse's hall, by what it is
// to do besides (tools/pages/posters/programs).
function program(on) {
  const imports = ['hall', 'given', 'console'], runs = ['frame()']
  if (on.log) { imports.push('log'); runs.push('say()') }
  if (on.check) { imports.push('contracts'); runs.push('one_to_a_tile()') }
  if (on.save) {
    imports.push('world')
    runs.push('saving() run_if Clock.tick % 100 == 0', 'save_world() run_if Clock.tick % 100 == 0')
  }
  return `${imports.map(m => 'import ' + m).join('\n')}

system result() { put("digest {Frame.digest}") }

schedule turn() {
${runs.map(r => '  ' + r).join('\n')}
}
schedule done() { result() }

main {
  start()
  loop { turn() } until Clock.tick >= Run.frames${on.check ? ' || Broken > 0' : ''}
  done()
}`
}
if (typeof document !== 'undefined') {
  const on = { log: false, check: false, save: false }, buttons = document.querySelectorAll('[data-part]')
  const show = () => {
    document.getElementById('main').textContent = program(on)
    buttons.forEach(b => b.setAttribute('aria-pressed', on[b.dataset.part]))
    const n = Object.values(on).filter(x => x).length
    document.getElementById('mainsay').textContent = n ? 'hall.ent has not changed.' : 'The hall alone: it runs, and says its digest at the end.'
  }
  buttons.forEach(b => { b.onclick = () => { on[b.dataset.part] = !on[b.dataset.part]; show() } })
  show()
}

// The things to try on the poster "The data is the API".
{
  const $ = i => document.getElementById(i)

  // The same foe twice: shut away, and open.
  let hp
  const FULL = 20
  const draw = say => { $('databar').textContent = `hp ${hp}, full ${FULL}`; $('hit').disabled = hp === 0; $('pipesay').textContent = say }
  const foe = () => { hp = FULL; draw('Two foes, as good as new.') }
  $('hit').onclick = () => { hp = Math.max(0, hp - 4); draw('Both were hit. On the right you see it.') }
  $('ask1').onclick = () => draw(`The component: ${hp} of ${FULL}. The object: it has hit() and heal(), and no method for that question.`)
  $('new').onclick = foe
  foe()

  // Which system reads (r) and writes (w) a field of examples/towers.ent:
  // from `ent map examples/towers.ent`, 2026-12-27.
  const systems = ['bars', 'input', 'marshal', 'walk', 'frost', 'shoot', 'shells', 'falls', 'draw_board']
  const uses = {
    'Health.hp': { input: 'w', marshal: 'w', walk: 'w', shoot: 'w', shells: 'w', falls: 'rw', draw_board: 'r' },
    'At.x': { input: 'w', marshal: 'w', walk: 'rw', frost: 'r', shoot: 'r', shells: 'r', falls: 'w', draw_board: 'r' },
    'Chill.left': { input: 'w', marshal: 'w', walk: 'rw', frost: 'rw', falls: 'w', draw_board: 'r' },
    'Tower.cool': { input: 'w', shoot: 'rw' },
    'Site.col': { input: 'rw', frost: 'r', shoot: 'r', draw_board: 'r' },
    'Hover.col': { input: 'w', draw_board: 'r' },
    'Game.wave': { bars: 'r', input: 'w', marshal: 'rw', draw_board: 'r' },
    'Gold': { bars: 'r', input: 'rw', falls: 'w', draw_board: 'r' },
    'Lives': { bars: 'r', input: 'w', marshal: 'r', walk: 'w' }
  }
  const words = { r: 'reads', w: 'writes', rw: 'reads, writes' }
  $('field').innerHTML = Object.keys(uses).map(f => `<option>${f}</option>`).join('')
  const who = () => {
    const u = uses[$('field').value], w = Object.values(u).filter(x => x.includes('w')).length
    $('who').innerHTML = systems.map(s => `<div class="cell ${!u[s] ? '' : u[s].includes('w') ? 'old' : 'full'}">${s}<br>${words[u[s]] || 'does not touch it'}</div>`).join('')
    $('whosay').textContent = `${Object.keys(u).length} of the game’s ${systems.length} systems use ${$('field').value}, and ${w} ${w === 1 ? 'writes' : 'write'} it.`
  }
  $('field').onchange = who
  who()

  // What `ent check` says of towers.ent with the field renamed.
  const errors = `towers.ent:365:9: error: 'Health' needs a value for 'life'
        Health { hp: hp, full: hp }, Chill { left: 0.0 }
towers.ent:462:26: error: component 'Health' has no field 'hp'
          Health(target).hp -= towers[t.kind].harm
towers.ent:485:21: error: component 'Health' has no field 'hp'
        Health(foe).hp -= s.harm
towers.ent:503:36: error: component 'Health' has no field 'hp'
  for e, f: Foe, h: Health where h.hp <= 0.0 {
towers.ent:574:27: error: component 'Health' has no field 'hp'
    let part = max(0.0, h.hp / h.full)`
  let renamed = false
  $('errors').textContent = errors
  $('rename').onclick = () => {
    renamed = !renamed
    $('decl').textContent = `component Health { ${renamed ? 'life' : 'hp'}: f32, full: f32 }`
    $('rename').textContent = renamed ? 'Name it hp again' : 'Rename hp to life'
    $('errors').hidden = !renamed
    $('apisay').textContent = renamed ? 'Five errors, one for each place that uses the field. Mend them and you are done.' : 'The program compiles.'
  }

  // A closure.
  const counter = () => { let n = 0; return () => ++n }
  const next = counter()
  $('next').onclick = () => { $('fpsay').textContent = `next() gave ${next()}.` }
  $('ask').onclick = () => { $('fpsay').textContent = 'There is no way to ask. next() would tell you, and change it.' }
}

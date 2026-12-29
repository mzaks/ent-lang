// Where does this belong? (tools/pages/posters/places)
const things = [
  ['What a cannon costs', 'table', 'You know it beforehand, and every kind of tower has a price.', 'table towers[Kind] { cost: i32 } = [ .. ]'],
  ['How much gold I have', 'unique', 'It changes, and there is one of it.', 'unique Gold: i32'],
  ['How wounded a foe is', 'component', 'It changes, and each foe has its own.', 'component Health { hp: f32, full: f32 }'],
  ['How many columns the board has', 'const', 'You know it beforehand, and it is one number.', 'const COLUMNS = 20'],
  ['All circles to draw now', 'buffer', 'It is found out as the program runs, and it is a list in an order.', 'buffer Shapes { x: f32, y: f32, .. } capacity 16384'],
  ['Who a tower aims at', 'component', 'Each tower has its own. The field holds the id of an entity.', 'component Aim { at: entity }'],
  ['How to make a button', 'prefab', 'This is not a value at all, but a list of components to spawn.', 'prefab button(says: text) { .. }']
]
const pick = i => {
  const [, kind, why, code] = things[i], out = document.getElementById('where')
  out.innerHTML = `<b>${kind}</b>: ${why}<pre></pre>`
  out.querySelector('pre').textContent = code
  document.querySelectorAll('#what button').forEach((b, k) => b.setAttribute('aria-pressed', k === i))
}
things.forEach(([name], i) => {
  const b = document.createElement('button')
  b.type = 'button'; b.textContent = name; b.onclick = () => pick(i)
  document.getElementById('what').append(b)
})
pick(0)

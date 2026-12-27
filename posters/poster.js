// A one-page design: the sheet scaled to the window, and its places. A
// place is a link to a topic's id (`<a class="hot" href="#ids">`); its
// topic (`<section class="topic" id="topic-ids">`) opens beside the sheet,
// and has an address of its own, so that one can be sent.
{
  const root = document.documentElement, stage = document.querySelector('.stage'), sheet = document.querySelector('.sheet')
  root.classList.add('js')
  const fit = () => {
    const print = matchMedia('print').matches
    const k = print ? 1 : root.clientWidth / sheet.offsetWidth
    sheet.style.transform = `scale(${k})`
    stage.style.width = sheet.offsetWidth * k + 'px'
    stage.style.height = sheet.offsetHeight * k + 'px'
  }
  fit()
  addEventListener('resize', fit)
  matchMedia('print').addEventListener('change', fit)

  const topics = [...document.querySelectorAll('.topic')], name = t => t.id.slice('topic-'.length)
  const list = document.querySelector('.places ul')
  for (const t of topics) {
    const li = document.createElement('li'), a = document.createElement('a'), b = document.createElement('b')
    a.href = '#' + name(t); b.textContent = t.querySelector('h2').textContent
    a.append(b, t.dataset.about); li.append(a); list.append(li)
  }

  const box = document.createElement('dialog')
  box.innerHTML = '<div class="turn"><button type="button" id="close">Back to the poster</button><div><button type="button" id="before" aria-label="The topic before">←</button> <button type="button" id="after" aria-label="The next topic">→</button></div></div><div id="shown"></div>'
  document.body.append(box)
  const $ = i => document.getElementById(i), home = document.querySelector('.topics')
  let now = -1
  const back = () => { if (now >= 0) { home.insertBefore(topics[now], topics[now + 1] || null); now = -1 } }
  const show = () => {
    const i = topics.findIndex(t => '#' + name(t) === location.hash)
    back()
    if (i < 0) { if (box.open) box.close(); return }
    now = i
    $('shown').append(topics[i])
    box.setAttribute('aria-labelledby', topics[i].querySelector('h2').id)
    $('before').disabled = i === 0
    $('after').disabled = i === topics.length - 1
    if (!box.open) box.showModal()
    box.scrollTop = 0
  }
  $('close').onclick = () => box.close()
  $('before').onclick = () => location.replace('#' + name(topics[now - 1]))
  $('after').onclick = () => location.replace('#' + name(topics[now + 1]))
  box.addEventListener('click', e => { if (e.target === box) box.close() })
  box.addEventListener('close', () => { back(); if (location.hash) history.replaceState(null, '', location.pathname + location.search) })
  addEventListener('hashchange', show)
  topics.forEach(t => { t.querySelector('h2').id = t.id + '-name' })
  show()
}

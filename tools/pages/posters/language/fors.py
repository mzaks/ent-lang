# Makes fors.ent: one `for` in every form the page can put together.
import sys
head='''// Eight plants, and one `for` in each of the sixteen forms that the poster
// "The whole language on one page" can put together (made by fors.py).
component Plant { nr: i32, height: i32 } capacity 8
component Seen { at: i32 } capacity 8
tag Weed capacity 8
tag Dry capacity 8
unique Ask { form: i32, grow: i32 = -1, turn: i32 }

world {
  for i in 0..8 {
    spawn { Plant { nr: i, height: 1 + i * 5 % 4 }, Seen { at: 0 },
            if i % 3 == 1 { Weed }, if i % 4 >= 2 { Dry } }
  }
}
system grow() {
  for p: mut Plant where p.nr == Ask.grow { p.height = p.height % 4 + 1 }
  Ask.grow = -1
}
system turn() { Ask.turn += 1 }
'''
body=[]
for k in range(16):
    s='  for e, p: Plant, s: mut Seen'
    if k&1: s+=' with Weed'
    if k&2: s+=' without Dry'
    if k&4: s+=' where p.height > 2'
    if k&8: s+=' on changed p.height'
    body.append(f'system form_{k}() {{\n{s} {{ s.at = Ask.turn }}\n}}\n')
tail='''
extern proc show_plant(nr: i32, height: i32, weed: bool, dry: bool, seen: bool)
system show() {
  for e, p: Plant, s: Seen {
    show_plant(p.nr, p.height, e.has(Weed), e.has(Dry), s.at == Ask.turn && Ask.turn > 0)
  }
}
schedule look() { grow()  show() }
schedule ask() {
  turn()
'''+''.join(f'  form_{k}() run_if Ask.form == {k}\n' for k in range(16))+'''  show()
}
'''
open(sys.argv[1],'w').write(head+''.join(body)+tail)

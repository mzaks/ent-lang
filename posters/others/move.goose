// No entities and no systems: an array of structs, and a loop.
struct Thing { x: f64, dx: f64 }

fn main() {
    var things: Thing[>..] = [];
    for i in 1000 { things.push(Thing { i, 0.5 }); }

    for step in 60 {
        for &t in things { t.x += t.dx; }
    }

    var total = 0.0;
    for &t in things { total += t.x; }
    print(total);
}

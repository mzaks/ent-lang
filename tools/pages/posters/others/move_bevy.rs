use bevy_ecs::prelude::*;

#[derive(Component)]
struct Position { x: f64 }
#[derive(Component)]
struct Speed { dx: f64 }

fn step(mut all: Query<(&mut Position, &Speed)>) {
    for (mut p, s) in &mut all { p.x += s.dx; }
}

fn main() {
    let mut world = World::new();
    for i in 0..1000 {
        world.spawn((Position { x: i as f64 }, Speed { dx: 0.5 }));
    }

    let mut schedule = Schedule::default();
    schedule.add_systems(step);
    for _ in 0..60 { schedule.run(&mut world); }

    let total: f64 = world.query::<&Position>().iter(&world).map(|p| p.x).sum();
    println!("{total}");
}

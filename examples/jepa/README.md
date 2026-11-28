# A world model of Pac-Man, JEPA style (begun)

The aim: a joint-embedding predictive world model (JEPA) whose encoder is
a spiking network in ent-lang, trained as the content–geometry paper
trains its Slow SVReg (Ren, Wang, Hoang, Kuang, LeCun 2026: no
stop-gradient, a sliced variance floor, slow channels, a gated residual
predictor), with the predictor, its losses and the planner's rollouts in
Mojo. What it is to show first: whether a map of the maze forms in the
latent from what Pac-Man sees around him and what he does, without ever
being told where he is.

Built so far: the environment and its data.

| file | what is in it |
|---|---|
| `pacenv.ent` | Pac-Man without window, sound or clock: a step is an action and its outcome; what he sees is the square of tiles around him |
| `explore.ent` | drives him at random and writes `pacman.bin` |
| `check/pacdata.py` | reads `pacman.bin` back and checks it against itself |

```
tools/ent run examples/jepa/explore.ent -- [steps [seed [ghosts [pellets [radius]]]]]
python3 examples/jepa/check/pacdata.py pacman.bin show
```

## The environment

examples/pacman.ent's maze, pellets and ghosts (their targets as there),
in steps. Pac-Man goes a tile the way he is told, or stays at a wall; he
does not go on by himself. The ghosts go a tile a step, standing one step
in eight (every other in the tunnel), and come out of their house on the
tile above its door, after 0, 8, 40 and 72 steps. A power pellet
frightens no one. Caught, or with the maze cleared, the episode ends and
the next begins. Sight is (2r+1)² tiles, north up, three channels: wall,
pellet, ghost.

The exploring is smooth and random, as the paper's first-person mazes
were driven: on while the way ahead is open, at four steps in five; else
an open way, not back; and one step in twenty any way, a wall too.

## Stages

1. The maze alone (`-- 100000 1 0 0`): one episode, every one of the 300
   tiles he can reach stood on. Whether a map forms: the latent's leading
   principal components, how jagged a route is in it, a position probe,
   planning to a tile.
2. With pellets: whether they are kept (the paper's content that changes
   only when touched, as its resting cube).
3. With ghosts: what moves by itself (MotionJEPA saw LeWM lose Pong's
   ball), and planning around them.
4. Learning online; frightened ghosts.

`test/Integration/jepa_pacenv.test` runs `explore.ent` both ways and the
check.

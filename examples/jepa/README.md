# A world model of Pac-Man, JEPA style (begun)

The aim: a joint-embedding predictive world model (JEPA) whose encoder is
a spiking network in ent-lang, trained as the content–geometry paper
trains its Slow SVReg (Ren, Wang, Hoang, Kuang, LeCun 2026: no
stop-gradient, a sliced variance floor, slow channels, a gated residual
predictor), with the predictor, its losses and the planner's rollouts in
Mojo. What it is to show first: whether a map of the maze forms in the
latent from what Pac-Man sees around him and what he does, without ever
being told where he is.

Built so far: the environment and its data, the encoder, the predictor,
the training and the probes.

| file | what is in it |
|---|---|
| `pacenv.ent` | Pac-Man without window, sound or clock: a step is an action and its outcome; what he sees is the square of tiles around him |
| `explore.ent` | drives him at random and writes `pacman.bin` |
| `check/pacdata.py` | reads `pacman.bin` back and checks it against itself |
| `encoder.ent` | examples/snn_train's spiking network as a frame's encoder: latents out, dL/dz in, gradients by backpropagation through time |
| `check/encoder_grad.ent` | whether it learns the gradient it is given |
| `predictor.ent`, `predictor.mojo` | the gated residual predictor and the losses, in Mojo: loss and dL/dz back for a batch of latents, Adam on its own weights |
| `check/predictor_grad.ent` | whether its gradients are its loss's |
| `learn_map.ent` | the training: encoder and predictor batch by batch, then the held-out frames' latents to `latents.bin` |
| `spike_predict.ent`, `spike_predict_bptt.ent`, `spike_dopamine.ent`, `spike_data.ent` | a measure: a spiking predictor by itself on a trained encoder's latents (`check/pairs.py`), learned by e-prop, by backpropagation through time and by one number for all the hidden synapses |
| `check/probe.py` | whether the latents hold a map: position and map R², distance rank correlation, jaggedness |
| `check/pellets.py` | what the latents hold of the pellets in sight, and the place at the latent's scale and whitened |
| `check/ghosts.py` | what the latents hold of the ghosts in sight, and where they are in the next frame as the guess has it |
| `check/memory.py` | what is remembered of the pellets: one coming into sight in the guess of the next frame, one out of sight in the predictor's carried state |

```
tools/ent run examples/jepa/explore.ent -- [steps [seed [ghosts [pellets [radius [wander [limit]]]]]]]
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

## The encoder

A frame (one step's Sight) is shown to examples/snn_train's network for
`Run.steps` steps, each Sight bit an input unit firing every step while
on; the network starts each frame from rest, so a latent is of its frame
alone (the predictor has the history). Its readouts are the latent's
dimensions, z_k readout k's y averaged over the steps. A batch is runs
of frames that follow each other in an episode, drawn at random, and
goes through twice: forward, its latents written to `Latents`; then,
with dL/dz in `Grads` (the loss is the predictor's), forward again with
dL/dz_k / steps as readout k's error every step, and backwards through
the steps (bptt.ent): the synapses' and readouts' gradients summed for
Adam (learn.ent).

```
cd <a folder with pacman.bin>
tools/ent run -I examples/snn_train -I examples/jepa examples/jepa/check/encoder_grad.ent
```

For L = c . z with c at random, the readouts' biases and weights, in
which z is linear, get L's gradient (against difference quotients, to a
hundred-thousandth); the synapses, through spikes, only a surrogate's:
with the recurrent term left out e-prop's, computed forward, within a
millionth.

## The predictor

In Mojo (`predictor.mojo`, a device: `predictor.build` builds it with
examples/mojo/build.sh, Mojo from examples/mojo/setup.sh). From a run's
latents z_{t-h+1} .. z_t and the action a_t, for each t from h - 1 on:

    zhat_{t+1} = z_t + c * f(z_{t-h+1} .. z_t, e(a_t))

f a perceptron with one hidden layer (GELU), e the action's embedding,
c a gate a dimension from 0.1 (the paper's predictor is a block-causal
transformer; this is the small stand-in). The loss, with no
stop-gradient, as Slow SVReg's:

    L = mean_t |zhat_{t+1} - z_{t+1}|^2
      + lambda * mean_u max(0, 1 - std(z . u))^2
      + beta * mean_t |b_{t+1} - b_t|^2 / (2 tr Var b)

u directions at random, drawn anew each `draw`; b the last dimensions
(an eighth). The predictor gives the loss and dL/dz into `Grads`, which
the encoder learns from, and takes its own step of Adam
(`predictor_train`). In Float64 within, one thread, a fixed order.

```
cd <a folder with pacman.bin>
tools/ent run -I examples/snn_train -I examples/jepa examples/jepa/check/predictor_grad.ent
```

Its weights' gradients and the latents' against difference quotients
(the latents' moved in `Latents` on ent-lang's side, so the rows' layout
across the call is checked too): within a millionth of the largest.

With `predictor_state` the predictor has a memory, a carried state s (a
GRU over the frames' latents), which the perceptron reads beside its
window:

    s_t = GRU(s_{t-1}, z_t)
    zhat_{t+1} = z_t + c * f(z_{t-h+1} .. z_t, e(a_t), s_t)

at rest (nought) where an episode begins. A batch's gradient goes back
through its runs' frames; a run begins from the state the same run of
the batch before ended with (the runs then streams through the records,
`encoder.ent`'s `Streams`). See "A carried state" below.

## Training and probing

```
cd <a folder with pacman.bin>        (explore.ent -- 100000 1 0 0)
tools/ent build -I examples/snn_train -I examples/jepa examples/jepa/learn_map.ent -o learn_map
./learn_map [batches [seed [lambda [beta]]]]
python3 -m venv build/jepa/venv && build/jepa/venv/bin/pip install numpy
build/jepa/venv/bin/python examples/jepa/check/probe.py latents.bin
```

A batch (16 runs of 6 frames): forward, the predictor's step, backwards,
Adam for the encoder; 0.17 s on one core with 256 hidden neurons and 32
latent dimensions. The last 5000 records of pacman.bin are never drawn:
their latents are what the probes see. `./learn_map 0` is the untrained
control (one batch, both learning rates nought).

### The maze alone

pacman.bin of `explore.ent -- 100000 1 0 0`, the held-out 5000 frames
probed; 256 hidden neurons, 32 latent dimensions, lambda 10, beta 1. The
seed is the network's, the predictor's, the batches' and the directions'
(the data is the same).

| | position R² | map R² | distance ρ | jaggedness | participation ratio |
|---|---|---|---|---|---|
| untrained | 0.28 | −0.02 | 0.00 | 4.50 | 11.0 |
| seed 1, 1000 batches | 0.70 | 0.39 | 0.46 | 1.39 | 2.4 |
| seed 1, 8000 | 0.744 | 0.437 | 0.595 | 1.28 | 2.7 |
| seed 2, 8000 | 0.736 | 0.447 | 0.621 | 1.26 | 2.4 |
| seed 3, 8000 | 0.731 | 0.449 | 0.620 | 1.27 | 2.3 |

The loss falls most in the first 4000 batches (1.5, 1.0, 0.65, 0.55,
0.52 at 1000, 2000, 4000, 6000, 8000, seed 1); what the longer run adds
is mostly the order of far places (distance ρ). SVReg settles near
0.02 and the participation ratio stays near 2.5: the latent does not
go on narrowing. The hidden neurons fire 0.28 to 0.33 a step, 7 to 12
of 256 never. A linear readout gives three quarters of where he is,
though 280 of the 300 tiles look different at radius 3: the map is a
curved sheet of two or three dimensions more than a flat one. The
paper's map R² from a ResNet encoder is 0.6 to 0.9.

### What each part does

4000 batches, seeds 1 to 3, mean ± deviation; the rest as above. Run
with `./learn_map 4000 seed lambda beta residual stop dim`.

| | position R² | map R² | distance ρ | jaggedness | participation ratio |
|---|---|---|---|---|---|
| Slow SVReg (λ 10, β 1, gated residual) | 0.774 ± 0.024 | 0.436 ± 0.006 | 0.591 ± 0.018 | 1.27 ± 0.01 | 2.3 ± 0.1 |
| SVReg (β 0, plain predictor) | 0.625 ± 0.012 | 0.429 ± 0.002 | 0.586 ± 0.012 | 1.32 ± 0.01 | 2.0 ± 0.1 |
| SVReg + gated residual | 0.773 ± 0.028 | 0.436 ± 0.007 | 0.577 ± 0.020 | 1.29 ± 0.01 | 2.4 ± 0.1 |
| SVReg + slowness | 0.671 ± 0.010 | 0.425 ± 0.006 | 0.582 ± 0.010 | 1.31 ± 0.01 | 2.0 ± 0.0 |
| stop-gradient (λ 0, plain) | 0.608 ± 0.052 | 0.011 ± 0.002 | 0.060 ± 0.029 | 3.68 ± 0.10 | 11.5 ± 1.5 |
| Slow SVReg, λ 1 | 0.690 ± 0.015 | 0.437 ± 0.006 | 0.618 ± 0.016 | 1.33 ± 0.03 | 1.8 ± 0.1 |
| Slow SVReg, λ 100 | 0.785 ± 0.018 | 0.428 ± 0.005 | 0.555 ± 0.004 | 1.38 ± 0.02 | 3.1 ± 0.1 |
| Slow SVReg, 64 dimensions | 0.786 ± 0.021 | 0.436 ± 0.004 | 0.586 ± 0.013 | 1.27 ± 0.00 | 2.1 ± 0.0 |

As the paper found: with stop-gradient where he is can be read (0.61)
but there is no map (map R² 0.01, distance ρ 0.06, a route jagged,
3.7). Without it, and with SVReg, the map comes whatever else is there.
What raises the content here is the gated residual predictor (position
0.63 to 0.77); the slowness adds 0.05 without it and nothing with it
(the paper: the slow channels for its cube, the gate for its pushed
block). λ trades the two: at 1 the best order of far places and the
least content and dimensions used, at 100 the reverse. 64 dimensions
change nothing.

The map R² stops near 0.43 for every variant without stop-gradient
because the map is of the rows: in the two leading components his row
is 0.92 (stop-gradient 0.05), his column nothing (−0.06), nor how far
from the middle column he is (0.01): the latent has not folded the maze
on its axis of symmetry. With all the dimensions the column is 0.59.
A first part of why: what is in the latent of his column is what his
sight holds of it (by the five nearest frames, 0.85 from the latents,
0.83 from the Sight bits themselves): at radius 3 the views along the
long corridors across the maze differ in few bits. At radius 5 the
Sight bits hold 0.95 of it, and Slow SVReg (seeds 1 to 3, 4000 batches)
then has the column in its latents (0.93 by the nearest frames), the
row laid out still better (0.99) and far places in better order
(distance ρ 0.756 against 0.591); but the column is still not in the
two leading components (−0.06): it is there at a small scale. A step
across moves the latent 0.6, a step up or down 2.1 (the sight's bits
change 31 and 49): the latent is a curve ordered by row
(`check/layout.py` draws it).

Not, or not only, SVReg's floor met by one large direction for all the
others: with a ceiling as well (`predictor_ceiling`; learn_map's 8th
argument), at 2, the variance is spread over five directions or so
(participation ratio 4.9 against 1.9) and position read better (0.84
against 0.78), but the column is still not in the leading six
components (0.13), a step across still 0.75 against 2.0, and far
places in worse order (distance ρ 0.50 against 0.76).

## Planning to a tile

`plan.ent`, after training when learn_map is given goals (its 9th
argument; the 10th 1 for the control of actions at random): he is put on
the goal to see it, then on a start 8 to 16 steps away through the maze,
by turns mostly across and mostly up or down; at each step every
sequence of four actions is guessed forward by the predictor
(`predictor_plan`, 256 a step), each costed by its guesses' squared
distance to the goal's latent summed over its steps, and he takes the
first action of the cheapest, sees, and plans again, for at most 40
steps. Radius 5, Slow SVReg, 4000 batches, seeds 1 to 3, 150 goals of
each kind:

| policy | across reached | up or down reached | way left across (of) | up or down (of) |
|---|---|---|---|---|
| actions at random | 4 | 0 | 11.6 (12.1) | 13.7 (12.8) |
| the untrained encoder | 2 | 0 | 12.1 (12.1) | 13.0 (12.8) |
| trained | 12 | 17 | 11.4 (12.1) | 10.4 (12.8) |

The latent says something of the way: the goals reached are reached in
10 to 13 steps. But he comes 2.4 steps nearer up or down and only 0.7
across, and most goals are not reached.

Why not, three ways:

- The guesses hardly drift (`predictor_drift`, on the held-out frames
  with the actions taken; learn_map says it when given goals): four
  steps on they are 1.2 from the frame there, against 26 for the guess
  of no change; the action taken guesses nearest of the four 0.93 of the
  time up or down, 0.56 across.
- With what a perfect model would give (`check/plan_oracle.py`, the
  moves as the maze makes them and a cost from where he is), the same
  planner reaches, of 150 each, across and up or down:

  | cost | horizon 4 | 8 | 16 |
  |---|---|---|---|
  | the way through the maze | 150, 145 | 150, 145 | 150, 145 |
  | the straight line (a flat map) | 101, 84 | 134, 117 | 149, 145 |
  | a column 0.29 of a row (as learned) | 62, 124 | 73, 135 | 101, 136 |

  (the misses with the way itself are a tie: by a goal without a wall
  to stand against, stepping on and off costs as standing still.)
- Where he stops: of the 40 steps of a goal not reached, 37.6 are into a
  wall; he stands on 2.3 tiles and never comes nearer than 11.7. Of the
  moves he learned from only 2.3% were blocked (the exploring policy
  takes an open way).

But that is how any planner of four steps misses here: the flat map's,
on the goals it misses, is 36 of 40 steps into a wall too (the goal
behind it, every way round farther first). With more walls met
(`explore.ent`'s 6th argument, `wander`, 30: 13.6% of the moves
blocked) the planner reaches no more (6 and 18). And with the moves as
the maze makes them, but the learned latent of each tile as the cost
(the encoder's geometry without the predictor), it reaches 20% across
and 70% up or down at horizon 4 (43% and 91% at 16): up or down as well
as a flat map; the predictor, in the planner's loop, loses most of it.

In the planner's loop (learn_map's 11th argument, warm: 2 plans the
same goals from a cold start, his history the start's frame again, and
a warm one, the frames of a way into it): the guess for the action
taken, against the frame then seen. Over seeds 1 to 3, cold and warm
alike (12 and 13 across, 17 and 17 up or down): the moves after the
first 1.1 from the frame (no change 4.3); but a step into a wall, where
nothing changes, 2.4: the model guesses a move into a wall moves him,
as far as a step, and the planner pushes on into it. The history he
starts with is not it.

With more walls met (wander 30) the guess into a wall is 0.94 from the
frame; with a blocked move's guess weighed more in the prediction loss
(learn_map's 12th argument, wall; the action + 4 tells the predictor it
was blocked) 0.19 at 5 times and 0.04 at 20: the model knows he does not
move into a wall. But he reaches no more (5 and 20, 4 and 18 of 150),
and still stands at a wall 35 to 37 of 40 steps: now because no way of
four steps looks nearer than standing, as with the flat map; and the
moves in the planner's loop are guessed worse (2.5 and 3.3 from the
frame, no change 3.8 and 4.1).

Looking further ahead does not help: at horizon 6 (learn_map's 13th
argument) the same models reach 7 and 18 of 150 (wall 1) and 6 and 20
(wall 5), against 6 and 18, 5 and 20 at 4; still 37 of 40 steps at a
wall. The oracle gained with the horizon because its moves were the
maze's; the predictor's, guessed from its own guesses, take the right
action nearest only 0.4 to 0.5 of the time across at four steps. The
predictor is what to better (trained on its own rollouts), not the
search.

### Not the same wall twice, and a learned distance

Two things tried on that (2026-12-01; seed 1, 300 goals, horizon 4
unless said):

- `tried` (learn_map's 16th argument): an action that did not move him
  is not planned first again until he has moved. What he sees says the
  move failed, whatever the predictor guessed.
- A distance head (`predictor_distance`; learn_map's 14th argument, its
  batches): a perceptron (32 whitened, 256, 256, 16) on the held-out
  frames' latents, the distance between two frames' embeddings to be
  the steps between them in the walk, pairs up to 24 steps apart, by
  the expectile 0.03 (towards the least of the times the walk took). No
  positions; the encoder and the predictor are not changed. The planner
  then costs a guess by it (`predictor_cost`).

| walk (`wander`), wall | as it was | tried | tried, the head | tried, the head, horizon 1 |
|---|---|---|---|---|
| 5, 1 | 27 | 95 | 48 | 50 |
| 30, 5 | 25 | 120 | 80 | 78 |
| 100, 1 | | 107 | 20 | 19 |

Actions at random with `tried`: 4. Without `tried` the head reaches 7 to 8
(wander 5) and 14 to 18 (wander 30, wall 5): he stands at the wall as before.

With the moves as the maze makes them, one step ahead, the head's
distance reaches 753 and 730 of about 960 goals (two seeds of the
head) where the latents' straight line reaches 271
(the prototype, on latents.bin: numpy, the same recipe): the latent
holds the way, and a distance can be learned from the walk alone. In
the planner's loop it loses to the straight line: the head has seen
only latents of frames, and the predictor's guesses are not those (a
move guessed in the loop is 2.4 to 4.8 from the frame then seen, a step
itself 3.4 to 5.5). With pellets on the same recipe reaches 281 of 1046
against 137.

What is left of a goal not reached with `tried`: of 40 steps 17 into a
wall and 17 back the way he came. A walk of actions all at random
(wander 100) does not better the predictor: a step on, the action taken
guesses nearest of the four 0.57 of the time across and 0.51 up or
down. A history of one frame (learn_map's 15th argument) neither (22 of
300 without `tried`). The predictor telling the four actions apart is
what to better next.

### The predictor taught on alone

What the guesses were worth, each of the four actions from each held-out
frame against the latent of the tile the maze would put him on
(`guesses.bin`, written when goals are asked for): the model of the
first walk guessed a move well (0.25 to 0.55 from the tile, a step
itself 2.5) and a blocked move as a move (2.1 from standing); the one
of wander 30 and wall 5 a blocked move well (0.15) and a move half way
(0.48 to 0.62 of a step of 1.05, nearest the right tile of his and its
neighbours 0.16 to 0.32 of the time). The predictor learns for 4000
batches while the encoder moves under it; so, after the encoder:

- `predictor_tune` (learn_map's 18th argument, its batches): the
  predictor alone on the latents of the last 24000 frames learned from,
  the encoder as it is. On the GPU with a 20th argument, the batch
  there (`predictor_tune_gpu`: Float32, a batch of 4096 frames 25 ms
  on an RTX 4050, a batch of 48 on one core 30 ms; its gradient is
  checked against the CPU's, 2 millionths apart).
- an output layer for each action (`predictor_layers`, the 17th
  argument), and the hidden layer's width (the 19th).

Goals of 300 with `tried`, horizon 4, seed 1 (walk, wall; the last
column with the distance head as the cost):

| predictor | 5, 1 | 30, 5 | 30, 5, the head |
|---|---|---|---|
| as it was | 95 | 120 | 80 |
| tuned, 20000 batches | 112 | 129 | |
| a layer an action | 96 | 128 | |
| both | | 144 | 120 |
| both, 1024 hidden | 139 | 158 | |
| both, 1024 hidden, 60000 batches | | 178 | 197 |
| both, 1024 hidden, 8000 batches of 4096 on the GPU | 142 | 171 | 193 |

With the last a move is guessed nearest the right tile 0.85 to 0.99 of
the time (0.93 to 1.00 on the first walk, where a blocked move is still
guessed 0.8 to 1.1 from standing). The head's distance now betters the
straight line (the flat map's planner with the maze's own moves reaches
185 of 300 at this horizon). What is left: of the 40 steps of a goal
not reached 22 to 24 go back the way he came, 11 into a wall, on 5
tiles; and across he reaches 66 of 150 where up or down 127.

### Not the same place again

Against the going back and forth the planner is told where he has been
since the goal was set (`predictor_visit`, the latent of each frame he
moved into), and a guess near one of them costs so many steps more for
each time he was there (`predictor_avoid`, learn_map's 21st argument).
Near is a squared distance in the latent: `predictor_steps` takes 0.36
of a small step's (the tenth in a hundred of the held-out frames'
steps), 0.043 where a step is 1.32, and the 22nd argument so many times
that. The same model each row (wander 30, wall 5, tried, 1024 hidden,
the GPU's tuning, the head's distance the cost; seed 1, 300 goals):

| near, times | charge, steps | goals | across of 150 | up or down of 150 | back the way he came, of 40 | tiles stood on |
|---|---|---|---|---|---|---|
| | 0 | 190 | 62 | 128 | 22.2 | 5.6 |
| 1 | 1 | 199 | 69 | 130 | 24.0 | 5.5 |
| 1 | 4 | 196 | 68 | 128 | 24.4 | 5.4 |
| 4 | 1 | 220 | 80 | 140 | 22.7 | 6.8 |
| 4 | 3 | 221 | 83 | 138 | 23.6 | 7.1 |
| 9 | 1 | 226 | 84 | 142 | 21.3 | 7.6 |
| 9 | 3 | 210 | 77 | 133 | 21.3 | 9.7 |
| 16 | 2 | 219 | 80 | 139 | 17.2 | 11.5 |

(The rows of near 1 are of a model with the head taught on the CPU,
193 without the charge.) At the first near, which is about what a
guess a step on is off by (0.053), 4 in a hundred of the guesses looked
at are charged and nothing changes; wider, he gets to more tiles and to
more goals, and widest to the most tiles but not the most goals: places
he has not been at are then charged too. Judged by the head's
embeddings instead of the latent (nearer than half a step) it charged
next to nothing. The straight line's cost with the charge at near 1:
172 where 171.

The model of seed 2 (near 0.065 where a step 1.36), the same rows: 171
goals without the charge; near 4 times 214 and 204, 9 times 226 and
222, 16 times 234 (97 across, 137 up or down; 12.7 of 40 steps back the
way he came, on 14.7 tiles). So the charge holds on another model, and
which near is best does not; eight seeds below say 16 to 25 times.

The head taught on the GPU as well (`predictor_distance_gpu`, with a
20th argument: batches of a 48th as many windows as the tuning's
frames, 85 where the CPU's 4; its gradient against the CPU's 0.4
millionths apart): loss 1.78 where 1.82, 190 goals where 193. More
windows a batch do not better it.

### All of it on the GPU

With learn_map's 20th argument above 0 (2026-12-02, an RTX 4050; Mojo
kernels in `predictor.mojo`, Float32, a thread a number) everything that
learns or searches is there:

- the batches (`encoder_gpu.ent`): the spiking encoder forward over a
  frame's steps and backwards through them, a batch's frames at once,
  the sight read from pacman.bin's bytes there; the predictor's step on
  the latents where the encoder left them (prediction, SVReg, slowness),
  dL/dz put where the encoder's way back reads it; Adam for both. One
  wait a batch. The weights come back into the synapses here and into
  the model when the batches are done, and the network here goes on with
  them (the frames for the tuning and the held-out ones are encoded
  here, as is every frame while planning);
- the predictor's tuning and the distance head, as above;
- the planner's search (`predictor_plan_gpu`): the tree a level at a
  time, then every guess costed at once (the head, the places been at),
  the costs summed along the sequences and the cheapest chosen here.

Each against what is here, on one batch (`check/encoder_fast.ent`,
`check/predictor_grad.ent`; millionths of the largest): the encoder's
latents 0.1, its synapses' gradient 0.6, its readouts' 0.4; the
predictor's step's loss 0.01, its weights' gradient 2, dL/dz 0.4; the
search's cheapest sequence's cost 0.4, the same action.

| | here, one core | on the GPU |
|---|---|---|
| a batch (96 frames; 1024 hidden in the predictor) | 240 ms, 88 in a hundred of it the encoder | 4.3 ms (47 with the predictor's step here) |
| the 4000 batches | 16 min | 17 s |
| a pass of 300 goals (horizon 4, the head, the charge) | 13 min and more | 35 s |
| the run of the last table's best row, start to end | 35 min and more | 5 min 10 s, 2 min 16 s with the tuning's layers as products (below) |

Of the 5 minutes 200 s are the tuning's 8000 batches of 4096 and 80 s
the head, the guesses' measures and the goals (the game and the encoder
a frame at a time here, the search there).

The tuning's layers as products of matrices (2026-12-02): MAX's kernel
library for Mojo (`linalg`, in the same install) has the product, and
with it a batch of 4096 frames is 5.5 ms where 25: the hidden layer, all
four actions' output layers, the way back and the two large gradients
are five products, what is between them still a thread a number
(`t_*_kernel`). The losses are the same to the six digits printed, the
gradient 2 millionths from the CPU's as before. Two things met: the
library's own `_matmul_gpu` multiplies in TF32 on this GPU (10 bits of
mantissa: the gradient a thousandth off), so the product is asked of its
cuBLAS entry (`linalg.matmul.vendor.blas`, whole f32; it needs
libcublas at run time); and one thread going through a whole batch a
thousand times over (the embeddings' gradient) was what the first try
spent its time in, slower than before, until the sums over the batch
were given a thread each. MAX's graph compiler is not used: it is asked
from Python and has no gradients, and the networks here are small.

The search there on the model learned here chooses as here: the sweep's
six passes reach 190, 220, 221, 226, 210 and 219 goals, the same. The
batches there do not give the same model (f32, other sums' order, and a
spike is a threshold): seed 1 with the charge (near 9 times, 1 step)
reaches 226 of 300 goals learned here, 235 with the encoder's batches
there and the predictor's step here, 217 with both there. So some 10
goals either way are what one seed tells apart, no more.

### Eight seeds

A run being two minutes now, the charge's sweep on eight seeds (the
model's first weights and its batches; the walk and the 300 goals the
same; all on the GPU, wander 30, wall 5, tried, the head's distance):

| near, times | charge | goals of 300, the eight | mean | deviation | across of 150 | back the way he came |
|---|---|---|---|---|---|---|
| | 0 | 180 150 177 161 172 174 187 137 | 167 | 17 | 53 | 21.4 |
| 4 | 1 | 214 207 229 194 208 220 214 183 | 209 | 15 | 76 | 20.3 |
| 4 | 3 | 213 217 231 201 213 220 212 161 | 209 | 21 | 79 | 21.2 |
| 9 | 1 | 217 225 233 202 228 226 214 193 | 217 | 14 | 80 | 17.1 |
| 9 | 3 | 210 229 237 198 227 224 207 189 | 215 | 17 | 81 | 16.2 |
| 16 | 2 | 221 236 238 208 234 227 224 213 | 225 | 11 | 87 | 14.0 |

The charge betters every seed, by 27 to 86 goals (58 on average at 16
times, where each of the eight has its most or all but its most: 8 more
than 9 times and a step on average, the least 1 and the most 20). A
model differs from another by 17 goals without the charge and 11 with
it. Between 1 step and 3 there is nothing to tell (2 goals, 4 either
way).

Wider still, the same eight:

| near, times | charge | goals of 300, the eight | mean | deviation | across of 150 | back the way he came | tiles stood on |
|---|---|---|---|---|---|---|---|
| 16 | 1 | 224 228 243 211 230 234 219 217 | 226 | 10 | 86 | 15.3 | 10.1 |
| 16 | 2 | 221 236 238 208 234 227 224 213 | 225 | 11 | 87 | 14.0 | 12.3 |
| 25 | 1 | 230 232 243 209 232 230 230 214 | 228 | 11 | 88 | 14.3 | 10.8 |
| 25 | 2 | 226 220 236 207 231 226 217 219 | 223 | 9 | 86 | 12.7 | 13.9 |
| 36 | 2 | 216 227 235 210 218 229 211 221 | 221 | 9 | 84 | 11.7 | 15.2 |
| 64 | 2 | 216 204 224 212 216 219 205 215 | 214 | 7 | 77 | 11.4 | 17.2 |

From 16 to 25 times it is level (226 to 228 with a step's charge, which
no eight seeds tell apart), and wider it falls: he goes back less and
stands on more tiles, but they are no longer the goal's, places he has
not been at being charged as well. learn_map's near is 16 by default (9 with `gpu`, see the apart term below).
The first sweep's 16 times and 2 steps came out the same again, seed
for seed.

### Goals where he can be

Every step of every goal traced (eight seeds, the charge at 16 times):
one across goal in eight began in the maze's closed pockets beside the
tunnel, open tiles that no episode comes to and no walk was ever in (5
of 155 reached; a guessed move there 35 from the frame then seen, where
0.2 on the tiles walked: what made the loop's guesses look a hundred
times worse than the held-out frames'). plan.ent now draws starts and
goals only where he can come to from where an episode begins
(check/plan_oracle.py always did). All the numbers above this are with
the pockets in, some 19 goals of 300 that could not be reached. The
eight seeds again, a step's charge:

| near, times | goals of 300, the eight | mean | deviation | across of 150 | up or down of 150 | back the way he came | tiles stood on |
|---|---|---|---|---|---|---|---|
| no charge | 191 160 187 169 175 181 198 142 | 175 | 18 | 61 | 114 | 21.9 | 4.8 |
| 4 | 226 217 242 205 216 232 225 194 | 220 | 15 | 87 | 133 | 20.4 | 7.9 |
| 9 | 231 236 245 212 239 239 225 203 | 229 | 15 | 92 | 137 | 16.5 | 10.4 |
| 16 | 238 239 255 221 238 248 230 228 | 237 | 11 | 97 | 140 | 14.0 | 11.8 |
| 25 | 245 244 256 218 243 245 243 227 | 240 | 12 | 100 | 140 | 12.9 | 12.6 |
| 36 | 243 241 244 223 238 252 234 243 | 240 | 9 | 98 | 142 | 12.3 | 13.3 |

The same shape: every seed bettered (by 32 to 86 at 16 times), level
from 16 to 36. Four goals in five reached, up or down 93 in a hundred,
across 65.

What is left across is not the way round a wall (a goal with a
straight way is missed as often as one without, 62 in a hundred reached
either). Two things:

- The distance. A head of the same recipe on the held-out latents
  (numpy), the moves the maze's, one step ahead with a charge for a
  tile stood on: 89 to 90 in a hundred across, 98 up or down (three
  seeds). A third of the gap is the distance's own.
- The predictor in the loop. How often he takes the move the maze has
  for best:

  | goal | the best move | taken | into a wall | back | another way |
  |---|---|---|---|---|---|
  | across | across | 0.60 | 0.18 | 0.11 | 0.11 |
  | across | up or down | 0.49 | 0.27 | 0.10 | 0.14 |
  | up or down | across | 0.72 | 0.15 | 0.07 | 0.05 |
  | up or down | up or down | 0.88 | 0.07 | 0.03 | 0.02 |

  He ends most often in the upright corridors (columns 6 and 18), where
  an across goal first wants a move up or down.

### Not into a wall he knows of

Half the steps into a wall are ones the predictor guessed right (the
guess within 0.1 of the frame he stood in). So: a first step guessed to
end within so much of where he is, is not planned first
(`predictor_still`; learn_map's 24th argument, in times the same-place
distance; its sweep 2 tries 0, 1, 2, 4, 8, 16 with the charge at 25
times). Eight seeds:

| still, times | goals of 300 | across of 150 | into a wall, of a missed goal's 40 steps |
|---|---|---|---|
| 0 | 240 | 100 | 11.5 |
| 1 | 235 | 98 | 7.7 |
| 2 | 219 | 90 | 5.4 |
| 4 | 188 | 72 | 4.0 |
| 8 | 139 | 47 | 2.9 |
| 16 | 92 | 33 | 2.2 |

Fewer walls and fewer goals: the walls are not the cause. A step across
hardly moves the latent: 0.59 squared the median and a quarter of them
under 0.3, where up or down 2.0 and one in a hundred under 0.3; a guess
is 0.2 off on average, and the same place at 16 times is within 0.3. A
move across in four cannot be told from standing, by the planner or by
the charge. (No two tiles are within 0.02 of each other: the encoder
tells every place apart, faintly along a row.)

### Frames he moved between, apart

So the encoder is taught it: a term in the loss that has two frames he
moved between (the action not blocked: his own sight says so, no
places) at least `margin`, squared, apart in the latent,
weight × max(0, margin − the squared distance), the mean over a batch's
pairs (`predictor_apart`; learn_map's 25th and 26th arguments, weight
and margin; in the GPU's batches only, an error without `gpu`; the
batch's line says it last). Its check is not the CPU's batches but its
own form in f64 (`apart_here`), and that against differences of it: at
a margin 9 of the batch's 18 pairs are short of, the GPU's dL/dz 0.4
millionths from it, the loss 0.06, it from the differences 0.0007
(check/encoder_fast.ent). Seed 1, weight 1 and margin 1: a step across 1.61 squared at
the median where 0.59 (a tenth of them under 0.87 where 0.11), up or
down 1.97 as before; a guess a step on 0.033 from the frame where
0.053. A small step being larger, the charge's near in times of it is
less (sweep 3: 0.5, 1, 2, 4, 9, 16 times). Seed 1, each at its best
near: weight 1, 273 of 300; 3, 281; 10, 277; 10 and margin 2, 275;
without the term 245.

Eight seeds, weight 3 and margin 1, the charge a step:

| near, times | goals of 300, the eight | mean | deviation | across of 150 | up or down of 150 | back the way he came |
|---|---|---|---|---|---|---|
| 0.5 | 256 250 238 228 239 239 244 217 | 239 | 12 | 101 | 138 | 18.1 |
| 1 | 264 259 252 246 258 254 249 236 | 252 | 9 | 110 | 142 | 15.1 |
| 2 | 273 268 272 261 274 266 262 255 | 266 | 7 | 120 | 146 | 11.4 |
| 4 | 275 281 285 267 280 264 269 266 | 273 | 8 | 126 | 148 | 8.5 |
| 9 | 281 280 287 274 276 276 274 272 | 278 | 5 | 129 | 149 | 6.4 |
| 16 | 265 273 268 267 263 272 255 258 | 265 | 6 | 119 | 146 | 6.9 |

278 of 300 where 240 without the term (each seed 31 to 56 more):
across 86 in a hundred where 67, up or down 99 where 93, and a seed
from another by 5 goals where 12.

    learn_map 4000 1 10 1 1 0 32 0 300 0 0 5 4 2000 3 1 1 8000 1024 4096

These are what `gpu` given alone has: the charge a step, near 9 times,
the term's weight 3 and margin 1 (without `gpu` no charge, near 16, no
term; each is what is given when it is given, 0 for none).

Adding that check gave the distance head a loss of 3.26 where 1.78, and
135 goals where 281, with the term's weight 0 as well: head_gpu handed
its frames to the GPU by a pointer and did not use the list again, and
a list is given back after its last use, here before the copy was
made. What the head learned from hung on what else had been allocated;
until then it had been the frames. The lists so handed over (the
head's, the tuning's, the search's weights) are now held until the copy
is made (`held`).

### With pellets (stage 2, begun)

Pellets in, no ghosts: an episode ends only with the maze cleared, so
of a walk of 100000 steps the median frame has 18 of 244 pellets left.
`explore.ent`'s 7th argument, `limit`, cuts an episode after so many
steps (pacenv's `Env.limit`, the record's bit 6): at 1000 the median is
141 left, a pellet in sight in 85 of a hundred frames.

    explore.ent -- 100000 1 0 1 5 30 1000
    learn_map 4000 1 10 1 1 0 32 0 300 0 0 5 4 2000 3 1 1 8000 1024 4096
    python3 examples/jepa/check/pellets.py .

Seed 1, the goals as before (300, in the maze without pellets, which
the cut walk seldom shows: the held-out frames' numbers are the fair
ones). `check/pellets.py`: fit on the first half of the held-out frames,
scored on the second, where 0.90 of the frames are on a tile the first
half has; whitened is every direction of the latent scaled to the same
variance.

| walk, and what is changed | goals of 300 | nearest frame of his tile | whitened | his column from five nearest | whitened | pellets' count R² | a tile with a pellet said so |
|---|---|---|---|---|---|---|---|
| no pellets | 281 | 0.90 | 0.90 | 0.90 | 0.91 | | |
| pellets, till cleared | 197 | 0.81 | 0.87 | 0.69 | 0.81 | | 0.00 |
| pellets, cut at 1000 | 77 | 0.63 | 0.87 | 0.13 | 0.76 | 0.65 | 0.13 |
| no apart term | 37 | | | −0.10 | | | |
| apart 10 | 96 | | | 0.16 | | | |
| apart 10, margin 3 | 88 | 0.77 | 0.90 | 0.30 | 0.80 | | |
| lambda 30 | 85 | 0.49 | 0.85 | 0.17 | 0.73 | | |
| lambda 100 | 99 | 0.49 | 0.87 | 0.41 | 0.78 | | |
| 64 dimensions | 19 | 0.36 | 0.77 | −0.20 | 0.40 | 0.91 | 0.16 |
| 64 dimensions, apart 10 | 22 | | | −0.15 | | | |

The pellets are not kept, and the map is hurt. Of the latent's variance
(32 dimensions, the cut walk) the tile he stands on explains 0.97, the
pellets in sight 0.007 more, the slow eighth no other; the count read
from the latent is mostly the place's (where less was eaten). Three
directions have 0.99 of the variance, his row two of them. His place is
still there: whitened, the nearest frame is of his tile nearly as often
as without pellets (0.87 where 0.90), but at the latent's own scale,
which a distance has, 0.63, a frame with a pellet in sight 0.60 where
one without 0.81. Neither a wider latent (which goes to the pellets and
loses the place whitened as well; its loss 2.8 at the end where 1.3, so
not as far trained), nor the apart term stronger, nor SVReg's weight
mends it. A pellet coming into sight at the edge is there or not by
what he ate long before, which a frame's encoder and a predictor of
three frames cannot know: to the loss it is noise, and what is not kept
out is as large as a step across.

(encoder.ent's Latents and Grads hold twice as many rows: 64 dimensions
of the tuning's 24000 frames did not fit.)

### What he eats, read from the latent

Something to make the pellets worth keeping: a head that reads from a
frame's latent whether its action eats one (`predictor_eat`, learn_map's
27th argument its weight; a row of weights an action, the cross-entropy
the mean over a batch's frames; in the GPU's batches, the encoder
learning from it; the batch's actions carry bit 16 where the step ate).
`check/encoder_fast.ent` has its gradient against the form here and
that against differences. The cut walk, seed 1, batches of 16 runs of 6
frames as before:

| eat | said of the steps that ate | of the others | goals of 300 | nearest frame of his tile | whitened | pellets' share of the variance | the predictor alone, at the end |
|---|---|---|---|---|---|---|---|
| 0 | | | 77 | 0.63 | 0.87 | 0.007 | 0.37 |
| 1 | 0.36 | 0.12 | 67 | 0.51 | 0.84 | | |
| 5 | 0.77 | 0.04 | 49 | 0.48 | 0.75 | 0.06 | 0.46 |

The pellets beside him can be held, and the map pays for it: what the
head asks for is in the latent at the place's cost, and the predictor's
loss is larger, a pellet being there or not by what it cannot know.

How much could be known: of the pellet tiles that come into sight with
a step (2.3 a step, a pellet still on 0.48 of them) he has seen 0.12 in
the last 3 steps, 0.34 in 8, 0.51 in 16, 0.64 in 32, 0.75 in 64, 0.82
in 128, 0.87 in 256, 0.92 in 1000. A first try at a memory was the
predictor's history made longer (the 15th argument; a run then of the
history and three frames, so that the batches grew with it, which the
next section finds to matter by itself): the predictor's loss alone at
the end 0.26 at 8 frames, 0.17 at 16, 0.20 at 32 where 0.37 at 3, with
the head at 5 0.25 at 16 and 0.19 at 32 where 0.46; the place as it was
(the nearest frame of his tile 0.61 to 0.67, whitened 0.86; with the
head 0.49, 0.76 to 0.80). A window is not a memory, and those runs were
not a test of one.

### A carried state

A memory in the predictor (`predictor_state`, learn_map's 28th argument
its units): a GRU over the frames' latents, s_t = GRU(s_{t-1}, z_t),
which the perceptron's hidden layer reads beside its window and the
action. It is at rest at a frame that begins an episode, and the guess
of that frame counts nothing.

- **The batches.** Runs of 64 frames (the 29th argument), a batch's
  gradient going back through all of them and into the encoder. A run
  begins from the state the same run of the batch before ended with:
  the runs are streams through the records (`encoder.ent`'s `Streams`),
  so the state is carried through whole episodes, as it is when the
  held-out frames are guessed. In one of 8 batches (the 31st argument)
  a stream begins again anywhere with the state at rest, which is how
  the planner begins a goal.
- **The check.** `check/predictor_grad.ent`: the state's weights and
  dL/dz through it against difference quotients, 0.001 and 0.03
  millionths of the largest, the runs begun from states at random.
  `check/encoder_fast.ent`: the GPU's step against the one here, the
  runs begun from the states a batch before left and two frames
  beginning an episode: the perceptron's gradient 0.8 millionths off,
  the state's weights' 6, dL/dz 0.4.
- **Tuning.** `tune` is so many more batches of the same with the
  encoder as it is (2000 here; without a state 8000 batches of the
  predictor alone as before).
- **The planner.** Every node of its search has a state, its parent's a
  step on by the latent guessed for it (on the GPU as here: the same
  action, the cost 0.004 millionths apart); his own goes a step on with
  every frame he sees (`predictor_observe`), from rest at a goal's
  start.
- **Goals in a maze with pellets** (the 30th argument; 2: both mazes).
  All pellets laid out again for each goal, an episode's beginning; he
  eats on his way, so the goal as he comes to it is not quite the goal
  he was shown.

```
learn_map 4000 <seed> 10 1 1 0 32 0 300 0 0 5 4 2000 3 1 1 2000 1024 4096 1 9 0 0 3 1 <eat> 256 64 2 8
python3 examples/jepa/check/memory.py .
```

The cut walk, seeds 1 to 3, the mean (and the least and most). A guess's
error is its squared distance from the frame, as a share of the guess
of no change (the latent's scale is not the same from run to run), on
the held-out frames; `runs x frames` is a batch:

| | runs x frames | a step guessed | 4 steps | goals of 300 | in the maze with pellets | nearest frame of his tile | whitened | his column from five |
|---|---|---|---|---|---|---|---|---|
| no state | 16 x 6 | 0.22 | 0.16 | 77 (77 to 78) | 54 (51 to 55) | 0.62 | 0.87 | 0.18 |
| no state (seed 1) | 171 x 6 | 0.043 | 0.029 | 129 | 120 | 0.86 | 0.87 | 0.63 |
| no state | 16 x 64 | 0.076 | 0.050 | 122 (115 to 134) | 115 (99 to 125) | 0.87 | 0.89 | 0.61 |
| state of 256 | 16 x 64 | 0.030 | 0.018 | 160 (151 to 175) | 160 (138 to 171) | 0.90 | 0.89 | 0.64 |
| no state, eat 5 | 16 x 6 | 0.39 | 0.29 | 67 (49 to 82) | 20 (15 to 27) | 0.49 | 0.77 | 0.02 |
| no state, eat 5 | 16 x 64 | 0.115 | 0.104 | 88 (84 to 94) | 33 (28 to 40) | 0.69 | 0.79 | 0.16 |
| state of 256, eat 5 | 16 x 64 | 0.044 | 0.074 | 107 (88 to 121) | 45 (31 to 61) | 0.72 | 0.80 | 0.15 |

And of the pellets (`check/pellets.py`, `check/memory.py`; balanced: the
mean of how often what is there is said there and what is not, not; a
half is a guess):

| | pellets' count R² | a tile with a pellet said so | a tile coming into sight, from the guess | from the frame's own latent | a pellet out of sight, from the state | from the latent | the head: steps that ate | the others |
|---|---|---|---|---|---|---|---|---|
| no state, 16 x 6 | 0.74 | 0.14 | 0.55 | 0.56 | | 0.66 | | |
| no state, 16 x 64 | −0.16 | 0.08 | 0.52 | 0.52 | | 0.64 | | |
| state of 256 | −0.09 | 0.09 | 0.53 | 0.53 | 0.63 | 0.63 | | |
| no state, eat 5, 16 x 6 | 0.76 | 0.22 | 0.58 | 0.60 | | 0.66 | 0.78 | 0.04 |
| no state, eat 5, 16 x 64 | 0.60 | 0.21 | 0.57 | 0.58 | | 0.65 | 0.93 | 0.012 |
| state of 256, eat 5 | 0.57 | 0.22 | 0.57 | 0.57 | 0.64 | 0.65 | 0.99 | 0.002 |

(A pellet out of sight is still there on 0.61 of the tiles; from the
steps the episode has gone alone it is read at 0.69.)

What it says:

- **The size of a batch mended the map, not the memory.** 1024 frames a
  batch where 96, in runs of 64 or of 6 alike: the nearest frame is of
  his tile at the latent's own scale 0.87 where 0.62, his column 0.61
  where 0.18, the goals 122 where 77. And the pellets are then not in
  the latent at all (their count not read from it, where at 96 frames
  it was at 0.74, mostly by the place): it seems that what hurt the
  map was the little of them that 96 frames a batch let in.
- **The state betters the guesses and the plans.** A step guessed at
  0.030 of no change where 0.076, four steps 0.018 where 0.050; 160
  goals where 122, every seed above every seed without (151 to 175,
  115 to 134), the same in the maze with pellets. Without pellets the
  same setup at 96 frames a batch reaches 278.
- **It does not keep the pellets.** A pellet out of sight is read from
  the state no better than from the latent (0.63), and worse than from
  a count of the steps; a tile coming into sight is guessed as well as
  a coin does. Nothing asks for them: the loss is of the latent, the
  latent has none, and the state is of the latents.
- **The head is learned, and that is not enough.** With the state it
  says a step eats at 0.99 and 0.002: the pellets beside him are in the
  latent. It needs no memory for those (the next frame's are in sight
  now), the map pays as before (0.72 where 0.90), and in the maze with
  pellets the goals fall to 45: a goal's latent has the pellets he will
  have eaten when he comes to it.

So whether a memory makes the pellets predictable enough to be kept is
not settled by this: for that the pellets at the edge of his sight have
to be asked for, which the head does not do.

### Every pellet in sight, read from the latent

A head that does ask (`predictor_see`, learn_map's 33rd argument its
weight): a row of weights a tile of his sight reads from the frame's
latent whether a pellet is on it, the cross-entropy the mean over a
batch's frames and the tiles, the encoder learning from it. Its
gradient is checked as the eat term's is (`check/encoder_fast.ent`, on
the walls, the walk there having no pellets: the weights' 0.16
millionths from the form here, dL/dz 0.38 from differences). Its dL/dz
is a kernel of its own: with its arguments joint_gz_kernel had 33, and
then trained wrongly with the weight at 0 too, a print on the host
before it mending it; with 29 it is right.

```
learn_map 4000 <seed> 10 1 1 0 32 0 300 0 0 5 4 2000 3 1 1 <tune> 1024 4096 1 9 0 0 3 1 0 <state> 64 2 8 16 <see>
```

The cut walk, 16 runs of 64, seeds 1 to 3, the mean (and the least and
most); balanced as above:

| | a tile with a pellet said so | a tile coming into sight, from the guess | from the frame's own latent | from the latent before the step | a pellet out of sight, from the state | a step guessed | 4 steps | nearest frame of his tile | goals of 300 | in the maze with pellets |
|---|---|---|---|---|---|---|---|---|---|---|
| no head, no state | 0.08 | 0.52 | 0.52 | 0.52 | | 0.076 | 0.050 | 0.87 | 122 | 115 |
| no head, state of 256 | 0.09 | 0.53 | 0.53 | 0.53 | 0.63 | 0.030 | 0.018 | 0.90 | 160 | 160 |
| see 10, no state (seed 1) | 0.30 | 0.61 | 0.64 | 0.60 | | 0.13 | | 0.50 | 88 | 72 |
| see 10, state (seed 1) | 0.38 | 0.64 | 0.68 | 0.60 | 0.66 | 0.028 | | 0.61 | 100 | 95 |
| see 100, no state | 0.71 (0.70 to 0.71) | 0.75 (0.74 to 0.76) | 0.84 | 0.66 | | 0.044 | 0.118 | 0.55 | 10 | 49 |
| see 100, state | 0.72 (0.72 to 0.73) | 0.77 (0.76 to 0.78) | 0.85 | 0.67 | 0.66 | 0.023 | 0.058 | 0.56 | 10 | 52 |
| see 100, 64 dimensions, no state (seed 1) | 0.80 | 0.78 | 0.89 | 0.69 | | 0.043 | | 0.58 | 5 | 57 |
| see 100, 64 dimensions, state (seed 1) | 0.82 | 0.81 | 0.90 | 0.68 | 0.65 | 0.021 | | 0.59 | 11 | 39 |

- **Asked for, the pellets are kept**: a tile with a pellet is said so
  at 0.71 where 0.08, their count read at R² 0.91.
- **And partly guessed**: a tile coming into sight is read from the
  guess at 0.75, from the latent before the step at 0.66 and from the
  frame's own, which has seen it, at 0.84: the predictor has half of
  what there is to have, and has it without a state, from the place
  (where pellets mostly are still).
- **The state adds little to that**: 0.77 where 0.75 (seeds 0.76 to
  0.78, 0.74 to 0.76), the head in training saying 0.84 to 0.85 of the tiles with a
  pellet where 0.73 to 0.74, a step guessed at half the error. And a
  pellet out of sight is read from the state at 0.66, as from the
  latent and under the 0.69 of a count of the steps: it does not keep
  which he has eaten. In 4000 batches of runs of 64 a GRU over the
  latents has not learned to hold a pellet by its place.
- **The map pays in full**: the nearest frame is of his tile at 0.55,
  10 goals of 300 in the empty maze (whose frames are now far from any
  it has seen with meaning) and 50 in the maze with pellets. 64
  dimensions keep more pellets (0.80) and no more of the place.

So the pellets can be had or the map, not both in one latent by these
means; and a memory that would make the pellets a thing guessed rather
than a surprise is not what this state became.

### The latent in two parts

Whether they hold apart when given dimensions of their own
(`predictor_split`, learn_map's 34th argument): the latent's first so
many are the place's, which the apart term measures and moves alone,
and the see head reads from the rest alone; the prediction, SVReg and
the slowness are of all as before, and so is the planner's distance.
`check/encoder_fast.ent` has both terms so against the forms here;
`check/pellets.py <folder> <place>` says of each part alone what it
holds. Seed 1, 16 runs of 64, a state of 256 but where said:

| see | place + rest | the place's alone: nearest frame of his tile | a tile with a pellet said so | the rest alone: said so | nearest frame of his tile | goals of 300 | in the maze with pellets |
|---|---|---|---|---|---|---|---|
| 10 | 32, no split | 0.61 | 0.38 | | | 100 | 95 |
| 10 | 16 + 16 | 0.77 | 0.15 | 0.20 | 0.48 | 79 | 72 |
| 30 | 16 + 16 | 0.71 | 0.22 | 0.37 | 0.47 | 33 | 51 |
| 100 | 32, no split | 0.57 | 0.73 | | | 10 | 49 |
| 100 | 16 + 16 | 0.65 | 0.24 | 0.49 | 0.48 | 14 | 40 |
| 100 | 24 + 8 | 0.68 | 0.36 | 0.27 | 0.39 | 6 | 39 |
| 100 | 32 + 32, no state | 0.65 | 0.42 | 0.65 | 0.54 | 9 | 33 |
| 100 | 32 + 32 | 0.65 | 0.43 | 0.66 | 0.56 | 11 | 19 |

The place's part is more of the place than the whole latent was (0.77
where 0.61 at 10, 0.65 where 0.57 at 100) and far from the 0.90 of no
head; the pellets are in it too, and the place in the rest: what joins
the two parts, the prediction and SVReg, is of all dimensions, and one
encoder makes both. The more the pellets are asked for, the less place
is left in either part. One seed, and the planner not told of the
parts; nothing here says more seeds would turn it.

### Two encoders in one

What does hold them apart: the encoder itself in two parts
(`encoder_gpu.ent`'s `Parts`, learn_map's 35th argument the neurons of
the first). The first 128 hidden neurons see the walls alone (a tile's
first channel) and one another, and the place's dimensions are read
from them alone; the other 128 see all of the frame and all neurons,
and the other dimensions are read from them alone. It is a mask: a
weight not allowed is nought and is not learned (the readouts' too
now, enc_grad_kernel). So the place's dimensions are of the walls
around him and of nothing else, whatever the losses ask. The predictor,
its state and the losses are of the whole latent as before; the
planner's distances are of the place's dimensions alone (the distance
head's whitening has the others as if they never changed, and the
places been at are compared in the first): `predictor_split` says so.

```
learn_map 4000 <seed> 10 1 1 0 32 0 300 0 0 5 4 2000 3 1 1 <tune> 1024 4096 1 9 0 0 3 1 0 <state> 64 2 8 16 <see> 16 128
python3 examples/jepa/check/pellets.py . 16
```

The cut walk, 16 runs of 64, seeds 1 to 3, the mean (and the least and
most); 16 + 16 dimensions:

| | the place's alone: nearest frame of his tile | a tile with a pellet said so | the rest alone: said so | the whole latent: said so | a tile coming into sight, from the guess | a step guessed | goals of 300 | in the maze with pellets |
|---|---|---|---|---|---|---|---|---|
| one encoder, no head, state (above) | 0.90 (whole) | | | 0.09 | 0.53 | 0.030 | 160 (151 to 175) | 160 (138 to 171) |
| one encoder, see 100, state (above) | 0.56 (whole) | | | 0.72 | 0.77 | 0.023 | 10 | 52 |
| two, no head, state | 0.91 | 0.05 | 0.02 | 0.09 | 0.53 | 0.023 | 271 (257 to 285) | 270 (258 to 286) |
| two, see 100, no state | 0.91 | 0.04 | 0.48 | 0.57 | 0.71 | 0.041 | 171 (149 to 206) | 175 (159 to 201) |
| two, see 100, state | 0.91 | 0.04 | 0.50 | 0.58 | 0.73 | 0.022 | 181 (143 to 220) | 185 (150 to 220) |
| two, see 100, state, 32 + 32 (seed 1) | 0.91 | 0.05 | 0.65 | 0.71 | 0.78 | 0.019 | 196 | 201 |

- **The place and the pellets are both there.** The place's part is
  the map as well as it has been on this walk (0.91, his column from
  five 0.69 to 0.82) with no pellets in it (0.04), and the rest has
  them (0.50; 0.65 with 32 dimensions).
- **And he plans by it**: 181 goals of 300 with the pellets kept, where
  one encoder had 10, and as many in the maze with pellets.
- **Without the head it is the best on this walk**: 271 goals where one
  encoder had 160, the walls' neurons having nothing else to say. With
  the planner on the whole latent (seed 1) the head's runs had 49 and
  67 goals where 181 and 149: the pellets in the distance was the rest
  of the harm.
- **Keeping the pellets still costs goals** (181 where 271), by the
  predictor: four steps guessed at 0.067 of no change where 0.014, the
  place's dimensions guessed in one perceptron with the pellets'.
- **The state as before**: a step guessed at half the error, a tile
  coming into sight 0.73 where 0.71, the goals within what seeds differ
  by; a pellet out of sight read from it at 0.66, under the count of
  the steps.

The predictor in two parts as well (`predictor_own`, learn_map's 36th
argument: its first so many hidden units read the place's dimensions of
the window and the action and nothing else, no state, and the place's
dimensions are guessed from them alone; a mask put on after every
step, `own_mask_kernel`) does not give the goals back. 512 of its 1024
units the place's, seeds 1 to 3 with see 100: 154, 94 and 196 goals
where 181, 143 and 220, the same count in both mazes now (what he
plans by knows nothing of the pellets); with no head (seed 1) 198 where
285; 32 + 32 dimensions (seed 1) 139 where 196. In the planner's loop a
move is guessed no nearer with the head (0.91 from the frame either
way) and farther without (0.20 where 0.035), and he walks into walls
more. The place is guessed better from all of the latent and the state
than from itself.

## With ghosts

Stage 3 begun: the same walk with the four ghosts (`explore.ent --
100000 1 1 1 5 30 1000`; 1144 episodes, all but the last caught, 87
steps an episode). A ghost is in sight in 0.18 of the frames, on 0.006
of the tiles he can see, and of the tiles with a ghost in the next
frame 0.87 had none in this: they move nearly every step.
`check/ghosts.py <folder> [place]` reads a tile's ghost from the latent
by a linear readout a tile, the frames with a ghost counting as much in
all as those without (balanced as above; a half is a guess), now and in
the next frame from the guess of it.

The see head reads any of a tile's three channels (learn_map's 37th
argument: 2 the ghosts), and a tile with the bit can count many times
one without (`predictor_see_up`, the 38th): a ghost is on so few tiles
that the head else says none anywhere (weight 100: a ghost said so
0.005; the latent then has whether any is in sight at 0.57 to 0.74, and
at weight 1000 a tile's at 0.85 to 0.89). The check has the term so
(`check/encoder_fast.ent`, 3 times). Two encoders of 16 + 16
dimensions and 128 + 128 neurons, 16 runs of 64, seeds 1 to 3 (one
where one number):

```
learn_map 4000 <seed> 10 1 1 0 32 0 300 0 0 5 4 2000 3 1 1 <tune> 1024 4096 1 9 0 0 3 1 0 <state> 64 2 8 16 100 16 128 0 2 100
python3 examples/jepa/check/ghosts.py . 16
```

| | a tile's ghost, now | in the next frame, from the guess | from the latent before the step | from the next frame's own | of the ghosts come to a tile, the guess has | a step guessed | nearest frame of his tile | goals of 300 | in the maze with pellets |
|---|---|---|---|---|---|---|---|---|---|
| no head, state (seed 1) | 0.57 | 0.57 | 0.55 | 0.57 | 0.32 | 0.12 | 0.92 | 213 | 216 |
| see 100 x 100, no state | 0.95 | 0.71 (0.71 to 0.73) | 0.67 | 0.95 | 0.45 (0.43 to 0.47) | 0.70 (0.67 to 0.75) | 0.81 | 154 (143 to 160) | 153 |
| see 100 x 100, state of 256 | 0.95 | 0.76 (0.75 to 0.77) | 0.66 | 0.95 | 0.53 (0.53 to 0.54) | 0.33 (0.30 to 0.37) | 0.81 | 159 (143 to 169) | 162 |
| see 1000 x 100, no state (seed 1) | 0.96 | 0.69 | 0.63 | 0.96 | 0.42 | | 0.78 | 48 | 64 |
| see 1000 x 100, state (seed 1) | 0.97 | 0.71 | 0.63 | 0.97 | 0.46 | | 0.78 | 34 | 45 |

- **Unasked the ghosts are not kept**, as the pellets were not; asked,
  a tile's ghost is in the latent at 0.95, in the dimensions that are
  not the place's (the place's alone 0.57).
- **Where they go is guessed in part**: the next frame's ghosts are
  read from the guess at 0.76, from the latent before the step at 0.66
  (no ghost moved, as his sight has it: 0.56) and from the frame itself
  at 0.95.
- **The state has work here**: 0.76 where 0.71 on every seed, of the
  ghosts come to a tile 0.53 where 0.45, a step guessed at half the
  error. Which way a ghost goes is not in a frame.
- **The map and the goals pay some** (0.81 where 0.92; 159 goals where
  213), the ghosts being much of what the latent has (a step of no
  change four times as large). The goals are planned to in mazes
  without ghosts as yet; the walk's short episodes are a walk of the
  maze's middle mostly, which by itself has 213 goals where the cut
  walk had 271.

### Planning with the ghosts after him

`plan.ent`'s goals with ghosts (learn_map's 39th argument, `Goals.ghosts`):
as he is put on the start, the ghosts (the 44th: how many of the four)
are put on tiles 4 to 12 steps from it through the maze, out and
chasing; none is there when he is shown the goal; a goal ends when one
catches him. Three walkers that are no model say what the test can
show (300 goals; reached, caught):

| ghosts | actions at random | the shortest way, knowing of no ghost | the shortest way, a step costing 10 more for each ghost within two of where it takes him |
|---|---|---|---|
| 1 | 0, 280 | 230, 70 | 287, 0 |
| 2 | 0, 292 | 202, 98 | 240, 39 |
| 4 | 0, 296 | 159, 141 | 184, 94 |

(`random` 2 and 10.) With four even knowing where they are buys
little; with one it is all of it.

What the planner can be charged, each in steps for a tile the see head
says has a ghost, the odds as they are (the head's offset less the log
of predictor_see_up's weight; without that it says a ghost near him
where none is, 1.1 tiles of 13, and the cost is noise):

- `predictor_flee` (the 40th argument, within the 41st steps of his
  own tile): in each guess of a plan, on the GPU's search too.
- `predictor_wary` (the 45th): in the frame he sees now, a first step
  charged for the tiles near where it takes him.

And a term in training, `predictor_fore` (the 42nd its weight): the
head as it is reads the next frame's tiles from the guess of it, and
the predictor learns from what that is off by, the encoder too through
the frames guessed from, or with `late` (the 43rd) the predictor alone
in tune's batches. The GPU's step has it as the model's loss here does
(`check/encoder_fast.ent`: the weights' gradient 1.9 millionths off).

Seed 1 only, the model of the table above with the state (see 100 x
100), 300 goals with ghosts after the usual passes (reached, caught):

| | goals without ghosts | in the maze with pellets | the next frame's ghosts from the guess | 4 ghosts, nothing charged | flee 5, 15, 50 (reached) | 1 ghost, nothing charged | flee 5, 15, 50 |
|---|---|---|---|---|---|---|---|
| as above | 169 | 180 | 0.76 | 42, 253 | 34, 31, 35 | 103, 187 | 104, 104, 106 |
| horizon 5 | 177 | 182 | | 48, 245 | (15:) 35 | | |
| fore 100 | 56 | 62 | 0.84 | 11, 285 | 17, 18, 20 | | |
| fore 10 | 69 | 81 | 0.77 | 25, 263 | 15, 16, 12 | | |
| fore 100, late | 148 | 175 | 0.79 | 42, 256 | 34, 35, 34 | 91, 194 | 87, 89, 84 |
| fore 1000, late | 139 | 156 | 0.83 | 35, 261 | 30, 30, 26 | | |
| no head (ghosts not kept) | 213 | 216 | 0.57 | 109, 189 | | | |

wary 20, 60, 200: with 4 ghosts 51, 50 and 37 reached where 42 (caught
243, 237, 254 where 253), with 1 ghost 110, 110 and 105 where 103
(caught 177, 170, 171 where 187).

- **Charging the guesses does not keep him from the ghosts.** With a
  ghost within two steps of him the head counts 0.73 tiles in the frame
  he sees and 0.41 in the guess of it; charged 50 a tile, 0.09 in the
  guess of the plan he took. Of 256 plans one's guess has no ghost, and
  that one is taken: the guessed ghosts are not bound to what he does.
- **Guessing them better does not mend it**: with the term in training
  the next frame's ghosts are read from the guess at 0.84 where 0.76,
  and the charge then helps a little where it hurt (11 to 20 reached),
  but the encoder learning from the term costs the plans without
  ghosts two thirds (the frames move further apart in the latent, 21
  squared a step where 13); the predictor alone learning from it keeps
  them and the charge does nothing again.
- **Charging what he sees helps a little** (caught 170 where 187 with
  one ghost), far from the walker that knows (0).
- **He is caught mostly for being slow.** One ghost catches him 187
  times of 300 and the shortest way's walker, as blind to it, 70: he
  takes 17 steps to a goal where 12.5 are needed, and wanders where he
  misses. The model with no head, which plans better, is caught 189
  times by four where this one is 253 times. A longer horizon is not
  it (5: 48 reached where 42; 6 is too slow to run).

One seed each: which way a row points, not how far.

### The game's own aim: lives

A tile to walk to says nothing of the game once the ghosts are in it
(to flee can only lose by that count). `plan.ent` with `Goals.live`
(learn_map's 46th argument, the steps a life has at most) has lives in
the goals' place: each begins as an episode does (he at home, the
pellets laid out, the ghosts in their house and out in turn), its first
none to 15 steps any open way at random so that the lives differ, and
ends when he is caught, the maze is cleared or the steps are gone. What
is counted is the pellets eaten and the steps lived.

The model has nothing to aim at; it reads what a step comes to. The eat
term with four heads (`predictor_heads`), a row an action each, read
from a frame's latent: that the action eats a pellet, that it gets him
caught, the pellets ahead of it (a step later counting 0.9 of one now)
and being caught ahead (0.9 a step), the last two as the walk he
learned from went on; `encoder.ent`'s `Told` has them for each record,
in the bits of a frame's action. The planner (`predictor_lives`) has a
plan gain the pellets its steps eat less `die` times being caught, each
read from the latent the step is taken from (the first from the frame
he sees), and what the last two heads say lies ahead of its last
guess. `check/encoder_fast.ent` has the four heads against their form
here (the weights' gradient 1.8 millionths off, dL/dz 0.5).

Four ghosts, lives of at most 300 steps, 100 of them, seed 1; two
encoders of 16 + 16 dimensions, a state of 256, see 100 on the ghosts,
eat 10:

| who plays | pellets a life | steps lived |
|---|---|---|
| at random | 14 | 84 |
| the shortest way to the nearest pellet, blind to the ghosts | 80 | 91 |
| that way, knowing the ghosts | 109 | 145 |
| the model, being caught costing nothing | 49 | 86 |
| costing 33 pellets | 57 | 96 |
| costing 100 | 54 | 102 |
| costing 300 | 52 | 103 |
| costing 100, nothing counted ahead of the last guess | 51 | 99 |
| no plan: the heads of the frame he sees, costing 100 | 44 | 102 |

With one ghost the walkers have 16 and 101, 143 and 176, 214 and 300
(never caught). He eats four times what a walk at random does and
three fifths of the blind walker's, and what being caught costs
lengthens his life, past the blind walker's. The heads of the last
batch: eats said at 0.97 of the steps that ate and 0.02 of the others,
caught 0.57 and 0.004, pellets ahead 0.44 where told a half or more and
0.26 elsewhere, caught ahead 0.40 and 0.10: the two that look ahead are
weak, a row of weights each, and he needs 1.8 steps a pellet where the
walker 1.1. Eat 100 plans worse (24 to 31 pellets) and reads the frame
as well (53). One seed, nothing tuned. The game here has no ghosts
turned to food by the large pellets.

### What catches him, and what he cannot reach

Lives of at most 1000 steps (a life is the game, not 300 steps of it),
one ghost, 100 lives; the walkers on seed 1: at random 16 pellets and
101 steps, the shortest way to the nearest pellet blind to the ghost 143
and 176, knowing it 244 and 370, every maze cleared. `plan.ent` says of
the planner's lives how he is caught (walking into the ghost, it from
the side, standing at a wall with it next to him), what the caught head
said of the way chosen and of the others, how far the ghost was, and of
his steps how many take him nearer the nearest pellet by how far that
is.

A fifth head, how near the nearest pellet is after the action (0.9 a
step, `learn_map`'s `told_near`, a search a record), counted ahead of
the last guess (the 48th argument), changes nothing by itself. What
was found, in the order found:

- **Standing at a wall.** 75 of 100 deaths were one mistake: the ghost
  on the next tile, a step into a wall, caught. The caught head said
  0.03 of that step: the walk he learns from drives on, and of its 1143
  deaths 74 in a hundred are walked into a ghost and 131 are at a wall.
  `explore.ent`'s eighth argument (in a hundred steps with a ghost
  within two tiles, how many take any of the four ways) has 325 of them
  with 50; the head then said 0.06 to 0.11 and he ate less (47 to 49
  where 57 to 59). A sixth head (the 49th argument: the way is blocked,
  bit 4 of the action, said at 0.99 and 0.002) and a first step it says
  is into a wall not planned: no death at a wall, and he is caught as
  soon, walking into the ghost.
- **The places been at.** `predictor_avoid` costs a plan a pellet for
  each place been at near a guess, which the goals needed and which
  keeps him from the way back, the way from a ghost ahead. Without it
  and with the sixth head: 84, 85 and 70 pellets on seeds 1 to 3 where
  57, 67 and 62 (the pellets ahead counted), 109, 84 and 93 where 59, 64
  and 63 (the nearest pellet), and what being caught costs now tells:
  91 steps lived at nothing, 163 at 100 pellets, 188 at 300 (seed 1).
  Off only while the caught-ahead head of the frame says 0.3 or more
  (`predictor_calm`, the 50th argument): 65, 63 and 84, worse.
- **The frame against the guesses.** Of 100 deaths then, in 55 to 70
  there was an open way the caught head of the frame he saw said less
  of than of the one taken: the guesses after the first step outweigh
  what the frame shows, and they guess a ghost's way poorly.
  `predictor_shy` (the 51st argument, in thousandths) plans no first
  step the head says is above so much, the least of the ways staying;
  at 0.03 (a step at large is said at 0.003, the fatal ones at 0.08 to
  0.15) it leaves out a quarter of the first steps.

| one ghost, the nearest pellet counted ahead: pellets and steps a life | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| as committed before | 59, 118 | 64, 125 | 63, 102 |
| the sixth head, the places been at free | 109, 163 | 84, 138 | 93, 177 |
| and no first step the caught head says above 0.03 | 123, 236 | 87, 151 | 100, 183 |
| that, being caught costing the guesses nothing | 107, 207 | 109, 230 | 106, 193 |
| that, costing 300 | 61, 180 | 66, 190 | 54, 153 |
| that, no plan (the frame's heads alone) | 46, 138 | 32, 130 | 33, 119 |

With the rule, being caught charged to the guessed steps adds nothing
(without it, charging nothing was the worst: 61 to 70 pellets, 88
steps): what keeps him from the ghost is read from the frame he sees.
He outlives the blind walker and eats three quarters of what it does;
he is caught in 299 of 300 lives.

Without a ghost he clears no maze. Seed 1, 30 lives of 1000 steps, the
pellets ahead counted: 72 of the 244 pellets with the places been at
costing, 136 with them free, and then he paces between two tiles for
hundreds of steps: of his steps 20 and more after the last pellet a
pellet is in sight in nine of ten, 6 steps away, and of his steps with
the nearest pellet within 3 steps 94 in a hundred take him nearer, with
it 4 to 8 away 50. The plan is four steps long and nothing read from
the frame says which way a pellet farther than that lies: a seventh
head (the 52nd argument: the action takes him nearer the nearest
pellet, or eats; bit 29) is right of the open ways in 99 of a hundred
steps with a pellet within 3 and in 50 beyond, and counted for the
first step it gains nothing. The places been at costing only after so
many steps without a pellet (`predictor_bore`, the 53rd argument, told
the steps by `predictor_idle`): 151 pellets after 5 steps, 137 after 15;
a plan of five steps 173, at four times the search (six was not waited
for). With the ghost that is as the places free, within the seeds'
spread: 108, 91 and 116 pellets where 107, 109 and 106 (being caught
costing the guesses nothing), 117, 95 and 85 where 123, 87 and 100.
Without a ghost on the three seeds (100 lives, the nearest pellet
counted): 121, 111 and 153 pellets where 97, 73 and 68 with the places
free.

A life of more than 256 steps had the planner on the CPU without a
word (the GPU's plan holds 256 places been at); in a life it now keeps
the last 256. `learn_map`'s whole numbers: an argument's fraction is
dropped, so calm is given in hundredths, shy in thousandths, toward in
tenths.

### A second layer: a map of where he has been

What he cannot reach (a pellet in sight and farther than the plan) the
first layer does not mend: the goals' planner, to take him to a place,
reaches 121 of 300 goals in this model (the heads for the ghosts and
the pellets cost it that), and sent to places of the walk he had not
been at in a life he came to 2 of 58. So the second layer does not
plan in the latent; it remembers. `predictor_map` (learn_map's 54th
argument) keeps the places seen and where each of the four ways led
from them: a place is a latent's first part, the part that sees the
walls alone, and that part is the same to the last digit each time he
stands on a tile and no nearer than 0.15 squared between two tiles (the
5000 held-out frames, 236 tiles; a step is 18), with no position ever
given. The map begins from the held-out frames (236 places, 455 ways)
and every step he takes adds to it, in all lives; a way that left him
standing is a wall. It marks the places been at in this life, and after
`predictor_bore`'s steps without a pellet he takes the first step of
the shortest way it knows to a place not been at; with none left, to
the nearest place with a way no one has taken, and takes it (what the
blocked head says is a wall is taken for one for the life). The step is
not taken if a rule leaves it out (the caught head of the frame), and
the planner decides then. What the map knows of a place's ways goes
before what the blocked head says of them: the head says a wall of
0.25 in a hundred open ways (106 of 42410), the same ways each time,
and one such on the map's way held him for a life.

Without a ghost, seed 1, 30 lives of at most 1000 steps, the pellets
ahead counted:

| | pellets of 244 | mazes cleared of 30 |
|---|---|---|
| the places been at costing a plan (as the goals had it) | 72 | 0 |
| costing after 5 steps without a pellet | 151 | 0 |
| the map with every frame a place of its own (made before a place's width was set) | 229 | 3 |
| the map's places 0.25 of the width wide: 171 places, tiles as one | 197 | 0 |
| a place a tile (a two hundredth): 293 places | 234 | 0 |
| and the ways not taken tried: 299 places, 633 ways | 244 | 30, in 486 steps |

The seven pellets missed were on tiles no one had stood on. A third of
his steps are the map's. With being caught charged to the guessed steps
at 100 pellets he clears 30 of 30 in 600 to 650 steps where 450 without
(the caught head is never nought, and there is no ghost); before the
map went before the blocked head, 6 to 13.

With ghosts, 100 lives, seeds 1 to 3; the nearest pellet counted ahead,
being caught costing the guessed steps nothing, no first step the
caught head says above 0.03, the places been at costing after 5 steps
without a pellet:

| pellets and steps a life, mazes cleared of 100 | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| no ghost (the runs' last pass, being caught costing 100) | 244, 622, 100 | 243, 715, 89 | 244, 662, 100 |
| one ghost, no map | 108, 199, 0 | 91, 155, 0 | 116, 200, 0 |
| one ghost, the map | 165, 276, 1 | 211, 436, 58 | 183, 353, 20 |
| being caught costing 100 | 140, 255, 1 | 133, 276, 12 | 132, 284, 10 |
| four ghosts, the map | 88, 131, 0 | 79, 110, 0 | 80, 117, 0 |

With one ghost he clears mazes, which he never had, 58 of 100 on seed 2
and one on seed 1 (the seeds differ by more than anything else here,
and why is not known). With four he is caught before the pellets near
him are gone and the map is hardly asked: 80 pellets in 120 steps, the
blind walker's 80 and 91, the knowing one's 112 and 151. Its ways are
the shortest and know nothing of the ghosts; that, and the caught head
as it is trained, is what is left. `learn_map` says of a pass the
map's places and ways, the steps it took, those it had no way for and
why.

### The ghosts on the map

The map's ways knew nothing of the ghosts. Now each place has a weight,
the chance a ghost is on it (`predictor_ghosts`, learn_map's 55th
argument): the tiles of his sight are the places the ways taken lead to
from where he stands, the see head says a ghost of each (its odds
moved: it ranks well and says too little, the tiles with a ghost
weighted in its training), and a step moves the weights as he has seen
ghosts move: a ghost seen on consecutive steps stood, came nearer him
by the map's ways or did not, and so much of a place's weight stays,
goes to the places nearer him and to the others. Nothing of the game's
rules is given. With the 58th argument's first bit a weight keeps the
way it came and does not go back (the ghosts do not); with the second
the counts are kept by the step of the life, 28 steps a part, and by
near or far from him. `predictor_steer` (the 56th and 57th arguments)
then asks, of each way from where he is, the best chance to live five
steps on over the ways the map knows, a step's chance of meeting a
ghost the weight where he comes to before and after the ghosts' step,
and leaves out of the planner's choice a way with less than 0.95 of the
best way's. The measure before it was built: said 8 steps before, a
place said at 0.6 has a ghost 55 to 65 times in a hundred; with one
ghost all 48 deaths were steps rated 0.05 and above, and 41 had an open
way of less than half the risk.

What can be done at all, the walker that knows the game (learn_map's
10th argument from 100: every way of his over so many steps tried with
the ghosts gone as the game's rules have them, the first step of the
one he lives through with the most pellets), seed 1, 100 lives of at
most 1000 steps, pellets and steps a life and mazes cleared:

| | four ghosts | one ghost |
|---|---|---|
| 10 steps, all ghosts known | 240, 376, 97 | 244, 361, 100 |
| 5 steps | 221, 357, 69 | |
| 10 steps, the ghosts in his sight alone (from 200) | 223, 346, 73 | |
| 5 steps, in his sight alone | 212, 336, 61 | |
| and all taken for the one that comes straight at him (from 300) | 143, 204, 5 | |
| and one in his sight not seen 22 times in a hundred (from 400) | 108, 136, 0 | |
| both (from 500) | 103, 130, 2 | |

So four ghosts can be lived through, with what he sees and five steps;
what it takes is knowing where each will go.

The model, 100 lives, seeds 1 to 3, as the table above (the nearest
pellet counted ahead):

| one ghost: pellets, steps, mazes cleared of 100 | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| the map, no weights | 165, 276, 1 | 211, 436, 58 | 183, 353, 20 |
| the ways left out by the weights | 222, 505, 44 | 239, 566, 95 | 221, 541, 57 |
| a weight not going back | 212, 451, 28 | 242, 566, 97 | 231, 604, 77 |
| counted by the step of the life and near or far | 218, 471, 45 | 244, 597, 99 | 232, 610, 74 |
| the ghost in his sight as it is, not as the head says | 244, 602, 100 | 244, 569, 100 | 244, 600, 100 |

| four ghosts: pellets, steps | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| the map, no weights | 88, 131 | 79, 110 | 80, 117 |
| the ways left out by the weights | 86, 128 | 73, 106 | 80, 116 |
| a weight not going back | 91, 136 | 75, 107 | 87, 128 |
| counted by the step of the life and near or far | 91, 139 | 75, 110 | 86, 129 |
| the ghosts in his sight as they are | 126, 217 | 105, 173 | 115, 199 |
| and 10 steps on in place of 5 | 117, 203 | 96, 153 | 97, 146 |
| and each ghost's kind told, a weight and counts a kind | 130, 243 | 99, 157 | 118, 199 |

Against one ghost the weights double the mazes cleared, and with the
ghost's tile given in the see head's place (the 58th argument's third
bit, a measure: `predictor_truth` says the tiles) every maze is cleared
on the three seeds and he is never caught: the map, the counts and the
chance of living on are enough for one, and what is lost is the head
saying where it is. Against four no row clears more than a maze in a
hundred. The counts do see the game: of the ghosts near him the one
ghost comes nearer in 59 of a hundred steps in the life's steps 28 to
56 and 92 to 96 from 56 to 196 (the ghosts make for their corners 56
steps and for him 160), and told apart (the fourth bit) the red one
comes nearer in 22 and then 99, the pink in 75 and then 90 to 93. The
chance said is honest, with the ghosts as they are and five steps:

| the best way's chance said | lived the five steps, seeds 1 to 3 |
|---|---|
| under 0.2 | 0.26, 0.14, 0.20 |
| to 0.5 | 0.62, 0.33, 0.43 |
| to 0.8 | 0.81, 0.72, 0.74 |
| to 0.95 | 0.96, 0.98, 0.96 |
| above | 0.995, 0.989, 0.990 |

and 84 to 93 of a hundred deaths come with no way said better than a
half. It is not sharp: nearer him or not says well the ghost that comes
straight at him and not those that make for a tile ahead of him or for
a corner and cut him off, which the walker that knows the game steps
around and which, taken for the first kind, cost it 56 of its 61 mazes.
That is what is left for four: where a ghost goes learned from what he
sees of it (his place from it, his heading, the step of the life), and
the ghosts' colours in his sight.

### Where each ghost goes, learned, and the colours in his sight

Both, in two steps: the model of a ghost's ways with the ghosts' tiles
and kinds given (the measure above), then the same with what the see
head reads of them from the latent.

**The model** (`predictor_steer`'s bit 16; `go_for`, `go_ways`,
`go_learn` in `predictor.mojo`). Of a kind's ghost seen on a place of the
map a step ago and on one next to it now, the way it took is a sample:
18 numbers of it (his place from it, the way he went, its own place, the
red one's place from it, and the same again while he is within 8 of
it), two sums a kind that say what it makes for, across and down, a
second pair of weights counted by so much as the step of the life has
(the corners first, then him), and a weight of its own for each way; the
chances of the ways open to it, not back, are the softmax of what they
gain towards that, and so much is left on any open way as the way said
has been wrong. Nothing of the game's rules is given: which kind makes
for which tile is learned from the moves seen, kept and gone over again
between lives. With bit 32 the map is mended for it: a way known one way
is open the other way too (the walk took many one way alone, and a ghost
comes the other), he is where the way led where no place is near his
latent, and a tile of his sight without a place takes the one that lies
there by the columns and rows. The steps ahead (`lives_on`) go by the
model, he where each step takes him.

Four ghosts, 100 lives of at most 1000 steps, the nearest pellet
counted, seeds 1 to 3: pellets, steps and mazes of 100.

| | 1 | 2 | 3 |
|---|---|---|---|
| the tiles and kinds given, the counts (above; a maze at the most) | 130, 243 | 99, 157 | 118, 199 |
| the model, 5 steps ahead | 135, 255, 9 | 142, 251, 6 | 137, 265, 12 |
| 8 steps ahead | 161, 317, 16 | 169, 341, 25 | 168, 344, 21 |

Ten steps ahead took too long to play and were no better in the first
pass. The walker that knows the game clears 61 with his sight and 5
steps.

**The colours** (`explore.ent`'s 9th argument: seven channels a tile,
the last four a ghost of each colour; `pacenv.ent`'s `Env.chans`). The
see head then has rows a colour (`predictor_colours`), and with bit 64
the ghosts' tiles and kinds are what it says of the frame's latent, no
tile given. What it took, in the order found (seed 1, the 5000 held-out
frames, a ghost in his sight said on its tile):

| | red | pink | cyan | orange |
|---|---|---|---|---|
| a row a tile and a colour (channel 3) | about 0.4, as many said on a wrong tile | | | |
| a colour's column and its row (channel 4) | 0.54 | 0.53 | 0.72 | 0.34 |
| a tile with the bit counting 300 times | 0.56 | 0.53 | 0.76 | 0.31 |
| three times the batches | 0.80 | 0.76 | 0.89 | 0.60 |
| the see term at 1000 | 0.84 | 0.80 | 0.89 | 0.68 |
| a latent of 64 dimensions | 0.90 | 0.80 | 0.92 | 0.81 |
| 64 dimensions and the term at 1000 | 0.99 | 0.97 | 0.98 | 0.96 |

Not what was wrong: too few frames (500000 gave the same), a step
between a frame and its latent (the record before or after fits far
worse), the weight of a tile with the bit (at 1, 3, 10 and 30 the red
one is on its tile in 0.03, 0.06, 0.20 and 0.34). `check/eyes.py
<folder>` says these of latents.bin and see.bin, which learn_map writes.

In a life he read them worse than that, 0.90: one ghost in his sight is
said on its tile in all of the held-out frames, two in 0.98, three in
0.85, and four the walk never has, three in one frame of a hundred, for
it ends caught while the ghosts are still leaving their house; a life
that goes well has them all about him. `explore.ent`'s 10th argument
has so many of a hundred episodes begin with the ghosts where they were
and him alone back at his start: at 90, three in his sight in 9 frames
of a hundred and four in 2, and in a life a ghost is on the tile said
in 0.99 of the steps it is in sight (three 0.99 and four 0.98 of the
held-out frames).

    explore.ent -- 100000 1 1 1 5 30 1000 0 1 90
    learn_map 4000 seed 10 1 1 0 64 ... see 1000 ... channel 4 ... 3 95 8 123

Pellets, steps and mazes of 100, the nearest pellet counted, 8 steps
ahead:

| | 1 | 2 | 3 |
|---|---|---|---|
| his eyes, the walk as it was (the kinds not kept apart, a fault: see below) | 87, 123, 0 | 94, 133, 0 | 93, 123, 0 |
| his eyes, the ghosts kept at 90 (the same fault) | 112, 209, 1 | 123, 215, 3 | 139, 265, 6 |
| his eyes, the kinds apart | 152, 316, 17 | 153, 299, 13 | 149, 296, 14 |
| and a colour said where it cannot be not believed for a step (bit 128) | 150, 303, 8 | 151, 287, 6 | 160, 329, 13 |
| the tiles and kinds given, the same data and latent | 165, 352, 23 | | |
| given, the walk as it was, 64 dimensions and the term at 1000 | 150, 315, 18 | 164, 327, 20 | 166, 327, 15 |

So what he sees of the ghosts, through the spiking encoder's latent,
plays within ten pellets or so of their tiles given. The fault: the
kinds were kept apart only with the tiles given (bit 4), so for the
first rows every ghost his eyes said was of one kind, which is the
setting of the counts' last row above and plays as it did; a run with
his eyes that equals one without kinds would have said so sooner. The
step not believed (seen a step ago and now said on a place no way leads
to from there, or not said with its place well within his sight) gains
nothing: such a step is a few in a thousand.

**The steps ahead in ent-lang** (`ahead.ent`; bit 256). Playing was slow, not
learning: two thirds of a life's time went to `lives_on`, each of his
sequences of eight ways moving all the ghosts' weights a step by the
model, on one thread in Mojo. First the same numbers for less there: a
place's and a kind's two sums made once for where he then is, the way
he went there, how many steps on and where the red one is taken to be,
no list made for each, the half of the terms that is nought left out.
Then the weighing in ent-lang: `predictor_plan` says -7 where the four ways
are to be weighed, `predictor_ahead` hands over the weights, the map's
ways and the model's numbers, each of the four ways is an entity with
rows of its own (the weights a step ahead each, and the sums kept), and
`predictor_lived` takes their chances before `predictor_plan` goes on.
The sums are in the same order and e to the x is Mojo's
(`predictor_exp`): what a run prints is the same to the byte, seven
passes of five lives. 30 lives a pass, the first two passes, seconds:

| | pass 0 | pass 1 |
|---|---|---|
| as it was (other runs on the machine) | 301 | 352 |
| the same numbers for less, in Mojo (as loaded) | 202 | 303 |
| in ent-lang, one thread (as loaded) | 166 | 265 |
| in ent-lang, one thread (the machine nearly idle) | 130 | 154 |
| in ent-lang, four threads (nearly idle) | 84 | 147 |

The four ways are not as much work each, so four threads are half as
fast again at best. A `for` of four entities runs on threads only where
a trace says it pays: built with `--parallel --trace`, run, and built
again with `--parallel --tune` and that trace (`OMP_NUM_THREADS=4
OMP_PROC_BIND=false` where it runs, several runs on a machine). It did
not at first: the compiler took a proc that calls itself for one that
changes more than the rows it is given
(`test/Integration/rows_proc_recursive.test`).

**What is left to the walker that knows the game** (bit 512, a measure).
Two questions, the same frames, 64 dimensions and 8 steps, seeds 1 to 3,
the nearest pellet counted, pellets, steps and mazes of 100:

| | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| his eyes | 152, 316, 17 | 153, 299, 13 | 149, 296, 14 |
| the tiles and kinds given | 165, 352, 23 | 163, 328, 11 | 164, 353, 17 |
| and the ghosts by the game's rule in the steps ahead | 180, 397, 31 | 179, 400, 33 | 168, 358, 21 |

His eyes cost a dozen pellets a life on each seed, and in mazes nothing
the seeds do not differ by: the 23 of seed 1 was the seed. With bit 512
the steps ahead (`ahead.ent`'s `ruled`) send each kind's weight the one
way pacenv's `target` and `choose` say, by the map's columns and rows,
the corners' time counted on from the game's (`plan.ent` hands over the
phase and where the map's columns and rows lie); the cyan one by the
model while no red one is believed anywhere. All else is as it was: the
map, the belief of the ghosts seen, the ways left out, the planner. So
where the ghosts go, known and not learned, is 11 mazes more of a
hundred (17 to 28 on the mean) and a dozen pellets, a quarter of the
way to the walker's 61. The rest is not in what was learned of the
ghosts but in what is done with it, not yet taken apart: the walker
tries his own sequences and takes one lived through with the most
pellets, where here a chance a first way only leaves ways out of a
planner that knows nothing of it; the walker has a ghost's tile while
it is in his sight, where the belief spreads; and after five steps
without a pellet the map's way is taken, ghosts or none.

## Stages

1. The maze alone (`-- 100000 1 0 0`): one episode, every one of the 300
   tiles he can reach stood on. Whether a map forms: the latent's leading
   principal components, how jagged a route is in it, a position probe,
   planning to a tile.
2. With pellets: whether they are kept (the paper's content that changes
   only when touched, as its resting cube). Begun: they are not, with a
   memory in the predictor either; a head that asks for those beside
   him gets those, one that asks for all in sight gets them and loses
   the map, unless the walls have neurons and dimensions of their own.
3. With ghosts: what moves by itself (MotionJEPA saw LeWM lose Pong's
   ball), and planning around them. Begun: asked for they are kept,
   and where they go guessed in part, better with the carried state;
   planning around them tried (a charge for the ghosts guessed near
   him, or seen): it does not keep him from them, and he is caught
   mostly for being slow to the goal. In lives, with a map of the
   places and a ghost's chance on each: one ghost, half to nearly all
   mazes cleared by the seed, all with the ghost's tile given; four,
   none, where the walker that knows the game clears 61 of 100 with
   what he sees. With where each kind's ghost goes learned from the
   moves seen and 8 steps ahead, 16 to 25 of 100 with the tiles and
   kinds given, and 13 to 17 with the ghosts' colours in his sight and
   read from the latent. With the ghosts gone by the game's rule in the
   steps ahead 21 to 33: most of what is left to the walker's 61 is the
   planner's.
4. Learning online; frightened ghosts.

What the batches learned is kept or taken from a file by learn_map's
59th argument: 0 it trains (as always); 1 it trains and writes
`model.bin` (the encoder's weights, and the predictor's with its carried
state, the see head's rows and the eat term's heads', with what Adam had
gathered; 13 MB for the setting of four ghosts); 2 it does one batch and
takes the weights of `model.bin` in their place, which a run with the
same arguments and seed wrote. Only with the batches on the GPU. The
distance head, the map and the ghosts' ways are made again either way.
Three lives of each of the seven passes, four ghosts, trained and from
the file: the same lines, in 6 min 16 s where 18 min 42 s (the GPU
shared with three other runs).

A run whose folder has a file `replay.on` writes every step of the game
to `replay.bin` (`pacenv.ent`'s `record`: 13 bytes a step, his tile, what
came of the step, the four ghosts' tiles), for a replay of the lives.

### Other encoders in the spiking one's place (a measure)

learn_map's 60th argument: 1, the same network without spikes (each
neuron gives its potential over the threshold, from 0 to 1, every step;
network.ent's integrate and the GPU's step with gamma below nought);
2, a small convolutional network (predictor.mojo before GpuEncoder: two
stacks as the two encoders in one, the walls' and the others', three
layers of 3 by 3 filters with ReLU and a linear layer to the stack's
dimensions; arguments 61 and 62 their channels, 16 and 32; its gradient
checked against the loss's change and its way on the processor against
the GPU's before the first batch). Four ghosts, the setting of the
guide's chapter 13, seeds 1 to 3, all else the same:

|  | spiking | without spikes | convolutional |
|---|---|---|---|
| weights | 298816 | 298816 | 242240 |
| loss at batch 6000 | 45.5, 45.5, 45.8 | 47.7, 47.9, 48.0 | 41.6, 41.7, 42.7 |
| see head, ghosts in sight on another tile or not said (seed 1) | 417 of 32213 | 428 of 31792 | 83 of 26762 |
| pellets a life, first 100 lives | 121.8, 131.3, 115.8 | 120.1, 138.9, 103.8 | 112.3, 118.6, 106.2 |
| cleared of 100, first 100 lives | 7, 1, 3 | 8, 6, 0 | 2, 8, 2 |
| pellets a life, second 100 lives | 152.4, 153.2, 148.7 | 155.8, 150.5, 139.3 | 138.2, 146.6, 150.6 |
| cleared of 100, second 100 lives | 17, 13, 14 | 11, 8, 5 | 9, 13, 12 |

The convolutional network reads the frame best and he plays no better
with it; without spikes the same network trains a little worse and
plays no better. All that comes after the encoder was tuned with the
spiking one in place. The convolutional batches take about three times
as long (0.19 s alone).

### A wave over the learned map (a measure)

The circuit of `examples/analog` (maze.py's neurons, synapses and RRAM
cells; game.ent hosted) over the map he keeps, in the place of `route`,
and then in the place of the ghosts' weighing.

The way to go. With a file `routes.on` beside the run, every 25th time
the map is asked for a way is written to `routes.txt` (predictor.mojo's
route_said: his place, the way said, each place's four ways and whether
he has been at it). `examples/analog/check/learned.py routes.txt` builds
the circuit of the last line's map (a neuron a place, the two synapses
and two cells of maze.py a way, either way), cuts for each line the
edges the map did not have yet, feeds the places not been at and reads
the pairs of cells at his place. Seed 1, four ghosts, 295 places and 314
edges, 192 questions: the way `route` said 180, another as short 10,
a longer one 2, none or no wave 0; about 1.1 s a wave.

The ghosts. learn_map's arguments 63 to 65: the steps within which he is
afraid (0: the weighing, as before), a ghost's least weight in
hundredths (30), and which rule. All in predictor.mojo's wave_feared,
called from ghosts_step in the weighing's place; computed by a search in
the program, not by the cells. Loaded models of seeds 1 to 3 (argument
59 at 2), four ghosts with colours, reach 6, pellets a life and mazes
cleared of 100:

| rule (argument 65) | first 100 lives | second 100 lives |
|---|---|---|
| the weighing (62 at 0) | 121.8, 131.3, 115.8; 7, 1, 3 | 152.4, 153.2, 148.7; 17, 13, 14 |
| 0: ways barred by a wave from his belief of the ghosts, the planner among the rest | 80.4, 79.9, 78.0; 0, 0, 0 | 80.2, 82.5, 78.9 (stopped within); 0 |
| 1: the same from all four ghosts' true tiles | 74.8, 84.1, 83.9; 0, 0, 0 | 87.6, 85.0, 77.3; 0, 0, 0 |
| 2: the circuit game's rule whole: the nearest place not been at over the ways two steps off every ghost's true tile, every step, no planner | 103.1, 100.0, 103.3; 0, 0, 0 | 114.1, 116.6, 125.3; 0, 0, 0 |
| 4: as 2, the ghosts gone 6 steps on by the ways learnt of each colour (flow_ahead from their true tiles and the way last gone); a place he comes to at step t left out with 0.3 of a ghost there | 122.6, 116.6, 118.1; 3, 0, 0 | 122.3, 114.6, 125.8; 6, 2, 0 |

Rule 4 over five hundred lives stays there (fifth hundred 117.5, 117.4,
116.3; 5, 4, 6). A ghost's tile had no place on the map in 5 to 7 of a
hundred ghost steps. So: the cells find the way `route` finds, and no
wave tried does for the ghosts what the weighing does, with all four
ghosts told. Rule 3 (2 from his belief) is in the code and was not run.
Reach and least weight were not tuned.

### The spiking encoder's weights in fewer bits (a measure)

A spike is one bit; whether a weight can be as small. Four ghosts with
colours, the setting above, pellets a life and mazes cleared of 100 in
the first and the second hundred lives.

On one core first (`enc_bench.c`, clang -O3 -march=native, the HX 370 on
mains, 20000 views of the recording encoded by seed 1's trained
networks, 8 steps from rest): the spiking encoder 4.7 microseconds a
view as sums of the columns of the neurons that fired (0.31 of them a
step; a column added, not multiplied), 11.7 densely as the GPU kernel
has it; the same network without spikes 7.5 (0.50 of its neurons are
not nought) and 11.7.

Rounded, nothing trained again (`quant_bench.c`: whole numbers of so
many bits, a scale a row). A latent of length 18.6 moves by 0.76 at 8
bits, 1.7 at 6, 3.2 at 5, 6.3 at 4, 11.3 at 3 and 103 at 1. A view at 8
bits takes 3.1 microseconds as int8 columns of what fired, and 28 as
popcounts over eight bit planes (a plain loop, not tuned). The rounded
weights put back into seed 1's `model.bin` and played:

| seed 1, 256 neurons | first 100 lives | second 100 lives |
|---|---|---|
| as trained, 32 bits | 121.8; 7 | 152.4; 17 |
| rounded to 8 bits | 126.3; 2 | 142.6; 7 |
| rounded to 4 bits | 62.3; 0 | 73.0; 0 |

Trained so. With a file `tern.on` beside a run every row of the
encoder's weights is made of three values, -1, 0 and +1 times a scale
(predictor.mojo's enc_tern_kernel: a threshold of 0.7 of the row's mean
size over the synapses there are, the scale the mean size of those above
it; the biases as they are); the network runs on those and the gradient
goes to the full-precision weights Adam keeps (straight through). With
`ternh.on` the hidden rows alone, the 64 readouts at 32 bits. `model.bin`
and play have the three-valued weights. The predictor and the heads are
trained along with the encoder, unlike with the rounding above.
learn_map's 59th argument at 3 begins the batches from `model.bin`'s
encoder and predictor and keeps the result; its 66th argument is the
encoder's hidden neurons (256 if not given, 512 at the most). With a
file `bits.on` the spikes of a step are packed 32 to a word and the
step, readout and gradient kernels walk the set bits: a batch 0.0543 to
0.0488 s in the first phase and 0.0445 to 0.0387 in tuning (the losses
apart in the sixth digit; the order of the sums suspected, not
confirmed).

| seed 1 | batches | loss | first 100 lives | second 100 lives |
|---|---|---|---|---|
| 256 neurons, 32 bits | 6000 | 45 | 121.8; 7 | 152.4; 17 |
| 256, every row three-valued, from nothing | 6000 | 142 | 48.1; 0 | 53.1; 0 |
| the same, longer | 24000 | 199 | 37.1; 0 | 38.4; 0 |
| 256, every row three-valued, trained on from the 32-bit model | 6000 more | 111 | 61.8; 0 | 71.3; 0 |
| 256, the hidden rows three-valued, trained on | 6000 more | 63 | 69.0; 0 | 67.9; 0 |
| 512 neurons, 32 bits | 6000 | 42.6 | 115.5; 4 | 168.3; 13 |
| 512, the hidden rows three-valued, trained on | 6000 more | 46.3 | 125.8; 0 | 164.7; 24 |

Neighbouring tiles' place numbers are no nearer in the three-valued
models (median 2.1 to 2.5 apart in all), so place is not what is lost;
the heads read worse (the red ghost misread 4, 20 and 50 times of 1337
at 32 bits, hidden three-valued and all three-valued).

The last two rows on three seeds, and beside them the 32-bit model
trained on for the same 6000 batches more with no flag, which the
three-valued one is to be held against (512 hidden neurons, seeds 1 to
3; `build/jepa/m/q3.sh`; three runs at a time on the RTX 4050):

| 512 neurons | loss | first 100 lives | second 100 lives |
|---|---|---|---|
| 32 bits, 6000 batches | 42.6, 42.8, 43.7 | 115.5, 134.9, 142.6; 4, 7, 4 | 168.3, 145.7, 158.2; 13, 12, 9 |
| the hidden rows three-valued, 6000 more | 46.3, 46.5, 48.2 | 125.8, 101.8, 137.0; 0, 2, 8 | 164.7, 155.2, 157.1; 24, 20, 17 |
| 32 bits, 6000 more | 30.4, 30.4, 31.1 | 139.9, 144.6, 126.1; 13, 13, 7 | 162.0, 181.4, 166.6; 21, 21, 21 |

So in his second hundred lives he clears as many mazes with the hidden
rows of three values as with 32 bits trained as long (20 and 21 of 100
on the mean) and eats 159 pellets a life where 170, with the seeds'
ranges overlapping (155 to 165, 162 to 181). The mazes the three-valued
run of seed 1 had over its 6000-batch model were the batches more, not
the weights: 32 bits trained on gain as much. The loss says more than
the play does (47 where 31). Against 256 neurons at 32 bits and 6000
batches (152.4, 153.2, 148.7; 17, 13, 14) twice the neurons with a
sixteenth of the bits in the hidden rows are no worse. Not done: 256
neurons trained as long, training at 4 and 2 bits, +1 and -1 alone, the
readouts three-valued too, the encoder as bit operations timed.

### A spiking predictor, learned without backpropagation (a measure)

Whether the predictor could be firing neurons too, and learn by a rule
that runs forward with the network. By itself first, on the latents of
a trained encoder; not yet played on.

`check/pairs.py <run folder> <encoder.bin> pairs.bin` makes the trained
encoder's latent of every frame of the recording (as `enc_bench.c`
does; seed 1's 5000 held-out ones against the run's `latents.bin`: to
2 millionths in all but one, a neuron at its threshold) and writes the
pairs: a frame's latent, the action taken, the change to the next
frame's latent; 91356 to learn from, the 4825 of the held-out frames as
the test, none across an episode's beginning.

`spike_predict.ent` is the network of `examples/snn_train` (network.ent:
leaky integrate-and-fire neurons, leaky readouts) with its e-prop
(learn.ent): 68 inputs (the latent's 64 numbers and the action, as
currents, the same in each of 8 steps), 512 hidden neurons with a fifth
of the pairs connected, 64 readouts that are to be at the change in the
last 2 steps. A synapse keeps a fading trace of how it helped its
neuron towards firing; the readouts' errors come back to the neurons
along their own weights to the readouts, and the weight's change is
the one times the other. Nothing is run backwards, no history kept;
the network starts each pair from rest. `spike_predict_bptt.ent` is the
same learned by backpropagation through time (bptt.ent), the whole
gradient; with its fifth argument at 0, e-prop's gradient by the other
way (4000 pairs: 0.787974 where e-prop 0.788167). `spike_predict.ent`'s
fifth argument at 1 sends the errors back along weights of their own,
drawn once and never changed. Adam, 32 pairs a step, both.

The squared error on the test pairs as a share of that of saying "no
change", of all 64 dimensions, of the first 16 (the place) and of the
other 48; six times through the pairs, three starts of the network
(its seeds 1 to 3, all on seed 1's encoder), about 13 minutes a run on
the HX 370's threads:

|  | all | place | the rest |
|---|---|---|---|
| a straight-line fit of the change from the latent and the action | 0.646 | 0.572 | 0.654 |
| such a fit an action | 0.524 | 0.077 | 0.569 |
| the run's own predictor (`guesses.bin`; not spiking, a carried state) | 0.487 | 0.075 | 0.529 |
| spiking, backpropagation through time | 0.478, 0.483, 0.482 | 0.090, 0.088, 0.087 | 0.517, 0.523, 0.522 |
| spiking, e-prop | 0.483, 0.482, 0.487 | 0.087, 0.085, 0.085 | 0.524, 0.523, 0.528 |
| spiking, e-prop, the errors back along fixed weights | 0.564, 0.570, 0.569 | 0.154, 0.162, 0.178 | 0.606, 0.612, 0.609 |

E-prop does what backpropagation through time does here, and both what
the run's predictor does of all the dimensions; of the place a little
less (0.086 where 0.075). All were still falling at the sixth time
through (e-prop, seed 1: 0.541, 0.515, 0.501, 0.495, 0.487, 0.483).
About 0.03 of the neurons fire in a step. With the errors back along
weights that are not the readouts' own it learns and stays a good way
off, 0.16 of the neurons firing. The rest is hard for all: where a
ghost goes is not in one frame.

The errors as one number, a level of dopamine (`spike_dopamine.ent`). A
pair is gone through twice: as it is, where the readouts learn by their
own error as before and the loss is what was expected; and once more
with every hidden neuron's input nudged by a small random current each
step (deviation 0.1), each synapse summing its neuron's nudges times
what came in along it. The nudged loss less the other is the one number
every hidden synapse gets (node perturbation); no readout's error
reaches a hidden neuron. Beside it `spike_predict.ent` with its fifth
argument at 2: the hidden synapses left as they were drawn, the
readouts alone learning. Seed 1, six times through, one run each:

|  | all | place | the rest |
|---|---|---|---|
| e-prop (above) | 0.483 | 0.087 | 0.524 |
| the hidden synapses not learning | 0.671 | 0.584 | 0.680 |
| one number, 32 pairs a step of Adam | 0.746 | 0.660 | 0.755 |
| one number, 256 pairs a step | 0.661 | 0.466 | 0.681 |

With 32 pairs a step the one number is worse than no learning of the
hidden synapses at all and does not move in six times through (0.745
after the first), the neurons firing more and more (0.15 to 0.37 a
step): the weights wander. With 256 pairs a step it learns, the place
from 0.60 to 0.47 and still falling, where e-prop has 0.13 after the
first time through. So the one number can teach the hidden neurons
here, and at a small part of the speed; what e-prop has over it is an
error for each neuron. (The hidden synapses not learning were not run
at 256 pairs a step.)

Played on. The programs write the network as it is at the end to
`spike.bin` (spike_data.ent's `keep`); `check/spike.py spike.bin
pairs.bin` runs it in numpy on the test pairs (e-prop's of seed 1:
0.483208 where the run said 0.483211). Where a `spike.bin` is beside a
run, learn_map.ent hands it to predictor.mojo's `predictor_spike`: the
planner's guesses are then the spiking predictor's (Model.spike_guess,
from rest each, no carried state), the heads, the map and the ghosts'
ways as they were, and the search is on the processor, not the GPU
(about 35 minutes a hundred lives on one core). Seed 1's `model.bin`
loaded (59th argument at 2), four ghosts with colours, pellets a life
and mazes cleared of 100:

|  | first 100 lives | second 100 lives |
|---|---|---|
| the run's own predictor (above; the search on the GPU) | 121.8; 7 | 152.4; 17 |
| the same, the search on the processor (`cpu.on`) | 121.8; 7 | 152.4; 17 |
| the same, its guesses reading no carried state (`rest.on`) | 113.0; 1 | 147.6; 9 |
| the spiking predictor, e-prop | 114.1; 5 | 106.9; 3 |

In the first hundred lives he plays nearly as with his own predictor;
in the second, where his own has him eat 30 pellets more a life, the
spiking one does not (the passes differ in what the heads count ahead
of the last guess: the pellets to come in the first, the nearest pellet
in the second). One run each. Two files beside a run say what of that
is not the spikes' (read in predictor_plan_gpu): with `cpu.on` his own
predictor's search is the processor's, and the lives come out the same
to the last digit, about an hour and a half a hundred on one core; with
`rest.on` its guesses read no carried state (the weights as they are,
the state's part left out of the sum), and he eats 9 and 5 pellets a
life fewer and clears fewer mazes. So the search is not it, and the
state not carried is the first hundred's difference and a small part of
the second's: 40 of its 45 pellets a life are the spiking predictor's
own, in its guesses or in what the heads, trained beside his own
predictor, read from them.

Taken apart on the held-out frames, it is in neither. With a file
`heads.on` beside a run, predictor_heads_drift says for 1 to 4 steps
on, the actions as taken, how far the guess is from the frame that
came and, a head each, what the head says of the guess against what it
says of that frame. Seed 1, the guess's squared distance (no change:
75.9, 107.1, 124.1, 137.8) and, 4 steps on, the mean difference in what
the eats, caught ahead, nearest pellet and blocked heads say:

|  | 1 step | 2 | 3 | 4 | eats | caught ahead | nearest pellet | blocked |
|---|---|---|---|---|---|---|---|---|
| his own predictor | 39.8 | 59.8 | 72.7 | 82.0 | 0.149 | 0.112 | 0.038 | 0.144 |
| the same, no carried state | 55.9 | 83.4 | 100.4 | 111.1 | 0.240 | 0.181 | 0.042 | 0.347 |
| the spiking predictor | 39.3 | 58.8 | 72.1 | 81.6 | 0.156 | 0.114 | 0.040 | 0.154 |

The spiking predictor's guesses are as near as his own's at every step
and the heads read them as they read his own's; his own without its
state is far worse at both and plays far better. In the lives too a
step guessed is no farther off (the planner's loop, the moves, first
and second hundred: 39.0 and 41.5 of 77.9 and 79.4 where his own 43.2
and 46.9 of 79.6 and 85.5). What does differ in the second hundred is
how he is caught: walking into the ghost 32 times of 97 where 17 of 83,
the ghost two steps off 31 where 16, and on steps whose risk the
ghosts' weighing said under 0.01 caught 39 times in 19091 where 31 in
30384. That weighing does not ask the predictor.

Two more spiking predictors, the network's seeds 2 and 3 on the same
encoder (0.482 and 0.487 of no change on the test pairs, as the
first's 0.483), played the same way (`build/jepa/sp/seeds23.sh`):

| the spiking predictor's seed | first 100 lives | second 100 lives |
|---|---|---|
| 1 | 114.1; 5 | 106.9; 3 |
| 2 | 95.3; 0 | 138.1; 4 |
| 3 | 121.2; 1 | 119.8; 4 |

All three are under his own predictor (152.4; 17) and under his own
without its state (147.6; 9) in the second hundred, 122 pellets a life
on the mean and 3 or 4 mazes, and they lie 31 pellets apart among
themselves though they guess alike. The first's walking into ghosts is
not the others' (19 and 17 times, as his own's 17): that was the run.
So a spiking predictor learned by e-prop on the pairs guesses as well
as his own and he plays worse on it, by something the distance of a
guess from the frame and the heads' reading of the actions taken do
not show.

Nor do the four ways against each other. With `heads.on`,
Model.ways_drift reckons on every fifth held-out frame the four first
ways as the planner does in lives (way_costs: the steps' gains by the
heads over four steps and what lies ahead of the last guess; no places
been at, no ghosts, nothing barred) with his own predictor, with it
reading no carried state, and with the spiking one, under the first
hundred lives' setting and the second's; and drift's measure is said
for each (of the four ways' guesses, whether the one taken is nearest
the frame that came). 999 frames, seed 1:

|  | no carried state | spiking 1 | spiking 2 | spiking 3 |
|---|---|---|---|---|
| the same best way as his own, first hundred's setting | 0.739 | 0.724 | 0.744 | 0.734 |
| the same, second hundred's setting | 0.798 | 0.817 | 0.832 | 0.833 |
| his own's worst way taken for the best | 0.048, 0.037 | 0.062, 0.040 | 0.054, 0.031 | 0.060, 0.032 |
| the way taken nearest, 1 step on, across and up or down (his own 0.903, 0.815) | 0.780, 0.657 | 0.882, 0.832 | 0.886, 0.822 | 0.880, 0.822 |
| the same 4 steps on (his own 0.672, 0.628) | 0.348, 0.268 | 0.658, 0.622 | 0.648, 0.636 | 0.635, 0.607 |

On the frames of the walk he learned from the spiking predictors are
his own predictor's equal in every way looked at, and his own without
its state, which plays better than they, is the one that is not. What
costs him in the lives is then not on these frames: the walk is at
random through mazes nearly full, and a life that goes well comes to
places and mazes it seldom saw.

It is not worse there either. With a file `frames.on` beside a run
every step of the lives is written to `frames.txt` (predictor_frame:
the life's step, the action, the guess's distance from the frame then
seen, that frame's latent), and `check/play_pairs.py frames.txt
pairs.bin spike.bin ...` makes the pairs of it and runs the spiking
predictors on them. The two hundred lives of seed 1 with his own
predictor (the lives' lines as before), 55061 pairs, the squared error
as a share of no change:

|  | his own (in the run) | spiking 1 | spiking 2 | spiking 3 |
|---|---|---|---|---|
| all | 0.549 | 0.511 | 0.516 | 0.513 |
| the second hundred lives | 0.551 | 0.512 | 0.517 | 0.515 |
| a life's steps to 50 | 0.486 | 0.521 | 0.531 | 0.521 |
| 51 to 150 | 0.554 | 0.515 | 0.516 | 0.514 |
| 151 to 300 | 0.550 | 0.509 | 0.515 | 0.513 |
| after 300 | 0.555 | 0.507 | 0.512 | 0.510 |
| into a wall (343) | 0.949 | 0.835 | 0.829 | 0.815 |

On the frames of his best lives the spiking predictors guess the step
taken better than his own, late in a life as early, all but the first
fifty steps. So no measure of the guess for the way taken, on the walk
or in the lives, says why he plays worse on them.

A guess in two parts says where it is. With a spiking predictor and a
file `mix_place.on` beside the run a guess's first 16 dimensions (the
place) are his own predictor's and the other 48 the spiking one's; with
`mix_rest.on` the other way about (Model.mix; his own with its carried
state, so on the processor at its pace). Seed 1, the spiking predictor
of seed 1:

|  | first 100 lives | second 100 lives |
|---|---|---|
| his own predictor | 121.8; 7 | 152.4; 17 |
| the place his own's, the rest the spiking one's | 139.2; 8 | 147.7; 11 |
| the place the spiking one's, the rest his own's | 102.1; 1 | 119.5; 3 |
| the spiking predictor | 114.1; 5 | 106.9; 3 |

It is the place. With his own predictor's place and the spiking one's
guess of all else he plays as with his own; with the spiking one's
place and his own's guess of all else as with the spiking one. Of the
place the spiking predictors leave 0.085 to 0.087 of no change on the
walk's test pairs where his own leaves 0.075, the one measure they
were behind in, and a small one; but a guess is charged for each place
been at that it comes within a set distance of (predictor_avoid, by
the first 16 dimensions), and what is left out of a way or kept turns
on that distance. One run each.

The place guessed better does not mend it. spike_data.ent's twelfth
argument counts the errors of the first 16 dimensions so many times in
what is learned from; e-prop, seed 1, six times through, on the walk's
test pairs and then played as before:

|  | all | place | the rest | first 100 lives | second 100 lives |
|---|---|---|---|---|---|
| the place counted once (above) | 0.483 | 0.087 | 0.524 | 114.1; 5 | 106.9; 3 |
| 10 times | 0.484 | 0.041 | 0.529 | 133.5; 2 | 121.9; 2 |
| 30 times | 0.487 | 0.034 | 0.533 | 105.0; 0 | 118.5; 5 |

Half his own predictor's error of the place, and the lives are the
other spiking predictors'. With `chains.on` beside `heads.on`,
Model.chain_place follows four guesses one from another along ways
drawn at random (not the ways taken) and holds each guess's place
against where the maze has him then (the held-out frames' 247 places
told apart by their first 16 dimensions, where each way leads read from
the frames). How often the place nearest the guess is the right one,
steps 1 to 4: his own 0.886 0.755 0.660 0.571; his own without its
carried state 0.463 0.353 0.252 0.167; the spiking predictor 0.884
0.747 0.635 0.548; the one with the place counted 30 times 0.952 0.884
0.807 0.731. So it is not how well the place is guessed: the one that
guesses it best plays as the other spiking ones, and his own without
its state, which loses the place at once, plays 147.6.

What holds over the runs so far is which network the place's numbers
come from. Second hundred lives, pellets a life: from his own
predictor's network 152.4 (whole), 147.6 (no state), 147.7 (the rest
the spiking one's); from a spiking network 106.9, 138.1, 119.8 (seeds 1
to 3), 121.9 and 118.5 (the place counted 10 and 30 times), 119.5 (the
rest his own's). What it is in those numbers is not found. One thing
seen and not followed: over the other 48 dimensions the four ways'
guesses of his own predictor lie twice as far apart as the spiking
one's (14.1 squared about their mean where 7.6); his own has an output
layer an action, the spiking one the action as four of its 68 inputs.

A readout an action. spike_data.ent's thirteenth argument at 1 gives
the spiking predictor 256 readouts, 64 for each action; those of the
action taken are the answer and are learned from, the others' errors
nought (the action is among the inputs as before). `spike.bin` then has
256 readouts' weights and biases, which check/spike.py and
predictor_spike tell by the file's length. e-prop, six times through,
the network's seeds 1 to 3 on seed 1's encoder (`build/jepa/sp/per.sh`):

|  | all | place | the rest | first 100 lives | second 100 lives |
|---|---|---|---|---|---|
| one readout a dimension (above) | 0.483, 0.482, 0.487 | 0.087, 0.085, 0.085 | 0.524, 0.523, 0.528 | 114.1, 95.3, 121.2; 5, 0, 1 | 106.9, 138.1, 119.8; 3, 4, 4 |
| a readout an action | 0.473, 0.474, 0.479 | 0.081, 0.080, 0.080 | 0.513, 0.514, 0.520 | 117.8, 98.4, 109.6; 3, 0, 2 | 125.8, 141.5, 144.5; 6, 7, 9 |
| his own predictor |  0.487 | 0.075 | 0.529 | 121.8; 7 | 152.4; 17 |

With a readout an action he eats 137 pellets a life in the second
hundred on the mean where 122, and clears twice the mazes (7 where 4);
the first hundred is as it was. It guesses a little better too, and
fires less (0.018 of the neurons a step where 0.027). About half of
what was missing to his own predictor without its state (147.6; 9),
three runs each, their ranges touching (126 to 145, 107 to 138).

A carried state. spike_data.ent's fourteenth argument at 1
(`spike_predict.ent` alone): the hidden neurons are not put to rest
between pairs. The pairs are gone through as they follow in the file
(`pairs.bin`'s second byte of a pair says where one does not follow the
one before), and the potentials, the last step's spikes and the
synapses' traces go on from a frame to the next; the readouts start
each pair anew. The fifteenth argument has them learned from in runs of
so many pairs, each run from rest and the runs in an order of the
epoch's own. The file is then "PACT"; check/spike.py runs it a pair
after another. In predictor.mojo he keeps that state through a life,
a step on at each plan by the frame before and the way he took from it
(as it went in the pairs), and in the search each branch has its own
(sp_live, sp_from, sp_to). Three lives recorded with `frames.on` and
run again in numpy: the guesses' errors the same but for the lives'
first steps (the median difference 0.0002 where an error is 40).

With a readout an action, e-prop, six times through, the network's
seeds 1 to 3 (`build/jepa/sp/carry.sh`, `carry_play.sh`):

|  | all | place | the rest | fired | first 100 lives | second 100 lives |
|---|---|---|---|---|---|---|
| from rest each pair (above) | 0.473, 0.474, 0.479 | 0.081, 0.080, 0.080 | 0.513, 0.514, 0.520 | 0.018 | 117.8, 98.4, 109.6; 3, 0, 2 | 125.8, 141.5, 144.5; 6, 7, 9 |
| carried, the file's order (seed 1) | 0.592 | 0.187 | 0.633 | 0.007 |  |  |
| carried, runs of 8 pairs | 0.565, 0.564, 0.564 | 0.178, 0.164, 0.168 | 0.605, 0.605, 0.604 | 0.008 | 108.1, 120.9, 127.1; 1, 4, 1 | 122.1, 157.9, 136.2; 5, 14, 6 |

Carrying the state makes the guesses worse, by a fifth of no change of
the place and a tenth of the rest, and the neurons fire half as often:
what a frame leaves in them is in the next frame's way more than it is
of use (leaky neurons alone: a potential is at 0.43 of itself a frame
on). He plays on them as on the ones from rest, 139 pellets a life in
the second hundred on the mean where 137, the three runs 36 apart; one
of them is the first spiking predictor at his own's lives (157.9; 14).
Not a gain that three runs show, and not a loss, with guesses a fifth
worse: once more how near a guess is to the frame does not say how he
plays.

Not done: a state carried from frame to frame, the encoders of seeds 2
and 3.

### The encoder by e-prop's gradient (a measure)

learn_map's 67th argument at 1: the encoder's gradient leaves out how a
spike changes the neurons it goes to in the steps after
(`Backward.through` at nought; enc_back_kernel's `through`). That is
e-prop's gradient: a synapse's own trace times the error come to its
neuron from the encoder's readouts (`examples/snn_train`:
check/same_gradient.ent has the two the same). What comes to the
readouts is as it was, back from the predictor and the heads. All else
as the setting above, trained from nothing, seeds 1 to 3
(`build/jepa/m/eprop_enc.sh`), four ghosts with colours:

|  | loss at batch 6000 | first 100 lives | second 100 lives |
|---|---|---|---|
| the whole gradient (above) | 45.5, 45.5, 45.8 | 121.8, 131.3, 115.8; 7, 1, 3 | 152.4, 153.2, 148.7; 17, 13, 14 |
| e-prop's | 45.6, 45.4, 46.0 | 118.6, 135.9, 111.8; 5, 2, 5 | 137.3, 148.6, 142.2; 10, 16, 14 |

The batches' loss is the same, and the first hundred lives. In the
second hundred he clears as many mazes (13 of 100 on the mean where 15)
and eats 143 pellets a life where 151, each seed a little under its
own (15, 5 and 7 pellets). The encoder runs 8 steps from rest a frame:
what e-prop leaves out is little there. The predictor and the heads
are trained as they were, and the errors reach the encoder's readouts
through them by backpropagation: it is the encoder's own synapses that
need no more than their trace and their neuron's error.

### Both by e-prop, and ten seeds (a measure)

On each e-prop encoder's latents a spiking predictor with a readout an
action learned by e-prop (the network's seed the encoder's; the test
pairs 0.468 to 0.481 of no change, as on the other encoders), and he
plays on the two: every synapse of what sees and what guesses learned
from its own trace and its neuron's error. The heads, the map and the
ghosts' ways as they were. And seeds 4 to 10 of this and of the two
settings above, to make ten (`build/jepa/m/ten.sh`,
`build/jepa/sp/both10.sh`; a predictor's batches on one thread each,
ten at once). Pellets a life and mazes cleared of 100, the second
hundred lives:

| seed | the whole gradient, his own predictor | the encoder by e-prop | both by e-prop |
|---|---|---|---|
| 1 | 152.4; 17 | 137.3; 10 | 156.1; 6 |
| 2 | 153.2; 13 | 148.6; 16 | 153.3; 11 |
| 3 | 148.7; 14 | 142.2; 14 | 140.9; 3 |
| 4 | 149.6; 10 | 153.0; 8 | 148.1; 9 |
| 5 | 130.1; 11 | 134.0; 9 | 121.7; 11 |
| 6 | 152.3; 12 | 123.4; 3 | 119.5; 2 |
| 7 | 149.9; 10 | 138.0; 8 | 119.4; 0 |
| 8 | 131.5; 7 | 144.8; 7 | 160.7; 17 |
| 9 | 164.7; 14 | 155.9; 14 | 123.6; 8 |
| 10 | 138.2; 12 | 140.6; 6 | 139.1; 9 |
| mean (deviation) | 147.1 (10.7); 12.0 (2.7) | 141.8 (9.5); 9.5 (4.1) | 138.2 (16.2); 7.6 (5.0) |
| the first hundred lives | 130.9 (17.2); 6.6 | 120.7 (8.6); 3.7 | 114.2 (25.3); 3.4 |

Seeds 1 to 3 of the first column lay within 5 pellets of each other;
ten lie 35 apart, and what was read from three runs before this was
read too finely. Seed by seed in the second hundred the encoder by
e-prop is 5.3 pellets a life under the whole gradient (the differences'
deviation 11.9, so 3.8 for the mean of ten) and 2.5 mazes (1.2); both
by e-prop 8.8 pellets under (6.6) and 4.4 mazes (2.1), and ahead of it
on four seeds of ten. So with every synapse of the encoder and the
predictor learned by e-prop he eats 94 of a hundred of what he eats
with backpropagation and clears two mazes for its three, and it varies
more from seed to seed (120 to 161 where 130 to 165), most in the
first hundred lives (74 to 148). The pellets' difference is not beyond
what ten seeds leave open; the mazes' is at twice its error.

Still by backpropagation: the errors' way to the encoder's readouts
through his own predictor and the heads while the encoder is trained
(the spiking predictor is learned after, on the latents as they then
are), and the heads themselves.

### The prediction's error kept from going back through the predictor (a measure)

Of the prediction's error a latent's readout had three shares
(joint_gz_kernel): as the target of the guess made of it; as the
latent a guess was made from, back through the predictor's weights
(its hidden units, and its carried state's gates); and as that latent
by the residual's straight way (the guess is the latent and a change:
the error is the latent's as it is). learn_map's sixth argument, stop,
at 2 leaves out the second (Model.cut 1), at 3 the third too: a latent
then learns of the prediction as a guess's target alone. The variance
floor, the slowness, the apart term and the heads' rows act at the
readouts as they did. With the encoder by e-prop's gradient (the 67th
argument), his own predictor learning its own weights as ever, trained
from nothing, seeds 1 to 10 (`build/jepa/m/cut.sh`); pellets a life
and mazes cleared of 100 in the second hundred lives:

| seed | not through the predictor's weights (stop 2) | as the target alone (stop 3) |
|---|---|---|
| 1 | 147.3; 13 | 116.8; 7 |
| 2 | 169.4; 17 | 161.8; 13 |
| 3 | 137.1; 10 | 156.7; 18 |
| 4 | 146.1; 6 | 155.2; 15 |
| 5 | 129.6; 6 | 127.9; 7 |
| 6 | 153.0; 12 | 147.2; 10 |
| 7 | 154.5; 9 | 161.7; 11 |
| 8 | 130.7; 4 | 143.7; 13 |
| 9 | 148.4; 23 | 159.2; 17 |
| 10 | 148.7; 17 | 140.8; 11 |
| mean (deviation) | 146.5 (11.8); 11.7 (6.0) | 147.1 (15.2); 12.2 (3.8) |
| the first hundred lives | 124.4 (15.8); 4.8 | 121.2 (16.6); 3.6 |
| the loss at batch 6000 | 45.6 to 47.6 | 45.9 to 47.9 |

The whole gradient has 147.1 (10.7); 12.0 and the encoder by e-prop
with nothing left out 141.8 (9.5); 9.5. Seed by seed the whole gradient
is 0.6 pellets and 0.3 mazes over stop 2 (the means' errors 3.0 and
1.5) and nought and 0.2 mazes under stop 3 (4.5, 1.5); both are 5
pellets and 2 or 3 mazes over the encoder by e-prop that had the
predictor's way back (4.6 and 1.8; 4.4 and 1.3). So the encoder has no
need of what comes back through the predictor: he plays as with
backpropagation whole, and if anything better than with that way kept.
The batches' loss is the same, the SVReg term as small and as many
neurons silent: nothing gives way.

What is then left of backpropagation in the encoder's learning is one
row of weights: a head's error times its own row, at the readouts. His
own predictor still learns its weights by it beside the encoder; the
spiking one learned by e-prop was not put in its place in the batches.

Played on these encoders with it: on each one's latents a spiking
predictor with a readout an action learned by e-prop
(`build/jepa/sp/both_cut.sh`; the three lives that began when twenty
runs had the GPU's memory full had not their model, their first lines
not their encoder's run's, and were run again: `redo.sh`). The latents
are harder to guess, for his own predictor as for the spiking one: of
no change it leaves 0.53 (the place 0.28) on stop 2's and 0.51 (0.19)
on stop 3's, where 0.47 (0.08) before. The second hundred lives:

| seed | both by e-prop on stop 2's encoders | on stop 3's |
|---|---|---|
| 1 | 137.6; 9 | 112.0; 4 |
| 2 | 176.0; 20 | 145.5; 10 |
| 3 | 131.9; 16 | 160.8; 19 |
| 4 | 150.4; 11 | 132.9; 4 |
| 5 | 153.8; 11 | 141.1; 7 |
| 6 | 146.5; 9 | 112.2; 1 |
| 7 | 150.1; 9 | 138.0; 6 |
| 8 | 93.0; 2 | 156.2; 14 |
| 9 | 169.2; 17 | 155.7; 4 |
| 10 | 123.4; 8 | 156.8; 14 |
| mean (deviation) | 143.2 (23.7); 11.2 (5.2) | 141.1 (17.8); 8.3 (5.8) |
| the first hundred lives | 117.4 (16.0); 3.8 | 112.6 (11.4); 2.0 |

All the settings, ten seeds each, the second hundred lives:

|  | pellets a life | mazes of 100 |
|---|---|---|
| the whole gradient, his own predictor | 147.1 (10.7) | 12.0 (2.7) |
| the encoder by e-prop | 141.8 (9.5) | 9.5 (4.1) |
| the encoder by e-prop, stop 2 | 146.5 (11.8) | 11.7 (6.0) |
| the encoder by e-prop, stop 3 | 147.1 (15.2) | 12.2 (3.8) |
| both by e-prop | 138.2 (16.2) | 7.6 (5.0) |
| both by e-prop, stop 2's encoders | 143.2 (23.7) | 11.2 (5.2) |
| both by e-prop, stop 3's encoders | 141.1 (17.8) | 8.3 (5.8) |

With stop 2's encoders and the spiking predictor, every synapse of the
two learned by e-prop and nothing of the prediction's error back
through a predictor, he is 3.9 pellets a life and 0.8 mazes under the
whole gradient seed by seed (the means' errors 6.0 and 1.4), ahead on
five seeds of ten: no difference that ten seeds show. What they do show
is the spread: 93 to 176 pellets where the whole gradient has 130 to
165. A spiking predictor learned by e-prop makes the lives depend more
on the seed whatever encoder it is on (deviations 16 to 24 where 10 to
15 with his own predictor). On stop 3's encoders it is 5.9 pellets and
3.7 mazes under (7.2, 2.1).

`test/Integration/jepa_pacenv.test` runs `explore.ent` both ways and the
check; `jepa_encoder.test` the encoder's; `jepa_predictor.test` the
predictor's (where Mojo is); `jepa_learn_map.test` a few batches of the
training; `jepa_encoder_gpu.test` the GPU's batches against those here;
`jepa_learn_map_state.test` a few batches with the carried state, to the
planner in the maze with pellets (the last two where there is a GPU).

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
| `check/probe.py` | whether the latents hold a map: position and map R², distance rank correlation, jaggedness |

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
(the latents' moved in `Latents` on ent's side, so the rows' layout
across the call is checked too): within a millionth of the largest.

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
check; `jepa_encoder.test` the encoder's; `jepa_predictor.test` the
predictor's (where Mojo is); `jepa_learn_map.test` a few batches of the
training.

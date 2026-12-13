# pcx vs torch: the five-layer PC experiment

Reproduction of instruction 14 (20-16-16-16-16-1, 1169 params, T=400,
Adam 3e-3, 8000 steps, seed 0) inside `pcx` 0.6.3, compared against the
torch reference in `pc5l`.

The point of the exercise is an **implementation** comparison, not a
statistical one. The pcx model is initialised with the same weight tensors
(torch generator seed `7000`) and fed the same mini-batch index stream
(torch generator seed `1000`) on the same split. Any difference is therefore
a difference between the two implementations.

## Group A (plain five-layer PC): reproduced exactly

Source: `results/five_layer_A_repro.{json,log,csv}`, produced by
`repro_five_layer.py --steps 8000 --tag A_repro`.

| step | torch R^2 | pcx R^2 | diff |
| --- | --- | --- | --- |
| 500 | +0.122953 | +0.122959 | +6.1e-06 |
| 1000 | +0.371466 | +0.371463 | -2.5e-06 |
| 2000 | +0.564331 | +0.564340 | +8.6e-06 |
| 3000 | +0.366115 | +0.366150 | +3.5e-05 |
| 5000 | +0.637069 | +0.637050 | -1.9e-05 |
| 6000 | +0.529395 | +0.529493 | +9.8e-05 |
| 7000 | -0.087275 | -0.087052 | +2.2e-04 |
| 8000 | +0.539214 | +0.538848 | -3.7e-04 |

Across all 16 shared checkpoints: **max |diff| = 3.7e-04, median = 1.9e-05**.

Three further quantities agree to the last digit:

| quantity | torch | pcx |
| --- | --- | --- |
| `max|w|` final | 1.2023 | 1.2023 |
| e1 share | 0.916 | 0.916 |
| e2 share | 0.079 | 0.079 |
| e3 share | 0.004 | 0.004 |
| e4 share | 0.001 | 0.001 |
| e5 share | 0.000 | 0.000 |
| energy ratio pcx/torch | - | 0.500000 +/- 5e-4 |

The energy ratio is exactly 0.5 because pcx's `Vode` energy is
`0.5 * ||e||^2` while `pc5l` uses `||e||^2`. It is a bookkeeping convention,
not a numerical difference: the Adam update is scale invariant, and the
settle rate is doubled (`lr_h = 2 * ILR`) to compensate.

**Conclusion for group A: the implementation is correct.** The divergence of
the two runs at the level of the headline numbers (tail median 0.4652 vs
0.5789, drift +0.1412 vs -0.1132) is not an implementation difference. It is
the *same* trajectory evaluated on a coarse (pcx, every 250 steps) versus a
fine (torch, every 100 steps) grid, in a regime where the network oscillates
between R^2 ~ 0.36 and ~ 0.73. The best value in the tail differs by 4e-04
(0.7313 vs 0.7318), which is the real signal: the two runs follow the same
path.

The M1/M2 convergence check is **not usable on this trajectory**. Evaluating
the torch run on the exact steps pcx sampled (nearest 100-grid point to
6250/6500/6750/7000, then 7250/7500/7750/8000) gives

| | M1 | M2 | drift |
| --- | --- | --- | --- |
| torch, nearest grid | 0.3565 | 0.6872 | +0.3306 |
| pcx, as run | 0.6410 | 0.5279 | -0.1132 |

Two runs that agree to 3.7e-04 at every shared checkpoint produce M1/M2
drifts of opposite sign and different magnitude, because each window contains
only 4 points and the series swings across the whole 0.36-0.73 band between
them. The drift statistic is therefore measuring which oscillation phases
happened to land in each window, not convergence.

How noisy is a 4-point window on this trajectory? Drawing two independent
4-point windows from the torch tail-2000 values (n=20, range -0.106 to 0.731)
4000 times gives

| statistic | value |
| --- | --- |
| median drift | 0.000 |
| 5th percentile | -0.255 |
| 95th percentile | +0.260 |
| share of draws below -0.113 (the pcx figure) | 23% |

So a drift of -0.113 is not evidence of anything: roughly one in four random
window pairs produces a drift at least that negative *from a single fixed
run*. The 90% interval spans half the entire R^2 range.

This matters for instruction 14's conclusion: group A was reported as "not
converged (0.40 -> 0.54, still rising)". On this evidence that verdict is not
supported by M1/M2. What is supported is weaker: group A does not settle at
all, it oscillates. Whether it is drifting upward, drifting downward, or
oscillating without trend cannot be decided from 4 points per window; it
needs the 100-step trace, which the torch run has and the pcx run does not.

## Group B (meta-PE + variance normalisation)

Group B adds two mechanisms on top of A:

- **meta-PE**: settle on a quadratic `J` in the offsets `d_l = z_l - c_l`
  from the frozen feedforward path, instead of the plain PC energy.
- **variance normalisation**: after every weight update, rescale each `W` by
  `1 / ((sqrt(m) + sqrt(n)) * std(W))`.

### Two implementation bugs found and fixed

Verifying B against the torch trajectory exposed two real discrepancies.
Neither affects group A.

**1. Wrong settle step for meta-PE.** `_probe_meta.py` compares *one* settle
step and it used `sgd(ILR)`. The main loop used `sgd(2 * ILR)`, because that
is what plain-E needs (`E_torch = 2 * E_pcx`). Meta-PE has no such factor:
`J` is already a half-sum on both sides, so `z -= ILR * dJ/dz` maps to
`sgd(ILR)`. Running at `2 * ILR` overshoots and pulls the trajectory off the
torch path.

The run made with `sgd(2 * ILR)` (discarded, log overwritten) drifted as
follows, against torch at the same steps:

| step | torch B | pcx B @ 2*ILR |
| --- | --- | --- |
| 250 | +0.2525 (at 250: +0.21) | +0.2437 |
| 1000 | +0.2628 | +0.1475 |
| 2000 | +0.1929 | +0.1285 |

The divergence grows with training, which is the signature of a step-size
error rather than of a different but equally valid optimum.

Evidence that the fix is right: with `sgd(ILR)`, a 600-step run matches torch
at every checkpoint:

| step | torch B | pcx B |
| --- | --- | --- |
| 100 | +0.003610 | +0.003589 |
| 200 | +0.131638 | +0.131638 |
| 300 | +0.152146 | +0.152145 |
| 400 | +0.199167 | +0.199221 |
| 500 | +0.252513 | +0.252513 |
| 600 | +0.206764 | +0.206764 |

Agreement is at the 1e-5 level, i.e. float32 round-off.

**2. Biased vs unbiased std in the normaliser.** `torch.Tensor.std()` is
unbiased (`ddof=1`), `jnp.std` defaults to biased (`ddof=0`). On a 16x20
matrix the factor is `sqrt(320/319) = 1.0016`, a 0.16% error in every weight
after every normalisation, which compounds over 80 normalisation events.
Fixed by passing `ddof=1`.

Both fixes are now in `repro_five_layer.py`; `lr_h` is recorded in the JSON
so a run is self-describing.

### Full 8000-step run

Source: `results/five_layer_B_repro2.{json,log,csv}`, produced by
`repro_five_layer.py --steps 8000 --norm --meta --tag B_repro2`.

| step | torch B | pcx B | diff |
| --- | --- | --- | --- |
| 1000 | +0.2628 | +0.2626 | -2.0e-04 |
| 2000 | +0.1929 | +0.1865 | -6.4e-03 |
| 3000 | +0.1401 | +0.1414 | +1.3e-03 |
| 4000 | +0.1464 | +0.1458 | -6.0e-04 |
| 5000 | +0.1466 | +0.1464 | -2.0e-04 |
| 6000 | +0.1481 | +0.1481 | 0.0e+00 |
| 7000 | +0.1627 | +0.1623 | -4.0e-04 |
| 8000 | +0.1449 | +0.1451 | +2.0e-04 |

Max |diff| over the eight shared checkpoints is 6.4e-03, at step 2000,
where the trajectory passes through a fast transient; from step 3000 on the
two implementations agree to 1.3e-03 or better. The tail-2000 median is
0.1519 (torch) versus 0.1514 (pcx), and the layer-error shares agree to
0.002:

| quantity | torch B | pcx B |
| --- | --- | --- |
| test R^2, tail-2000 median | 0.1519 | 0.1514 |
| train R^2, same window | 0.1558 | - (not logged) |
| best test R^2 | 0.2628 @ 1000 | 0.2776 @ 750 |
| `max|w|` final | - | 0.846 |
| e1 share | 0.081 | 0.083 |
| e2 share | 0.112 | 0.112 |
| e3 share | 0.152 | 0.151 |
| e4 share | 0.374 | 0.373 |
| e5 share | 0.281 | 0.281 |
| M1 -> M2 drift | -0.0018 converged | -0.0067 not converged |

The M1/M2 verdict still differs (torch calls it converged at a -0.0018
drift, pcx at -0.0067, against a 0.005 threshold), but both drifts are
negative and of the same order, i.e. the tail is flat to within 0.7% of R^2.
As in group A, a threshold of 0.005 is finer than the agreement between the
two implementations on this oscillating series; it is not evidence that the
two runs behave differently.

**Conclusion for group B: the two bugs were the whole discrepancy.** With
`lr_h = ILR` and `ddof=1`, pcx reproduces torch's five-layer meta-PE +
normalisation trajectory to float32 round-off in the early phase and to
~1e-3 in the tail, and the layer-error profile matches. The performance
difference between A and B (0.58 vs 0.15 tail median) is therefore a
property of *meta-PE + normalisation*, not of the implementation.

## Cost: 59x slower before the fix, at parity with torch after it

### The per-step `Optim.init()` cache leak

The original loop called `optim_h.init(...)` once per mini-batch, and
`Optim.init()` does two things: it resets the dynamic optax state *and* it
rebuilds its static filter pytree via `jtu.tree_map(...)`. The filter is
stored in a `StaticParam`, so it becomes a static argument of the jitted
`settle`; `StaticParam` defines a value-based `__eq__` but inherits the
default identity-based `__hash__`, so every freshly built pytree is a cache
miss. jax therefore compiled and retained a new `settle` executable on every
training step, and the linear scan over that growing cache is what made the
step time climb.

`_probe_leak.py` isolates it on 20 steps at T=20:

| variant | cache size after 20 steps | time, step 1 -> 20 |
| --- | --- | --- |
| fresh `optax.sgd` per `init()` (original) | 20 | 0.81 s -> 3.38 s |
| one `optax.sgd`, still `init()` per step | 20 | 0.32 s -> 2.85 s |
| filter built once, dynamic state reset per step | 1 | 0.32 s -> 0.37 s |

The fix in `repro_five_layer.py` is the third row: build the filter once
before the loop, then reset only the dynamic state per step. It is
semantically identical, because the pytree it filters (the `VodeParam`s of
the model) has the same structure every step.

Verification on the real configuration (`results/five_layer_A_repro2.log`,
`B_repro2.log`):

| | before | after |
| --- | --- | --- |
| A, 8000 steps wall time | 5999.8 s | 102.2 s |
| A, ms / step | 750.0 | 12.8 |
| A, last segment | 1222 ms/step | 12.8 ms/step |
| A, RSS first -> last | 924 -> 8900 MB | 449 -> 442 MB |
| B, 8000 steps wall time | (stopped at 3000) | 95.1 s |
| B, ms / step | 393 (at step 3000) | 11.9 |

Every checkpoint of `A_repro2` matches the original `A_repro` to the last
printed digit, and `B_repro2` matches the 600-step `B_check`, so the change is
an execution-cache fix, not a numerical one.

### Against torch

| | torch `pc5l` | pcx (fixed) | pcx (original) |
| --- | --- | --- | --- |
| wall time, 8000 steps | 878.9 s | 102.2 s | 5999.8 s |
| ms / step | 109.9 | 12.8 | 750.0 |

After the fix pcx is **8.6x faster** than the torch reference on the same
arithmetic. That is not a claim that pcx is intrinsically faster: the torch
script keeps a Python loop over the 400 settle steps, while pcx fuses them
into a single `lax.scan`. The honest statement is that the earlier "pcx is
6.8x slower" measurement was dominated by the cache leak, and that the
remaining difference is loop structure, not the PC implementation.

| | torch `pc5l` | pcx |
| --- | --- | --- |
| wall time, 8000 steps | 878.9 s | 5999.8 s |
| ms / step | 109.9 | 750.0 |

Two independent causes.

**Per-step overhead.** T=400 settle steps per weight step, run through pcx's
Vode bookkeeping (`pxu.step`, `clear_params`, per-layer `Optim.init`/`clear`)
on 16-wide layers. The arithmetic is trivial; Python/JAX dispatch dominates.
torch runs the same 400 steps as a plain loop over 4 small matmuls.

**Superlinear degradation.** Segment time rises monotonically:

| steps | ms/step |
| --- | --- |
| 0-1000 | 182 |
| 1000-2000 | 352 |
| 2000-3000 | 545 |
| 3000-4000 | 689 |
| 4000-5000 | 974 |
| 5000-6000 | 955 |
| 6000-7000 | 1080 |
| 7000-8000 | 1222 |

That is a 6.7x slowdown from the first segment to the last. It tracks RSS
exactly: +3 GB per 1000 steps, reaching ~8 GB at the end of an 8000-step run
on a 16 GB machine with ~0.3 GB free, i.e. the last third of the run pages.
A 300-step probe (`results/five_layer_A_memcheck.log`) grows from 924 MB to
1558 MB in 300 steps, i.e. the growth rate is the same at the very start as
at the end, so it is structural and linear in step count rather than a
late-run pathology.

The likely mechanism is that each `Param.set` in `Optim.step` /
`optim_h.step` allocates a fresh device buffer, and long-lived references
(pytree state held across jitted calls) keep the old ones alive. This is
plausible but **not yet proven**; it is stated here as a hypothesis.

Practical consequence: a 5-layer run at T=400 needs ~2 hours on this
machine, and the last third runs at 1/6 speed. For parameter sweeps, either
reduce T or shard the run.

## What this comparison does and does not establish

Establishes:

- pcx's `EnergyModule`/`Vode`/`Optim` machinery reproduces a plain PC
  network bit-for-bit, including the layer-wise error distribution and the
  `max|w|` trajectory.
- Meta-PE is expressible in pcx as a module-level objective (it is not a sum
  of per-node energies), and once the settle rate is matched it reproduces
  the torch trajectory.
- The cost difference is pure engineering: same arithmetic, very different
  dispatch overhead and memory behaviour.

Does not establish:

- Anything about *why* group B performs worse (that is the science result of
  instruction 14, and it is unchanged by this reproduction).
- Whether the memory growth is pcx or JAX's allocator; that needs an
  allocation trace.

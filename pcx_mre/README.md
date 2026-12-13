# pcx minimal reproduction

Smallest self-contained check that [`pcx`](https://github.com/liukidar/pcx) works
end to end in this repository: train a predictive-coding network on the same
synthetic regression task used by `pc/reg_pc_sweep.py`.

## What it does

- Data: `z ~ N(0,1)^10`, `x = [z + 0.2 n1, z + 0.2 n2]`, `y = f_true(z)`
  (same generator and standardization as `pc/reg_pc_sweep.py`).
- Model: `20 -> 16 -> 1` PC network (`pxc.EnergyModule` + `pxc.Vode` per
  layer, tanh hidden layer, frozen output layer).
- Training: 400 steps x (STATUS.INIT forward -> 50 inference steps ->
  1 weight step), exactly the three-phase PC loop from
  `pcx/examples/0_two_moons.ipynb`.

## Run

From the repository root (Windows, CPU-only):

```powershell
.\.venv\Scripts\python.exe pcx_mre\mre_regression.py
```

Other seeds / shorter runs:

```powershell
.\.venv\Scripts\python.exe pcx_mre\mre_regression.py --seed 1
.\.venv\Scripts\python.exe pcx_mre\mre_regression.py --steps 100
```

## Pass criteria

The script exits with code `0` only if all four hard checks pass:

| check | meaning |
| --- | --- |
| `energy_decreased` | after training, 50 inference steps on a fixed test batch drive the energy below 50% of its first value |
| `energy_improved` | that same probe settles to below 50% of the energy of the untrained network |
| `r2_threshold` | pure-forward test R^2 >= 0.20 |
| `r2_gain` | test R^2 improves by >= 0.10 over the untrained network |

Reference run (`--seed 0`, Windows 11, CPU, ~46 s):

```
before training: test R^2 -0.0298 | probe energy 75.8819 -> 61.8156 over 50 steps
step  400 | test R^2 +0.8190
after training: test R^2 +0.8190 (gain +0.8489) | probe energy 16.7717 -> 1.1644
checks: {'energy_decreased': True, 'energy_improved': True,
         'r2_threshold': True, 'r2_gain': True}
PASSED: pcx works end to end on this data.
```

## Outputs

`pcx_mre/results/mre_s<seed>.log` and `.json` record the config, per-step
weight-step energy, the settle-probe energy traces, test R^2 at several
checkpoints, package versions, platform, and elapsed time.

## Notes

- Requires the JAX stack pinned in `requirements.txt`
  (`pcx==0.6.3`, `jax==0.4.38`, `jaxlib==0.4.38`, `optax==0.2.5`,
  `equinox==0.11.12`); installed in `.venv`.
- Pure forward passes are used for R^2, following `HANDOFF.md`: report
  forward-pass R^2, never settled energy, as model quality.
- `pcx_mre/` deliberately does not import anything from `pc/` so the MRE
  stays a standalone library smoke test.

## Five-layer reproduction of instruction 14

`repro_five_layer.py` reproduces the `pc5l` experiment (20-16-16-16-16-1,
1169 params, T=400, Adam 3e-3, 8000 steps) inside pcx, and
`_probe_meta.py` / `_dump_meta.py` check the two implementations against each
other at the level of a single settle step.

The two runs are made comparable on purpose: the pcx model is initialised with
the *same* weights (torch generator seed + 7000) and fed the *same* mini-batch
index stream (generator seed + 1000) as `pc5l/run5.py`, on the same split. Any
difference in the numbers is therefore an implementation difference, not
sampling noise.

Mapping between the implementations:

| quantity | `pc5l/net5.py` | `pcx_mre/repro_five_layer.py` |
| --- | --- | --- |
| input | `z[0]` clamped to `x` | input activation, not a Vode |
| hidden state | `z[l] = tanh(W z[l-1] + b)` | `Vode(tanh(Linear(...)))` |
| output | `z[L]` clamped to `y` | last Vode with `h.frozen = True` |
| energy | `E = sum_l ||e_l||^2` | `sum_l 0.5 ||e_l||^2` (factor 2, Adam-invariant) |
| inference | `z -= 0.02 dE/dz` | `sgd(0.04)` on the half energy |
| weights | `Adam(3e-3)` on `-dE/dW / n` | `adam(3e-3)` on `dE_half/dW` |

Commands (from the repository root):

```powershell
# group A: plain five-layer PC
.\.venv\Scripts\python.exe pcx_mre\repro_five_layer.py --steps 8000 --tag A_repro

# group B: meta-PE inference + variance normalisation
.\.venv\Scripts\python.exe pcx_mre\repro_five_layer.py --steps 8000 --tag B_repro --meta --norm

# the two halves of B, to separate the effects
.\.venv\Scripts\python.exe pcx_mre\repro_five_layer.py --steps 8000 --tag B_meta --meta
.\.venv\Scripts\python.exe pcx_mre\repro_five_layer.py --steps 8000 --tag B_norm --norm

# side-by-side table against the torch baseline
.\.venv\Scripts\python.exe pcx_mre\compare_five_layer.py --pcx-tag A_repro
```

The settle loop is fused into one `lax.scan`, which is bit-identical to calling
the single-step version T times (`_probe_scan.py`) but much faster than an
unfused loop.

Cost, measured (`--tag A_repro2`, Windows 11, CPU, 16 GB RAM):

| | torch `pc5l` | pcx (fixed) | pcx (original, leaking) |
| --- | --- | --- | --- |
| wall time, 8000 steps | 878.9 s | 102.2 s | 5999.8 s |
| ms / step | 109.9 | 12.8 | 750.0 |

An early version of this script called `optim_h.init(...)` once per
mini-batch. `Optim.init()` also rebuilds its *static* filter pytree, which is
a fresh object identity and therefore a fresh `jax.jit` cache key, so jax
compiled and retained one `settle` executable per training step. That single
line caused both the linear RSS growth (~3 GB per 1000 steps, ending at ~8 GB
and paging) and the 6.7x in-run slowdown (182 -> 1222 ms/step).

The fix builds the filter once and resets only the dynamic optimizer state per
step; it is semantically identical because the filtered pytree has the same
structure every step. `_probe_leak.py` isolates the effect on 20 steps:
per-step `init()` leaves 20 cached executables and 0.81 -> 3.38 s, the hoisted
filter leaves 1 and 0.32 -> 0.37 s.

All `A_repro2` and `B_repro2` checkpoints match the leaking runs to the last
printed digit, so the speedup is pure execution-cache hygiene and does not
affect any reported R^2. After the fix pcx is *faster* than the torch
reference, but that is a loop-structure difference (torch keeps a Python loop
over the 400 settle steps, pcx fuses them into one `lax.scan`), not a property
of the PC implementation.

Meta-PE cannot be written as a per-Vode `energy_fn` because `r_l` couples three
Vodes. It is implemented instead as a module-level objective passed to the same
`value_and_grad` + SGD machinery, so the weight update stays the plain PC rule
exactly as in `pc5l`.

## Layout

| path | contents |
| --- | --- |
| `mre_regression.py` | the minimal end-to-end pcx check (entry point) |
| `repro_five_layer.py` | five-layer reproduction of instruction 14 |
| `compare_five_layer.py` | side-by-side table, torch `pc5l` vs pcx |
| `pc_*.py` | the Meta-PCN / deriv-freeze / T-sweep experiments |
| `REPORT_*.md` | one report per experiment, every number recomputable from JSON |
| `results/` | checkpoints and JSON/CSV produced by the runs above |
| `attic/` | dev-time probes kept for provenance; not part of the pipeline |

Numbered claims in the reports are audited by `_p8_audit.py`, which recomputes
364 values from the raw JSON. Run it after touching any checkpoint:

```powershell
.\.venv\Scripts\python.exe pcx_mre\_p8_audit.py
```

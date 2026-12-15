# ePC reproduction check

Single seed (0). Paper numbers are mean +- 1 std over 5 seeds.

Every hyperparameter below is taken verbatim from Appendix E (Tables E.1-E.6); nothing was tuned here.


| cell | ours | paper | delta | verdict |
| --- | --- | --- | --- | --- |
| T1 MLP/MNIST/MSE/ePC | 98.05 | 98.28 +- 0.09 | -0.23 | ok |
| T1 MLP/MNIST/CE/ePC | 98.41 | 98.11 +- 0.08 | +0.30 | ok |
| T1 MLP/MNIST/MSE/sPC | 98.04 | 98.42 +- 0.08 | -0.38 | ok |
| T1 MLP/MNIST/MSE/BP | 98.17 | 98.30 +- 0.15 | -0.13 | ok |
| T1 MLP/MNIST/CE/BP | 98.39 | 98.13 +- 0.08 | +0.26 | ok |
| D.1 DeepMLP/MNIST/MSE/ePC | 96.65 | 97.11 +- 0.39 | -0.46 | ok |
| D.1 DeepMLP/MNIST/MSE/BP | 97.80 | 97.89 +- 0.15 | -0.09 | ok |
| T1 MLP/Fashion/MSE/ePC | - | 87.02 +- 0.24 | - | not run |

## Run details

| cell | layers | params | iters | e/w lr | epochs | fit (s) |
| --- | --- | --- | --- | --- | --- | --- |
| epc_mnist_mlp_mse | 4 | 134794 | 4 | 0.05/0.0001 | 25 | 587 |
| epc_mnist_mlp_ce | 4 | 134794 | 4 | 0.001/0.0001 | 20 | 410 |
| spc_mnist_mlp_mse | 4 | 134794 | 16 | 0.01/0.0001 | 25 | 1028 |
| bp_mnist_mlp_mse | 4 | 134794 | 1 | 0.1/0.0003 | 16 | 163 |
| bp_mnist_mlp_ce | 4 | 134794 | 1 | 0.1/0.0001 | 20 | 206 |
| epc_deep_mnist_mse | 20 | 398986 | 4 | 0.001/0.0001 | 14 | 844 |
| bp_deep_mnist_mse | 20 | 398986 | 1 | 0.1/0.0003 | 22 | 336 |

## Step cost

Measured on the deep MLP with batch 64, `bench_step.py`: t(iters) = 0.030 + 0.00995*iters seconds.
This matches the paper's reported 45 min for 5 epochs at iters=64 on a GTX 1080 Ti, so the implementation is not silently falling back to CPU.

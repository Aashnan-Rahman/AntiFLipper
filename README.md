# AntiFLipper

AntiFLipper studies label-flipping defenses for federated image classification.
The current runner includes class-conditional accuracy feedback, a last-layer
consistency check, and a limit on client exclusions. It also includes baselines
and ablations for MNIST, CIFAR-10, and CIFAR-100.

This repository is a curated export of the project's code history. Retained
commits use their original development dates. `Code/` contains the legacy
implementation. `Code_Journal_Experiments/` contains the current runner and
the code that generates its experiment manifests.

## Run the experiments

Use Python 3.10 or newer. For GPU runs, install the PyTorch build for your CUDA
environment before installing the remaining requirements.

```sh
cd Code_Journal_Experiments
python -m pip install -r requirements.txt
python self_test.py
python cli.py run --profile smoke
```

The smoke profile uses synthetic data to test the pipeline. The following
profiles generate the evaluation schedules:

| Profile | Experiments |
| --- | --- |
| `core` | Main baseline comparisons, heterogeneity, attacker fractions, and report faking |
| `cr` | Class-conditional residual and exclusion-cap variants |
| `fltrust_fix` | FLTrust variant with separate BatchNorm buffer handling |
| `rev` | Skew and report faking, matched ablations, and sensitivity |
| `rev2` | Sample-weighted FedAvg and partial-flip controls |
| `rev3` | Partial participation and additional partial-flip baselines |
| `jrn` | CIFAR-100, 100-client CIFAR-10, and experiments with alternative class references and trust weighting |
| `rev4` | Intermittent and delayed label flips on CIFAR-10, and trust-parameter sensitivity on MNIST |

Inspect a schedule before running it:

```sh
python cli.py plan --profile core
python cli.py run --profile core --workers 1
python cli.py analyze --profile core
```

The runner saves per-run logs and metrics in `results/` and aggregate summaries
in `analysis/`. The dataset cache, checkpoints, and run outputs are local.

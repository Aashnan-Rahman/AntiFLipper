# AntiFLipper

AntiFLipper detects and mitigates label-flipping attacks in federated image
classification. The current implementation uses class-conditional accuracy
feedback and a final-layer update consistency check. The experiment runner
supports MNIST, CIFAR-10, and CIFAR-100 and includes baselines and ablations.

## Quick start

Use Python 3.10 or newer. For GPU experiments, install a PyTorch build that
matches your CUDA environment before installing the remaining dependencies.

~~~sh
git clone https://github.com/Aashnan-Rahman/AntiFLipper.git
cd AntiFLipper/Code_Journal_Experiments
python -m pip install -r requirements.txt
python self_test.py
python cli.py run --profile smoke --workers 1
~~~

The smoke profile uses synthetic data and runs on CPU. Dataset profiles
download the public datasets on first use.

## Reproduce experiments

From the runner directory, generate a schedule, run it, and summarize the
outputs. Change the profile to select a different experiment group.

~~~sh
python cli.py plan --profile core
python cli.py run --profile core --workers 1
python cli.py analyze --profile core
python cli.py benchmark --profile core
~~~

| Profile | Experiments |
| --- | --- |
| `smoke` | Small synthetic checks of the training and aggregation pipeline |
| `core` | Main comparisons, heterogeneity, attacker fractions, and report faking |
| `full` | Core experiments plus optional partial-flip and ablation runs |
| `cc_v2` | Updated consistency-check experiments |
| `cr` | Class-conditional residual and exclusion-cap variants |
| `fltrust_fix` | FLTrust baseline with separate BatchNorm buffer handling |
| `rev` | Skew and report faking, matched ablations, and sensitivity |
| `rev2` | Sample-weighted FedAvg and partial-flip controls |
| `rev3` | Partial participation and additional partial-flip baselines |
| `jrn` | CIFAR-100, 100-client CIFAR-10, and class-reference and trust-weighting variants |
| `rev4` | Intermittent and delayed flipping on CIFAR-10 and trust sensitivity on MNIST |
| `c100pilot` | Attack-free CIFAR-100 pilot comparing two ResNet-18 training recipes |
| `c100v2` | CIFAR-100 experiments of `jrn` rerun with the CIFAR-stem ResNet-18 and augmentation |

Use the same command to resume an interrupted run. Use the matched-workload
benchmark to compare server costs. For training-time comparisons, keep the
hardware and worker count fixed and avoid running other jobs on the same GPU.

### Launchers and progress

In the runner directory, use `bash run_all.sh smoke 1` on Linux or
`.\run_all.cmd smoke 1` on Windows. Watch a run with
`python monitor.py --profile core --watch`.

Saved configurations and per-round metrics are in `results/<profile>/`.
Aggregate reports are in `analysis/<profile>/`. The benchmark writes timing
results under the profile's analysis directory.

## Repository layout

- [Code_Journal_Experiments/](Code_Journal_Experiments/) contains the current
  implementation, experiment profiles, launcher scripts, and analysis code.
- [Code/](Code/) contains the original implementation and legacy notebooks.

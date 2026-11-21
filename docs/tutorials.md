# Training tutorials

[Home](../README.md) · [Configuration reference](../configs/README.md) · [Command index](../TASK.md)

Start with the [CIFAR-10 quick start](../README.md#quick-start), then choose a training workflow below. All commands run from the repository root.

## Installation options

Use Python 3.10. The pinned dependencies are PyTorch 2.5.1, torchvision 0.20.1, NumPy 2.2.6, and Pillow 9.4.0.

On Linux, create an environment:

~~~bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip --index-url https://pypi.org/simple
~~~

Install **one** PyTorch build, then install the remaining dependencies.

| Device | PyTorch installation |
|---|---|
| NVIDIA GPU, CUDA 12.4-compatible driver | `python -m pip install --no-deps torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124` |
| CPU | `python -m pip install --no-deps torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu` |

~~~bash
python -m pip install -r requirements.txt --index-url https://pypi.org/simple
python -m pip check
~~~

See the [official PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/#v251) for this version.

On Windows PowerShell, create and activate the environment with:

~~~powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip --index-url https://pypi.org/simple
~~~

Then use the same PyTorch and requirements commands. Use `curl.exe` for the downloads below and `New-Item -ItemType Directory -Force` in place of `mkdir -p`.

Example JSON files select `cuda:0`. On Linux, choose the physical GPU with `CUDA_VISIBLE_DEVICES`:

~~~bash
CUDA_VISIBLE_DEVICES=1 python main.py --config configs/cifar10_pld_seq.json
~~~

For CPU runs, create a configuration copy with `"device": "cpu"`, `"num_workers": 0`, and `"pin_memory": false`. GPU execution is recommended for full training; CPU execution is convenient for the [small numerical checks](#numerical-checks).

## Datasets

Prepare the datasets needed for your experiment:

~~~bash
python scripts/prepare_data.py cifar10 fmnist mnist --root ../dataset
python scripts/prepare_data.py cifar10 fmnist mnist --root ../dataset --verify-only
~~~

You can list a single dataset, such as `cifar10`. The script downloads the official torchvision datasets. Set `data.root` in your JSON to use another location.

| Dataset | Configuration prefix | Train | Validation | Test |
|---|---|---:|---:|---:|
| CIFAR-10 | `cifar10` | 40,000 | 10,000 | 10,000 |
| Fashion-MNIST | `fmnist` | 50,000 | 10,000 | 10,000 |
| MNIST | `mnist` | 50,000 | 10,000 | 10,000 |

The last 10,000 images of the official training split form the validation set. Images are converted to 32 × 32 grayscale and normalized by each image's maximum value. Training augmentation is configured per experiment; validation and test preprocessing is deterministic. Optical-dynamics PNNs additionally subtract `input_center=0.5` at the first digital layer.

For offline use, prepare the dataset on a connected machine and copy this directory layout:

~~~text
dataset/
  cifar-10-batches-py/
    data_batch_1 ... data_batch_5
    test_batch
    batches.meta
  FashionMNIST/raw/
    train-images-idx3-ubyte
    train-labels-idx1-ubyte
    t10k-images-idx3-ubyte
    t10k-labels-idx1-ubyte
  MNIST/raw/
    train-images-idx3-ubyte
    train-labels-idx1-ubyte
    t10k-images-idx3-ubyte
    t10k-labels-idx1-ubyte
~~~

Keep the extracted IDX files in the `raw` directories. The `--verify-only` command checks the copied dataset. Dataset use follows the terms of its original provider.

## Teachers

Choose a pretrained CNN teacher or train one from scratch. Distillation reads the teacher architecture and weights from its checkpoint and keeps the teacher frozen throughout student training.

### Pretrained teachers

The [v1.0.0 release](https://github.com/MegaKeqing/PhysicalLocalDistillation/releases/tag/v1.0.0) contains CIFAR-10 and Fashion-MNIST CNN teachers. Download the teacher needed for your workflow into its configured location:

~~~bash
mkdir -p checkpoint/teacher_model/cifar10 checkpoint/teacher_model/fmnist
curl --fail --location https://github.com/MegaKeqing/PhysicalLocalDistillation/releases/download/v1.0.0/cifar10_teacher.pt -o checkpoint/teacher_model/cifar10/best.pt
curl --fail --location https://github.com/MegaKeqing/PhysicalLocalDistillation/releases/download/v1.0.0/fmnist_teacher.pt -o checkpoint/teacher_model/fmnist/best.pt
~~~

| File | SHA-256 |
|---|---|
| `cifar10_teacher.pt` | `c9bce9c1e3ef80d8e851ffd0d032c57dc645850216cec5bba21668bbb0311ec3` |
| `fmnist_teacher.pt` | `d6e1362f38b579e5eab8bf92c27b854ccdc08b395904bbca1de72880d11e2127` |

On Linux:

~~~bash
sha256sum checkpoint/teacher_model/cifar10/best.pt checkpoint/teacher_model/fmnist/best.pt
~~~

On PowerShell:

~~~powershell
Get-FileHash checkpoint/teacher_model/*/best.pt -Algorithm SHA256
~~~

The release checkpoints contain the model configuration and parameters needed for student training. Load checkpoints from your own runs or the project release.

### Train a CNN teacher

For a fresh teacher output directory, run:

~~~bash
python main.py --config configs/cifar10_teacher.json
~~~

The selected teacher is saved to `checkpoint/teacher_model/cifar10/best.pt`. Fashion-MNIST and MNIST use `configs/fmnist_teacher.json` and `configs/mnist_teacher.json`.

Teachers train for 200 epochs and select the highest validation accuracy. CIFAR-10 uses batch size 32, horizontal/vertical flips and crops, and AdamW weight decay 0.01. Fashion-MNIST and MNIST use batch size 64, horizontal flips and crops, and weight decay 0.0005. All use learning rate 0.001.

To keep a downloaded teacher alongside a newly trained one, choose another output directory:

~~~bash
python main.py --config configs/cifar10_teacher.json --output checkpoint/teacher_model/cifar10_from_scratch
~~~

Then set `pld.teacher_checkpoint` in a student configuration copy to `checkpoint/teacher_model/cifar10_from_scratch/best.pt`.

## Scattering PNN: BP and PLD

**Prerequisites:** CIFAR-10 data; a CIFAR-10 CNN teacher for PLD.

~~~bash
python main.py --config configs/cifar10_bp.json
python main.py --config configs/cifar10_pld.json
~~~

BP optimizes the network with label cross-entropy. Simultaneous local PLD gives every student block a separate optimizer and a teacher target on each batch. The current block's detached output becomes the next block's input. The two hidden blocks use PMSE; the classification head uses KL divergence and label cross-entropy.

Outputs are `result/cifar10_bp/` and `result/cifar10_pld/`. The latter's `best.pt` also serves as the same-architecture teacher for the TI-PLD example.

For Fashion-MNIST or MNIST, replace the `cifar10` filename prefix with `fmnist` or `mnist`. MLP students use `configs/<dataset>_mlp_pld.json`.

## Sequential PLD

**Prerequisites:** CIFAR-10 data and the CIFAR-10 CNN teacher.

~~~bash
python main.py --config configs/cifar10_pld_seq.json
~~~

The student has two scattering blocks and a classification head:

1. Collect block 0's speckles for the training, validation, and test inputs.
2. Optimize its digital layer and PMSE projection using frozen CNN targets. Select the lowest validation local loss and freeze the block.
3. Use the selected block's outputs as inputs for block 1, collect its speckles, and train its digital layer.
4. Train the classification head on the final student features, select the highest validation accuracy, and compute the final test accuracy.

The fixed responses are reused across optimization epochs. All stages use AdamW with batch size 64, learning rate 0.001, and weight decay 0.01. Each stage runs for up to 100 epochs, with at least 20 epochs and patience 10. Test labels are used for the final classification score after model selection.

Outputs are saved in `result/cifar10_pld_seq/`. In addition to final metrics and the student checkpoint, `cache/` contains stage inputs and targets, and `cache_manifest.json` records their shapes and hashes. Plan for several GB of host memory and disk space for CIFAR-10 feature caches.

## TI-PLD

**Prerequisites:** CIFAR-10 data and a same-architecture Scattering PNN teacher.

First obtain that teacher by distilling the CNN into a Scattering PNN:

~~~bash
python main.py --config configs/cifar10_pld.json
~~~

If you already completed this run in the BP/PLD tutorial, its checkpoint is ready to use. Then train the new student:

~~~bash
python main.py --config configs/cifar10_ti_pld.json
~~~

The default teacher is `result/cifar10_pld/best.pt`. The teacher and student share the architecture and use different scattering seeds.

During acquisition, block 0 receives the image and block 1 receives the teacher's first hidden representation. Both blocks' training and validation responses are collected before student optimization begins. Each digital layer learns with MSE against the matching teacher representation. The classification head trains and validates on the last **student** block applied to the teacher-provided input.

Final testing passes images through the complete student chain. Outputs are saved in `result/cifar10_ti_pld/`. Each stage uses the same optimizer budget and early-stopping settings as the sequential PLD example.

The [schedule figure](../README.md#sequential-pld-and-teacher-injection) illustrates how teacher inputs remove the dependency on upstream student training. The implementation processes the independent stages on one device.

## Optical-dynamics PNN

**Prerequisites:** grayscale CIFAR-10 data and the CIFAR-10 CNN teacher.

Each hidden block applies a digital linear transform followed by a configurable number of sinusoidal physical iterations. The example students use two 1024-dimensional hidden layers, one physical iteration, gain 1.4, and fixed gain/bias mismatch standard deviations 0.28/0.20.

### Train the same-architecture teacher

~~~bash
python main.py --config configs/single_map_cifar10_teacher.json
~~~

This trains a zero-mismatch Optical-dynamics PNN from the CNN's post-activation targets using CKA and the true physical derivative. Its checkpoint is saved to `checkpoint/teacher_model/single_map_cifar10/best.pt`.

### Train with BP or SS-DFA

~~~bash
python main.py --config configs/single_map_cifar10_bp.json
python main.py --config configs/single_map_cifar10_ss_dfa.json
~~~

BP differentiates the actual mismatched physical transformation through all iterations. SS-DFA sends the output error through fixed random feedback matrices, multiplied by `cos(gain * z)` at the first physical input. This feedback rule applies for any configured iteration count. The classification head uses the cross-entropy gradient.

### Train with local teacher targets

~~~bash
python main.py --config configs/single_map_cifar10_pld_homo.json
python main.py --config configs/single_map_cifar10_pld_hetero.json
~~~

| Configuration | Teacher | Local target | Physical backward rule |
|---|---|---|---|
| `single_map_cifar10_pld_homo.json` | Zero-mismatch Optical-dynamics PNN | Pre-activation MSE | Direct digital-layer supervision |
| `single_map_cifar10_pld_hetero.json` | CNN | Post-activation CKA | Nominal `cos(gain * z)` at the first physical input |

Both methods train and freeze one block at a time before training the head. The head objective is `0.5 CE + 0.5 temperature² KL` with `temperature=3`. Hidden blocks select the lowest validation local loss; the head selects the highest validation accuracy.

BP and SS-DFA run for 120 epochs. Local training runs for 120 epochs **per stage**. All five configurations use batch size 128, AdamW learning rate 0.001, and weight decay 0.01. The four student configurations share their initialization, hardware, and data-order seeds.

Each student writes to `result/single_map_cifar10_<method>/`. Change `hidden_dims`, `iterations`, `gain`, `physical_bias`, `sigma_gain`, and `sigma_bias` to explore other architectures and mismatch settings; see the [model reference](../configs/README.md#optical-dynamics-pnn).

## Example run results

These are **individual completed runs of the supplied JSON configurations**, using their example seeds. The [homepage](../README.md#results) presents the paper's multi-run statistics.

| Configuration | Test accuracy (%) |
|---|---:|
| `cifar10_teacher.json` | 84.73 |
| `cifar10_bp.json` | 44.66 |
| `cifar10_pld.json` | 48.69 |
| `cifar10_pld_seq.json` | 47.71 |
| `cifar10_ti_pld.json` | 44.26 |
| `fmnist_teacher.json` | 94.03 |
| `fmnist_bp.json` | 89.26 |
| `fmnist_pld.json` | 90.22 |
| `single_map_cifar10_teacher.json` | 56.97 |
| `single_map_cifar10_bp.json` | 39.42 |
| `single_map_cifar10_ss_dfa.json` | 37.49 |
| `single_map_cifar10_pld_homo.json` | 56.17 |
| `single_map_cifar10_pld_hetero.json` | 50.63 |

Each score comes from the model selected on the validation set and evaluated on the 10,000-image official test set.

## Reading and organizing outputs

Every run uses a fresh output directory. To repeat an experiment with its existing configuration:

~~~bash
python main.py --config configs/cifar10_pld_seq.json --output result/cifar10_pld_seq_run2
~~~

Paths in JSON files and CLI arguments are resolved relative to the project root. `--output` changes the current run's destination; set `pld.teacher_checkpoint` separately when selecting a different teacher.

| Output | What to read |
|---|---|
| `config.json` | Input configuration |
| `manifest.json` | Code hashes, software versions, device, and teacher identity |
| `history.csv` | Per-epoch training and validation metrics; stage-based runs include `stage` |
| `best.pt` | Validation-selected student or teacher |
| `result.json` | Final train/validation/test metrics and selection information |
| `status.json` | Current or completed run status |
| `block_<stage>_best.pt` | Selected digital layer and local-loss state in stage-based training |
| `cache/` and `cache_manifest.json` | Cached responses, features, and targets in stage-based training |

Accuracies in JSON are fractions; multiply by 100 to display percentages. In stage-based histories, read `epoch` together with `stage` to follow each block's learning curve.

Scattering stage-based runs count optical sample evaluations in `optical_measurements`. Optical-dynamics runs use `physical_measurements`, counting samples times physical iterations and separating stage transitions from current-block optimization. Pre-activation supervision optimizes the digital layer directly; post-activation supervision evaluates the current physical transformation during training and validation.

## Numerical checks

The following checks use small synthetic inputs and run on CPU:

~~~bash
python -m tests.check_core --device cpu
python -m unittest tests.check_release -v
python -m tests.check_staged --device cpu
python -m tests.check_single_map --device cpu
~~~

They cover model/loss behavior, training entry points, stage selection, gradient rules, and five-epoch repeatability for the staged trainers. Use `--device cuda:0` with `check_core`, `check_staged`, or `check_single_map` to run them on a GPU.

### Five-epoch comparison

For `teacher`, `bp`, `pld`, and `ss-dfa`, use `--check-epochs` with a fresh output directory. With the CIFAR-10 CNN teacher ready:

~~~bash
python main.py --config configs/cifar10_pld.json --check-epochs 5 --output result/cifar10_pld_check
~~~

The run writes `check_result.json` and `history.csv`. Compare all loss columns in its first five epochs with those from the corresponding full run. Use the same JSON, teacher checkpoint, software build, device type, and thread count for this exact comparison. Training enables deterministic PyTorch algorithms and records the environment in `manifest.json`.

For stage-based training, repeatability is checked with identical upstream states and feature caches; the synthetic staged checks above exercise this workflow.

### Automated training queue

On Linux with an idle NVIDIA GPU, the queue runs the CIFAR-10 and Fashion-MNIST CNN teachers, Scattering PNN BP, and simultaneous local PLD, followed by five-epoch comparisons:

~~~bash
python scripts/reproduce.py --gpu 0 --output result/reproduction
~~~

Start the queue with fresh output directories for all six configured jobs. The full runs use each JSON's `output_dir`; `--output` specifies the queue report and short-check directory. The queue trains its own teachers.

When all six full runs have already completed locally with their saved configurations, histories, metrics, and checkpoints, use:

~~~bash
python scripts/reproduce.py --checks-only --gpu 0 --output result/reproduction_checks
~~~

The report records each training result, accuracy checks, and exact agreement of the first five epochs' loss values.

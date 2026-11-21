# Physical Local Distillation

## Teacher-Defined Local Representation Targets for Training Deep Photonic Neural Networks

**Shifei Wu¹, Junjie Jiang¹, Hao Wang², Xing Fu¹, Qiang Liu¹**<br>
¹ Tsinghua University · ² City University of Hong Kong

[Overview](#overview) · [Results](#results) · [Quick start](#quick-start) · [Tutorials](docs/tutorials.md) · [Configurations](configs/README.md) · [Pretrained teachers](https://github.com/MegaKeqing/PhysicalLocalDistillation/releases/tag/v1.0.0)

PyTorch implementation of **physical local distillation (PLD)**. A frozen teacher provides intermediate representation targets for individual physical blocks, allowing each block to learn through its own local objective.

## Overview

PLD aligns intermediate student representations with targets from a pretrained teacher. The teacher can share the student's architecture or use a different architecture, such as a CNN. Each student block has its own optimizer, with gradients stopped at block boundaries.

![Physical platforms and teacher-defined local representation targets](assets/method.png)

*Two physical architectures, one learning principle: align each trainable block with a teacher-defined target.*

- **Two physical architectures.** Scattering PNNs combine fixed optical scattering with trainable digital layers. Optical-dynamics PNNs combine digital mixing with repeated sinusoidal physical transformations.
- **Reusable supervision.** Frozen teacher representations supply local targets for different physical students and for adaptation after a change in the physical response.
- **Decoupled training.** Sequential PLD reuses measured responses during digital optimization. Teacher-injected PLD (TI-PLD) also supplies block inputs from the teacher, enabling independent acquisition for different blocks.

The repository provides numerical models, CNN and MLP teachers/students, BP and local-distillation trainers, SS-DFA for Optical-dynamics PNNs, and JSON configurations for CIFAR-10, Fashion-MNIST, and MNIST.

## Results

### Classification across physical architectures

Selected **paper results** from Table 1. Inputs are 32 × 32 grayscale images. Values are test accuracy (%) reported as mean ± sample standard deviation over three runs. The Scattering PNN PLD rows use sequential training with PMSE; Optical-dynamics PNN PLD uses pre-activation MSE with a same-architecture teacher or post-activation CKA with a CNN teacher.

| Architecture | Method | CIFAR-10 | Fashion-MNIST |
|---|---|---:|---:|
| Scattering PNN | BP | 44.44 ± 0.40 | 89.02 ± 0.58 |
| Scattering PNN | PLD · CNN teacher | **48.55 ± 0.45** | **90.53 ± 0.11** |
| Scattering PNN | PLD · same-architecture teacher | 48.28 ± 0.10 | 89.67 ± 0.17 |
| Optical-dynamics PNN | BP | 38.96 ± 0.41 | 87.57 ± 0.11 |
| Optical-dynamics PNN | SS-DFA | 37.73 ± 0.56 | 87.29 ± 0.12 |
| Optical-dynamics PNN | PLD · CNN teacher | 49.48 ± 0.51 | 88.51 ± 0.09 |
| Optical-dynamics PNN | PLD · same-architecture teacher | **57.09 ± 0.15** | **90.36 ± 0.08** |

With a CNN teacher, PLD improves CIFAR-10 accuracy over BP by **4.11 percentage points** on Scattering PNNs and **10.52 percentage points** on Optical-dynamics PNNs under the paper's training protocols.

The [tutorials](docs/tutorials.md#example-run-results) report the individual runs obtained with the repository's example seeds and configurations.

### Optical experiment

The paper demonstrates PLD and TI-PLD on a scattering setup using a 532 nm laser, a spatial light modulator, and a camera. Both methods train digital layers from measured speckle responses and classify images through the complete student chain.

![Scattering optical setup, classification results, and local learning curves](assets/optical-experiment.png)

| Method | CIFAR-10 | Fashion-MNIST |
|---|---:|---:|
| PLD | 43.84 ± 0.70 | 88.14 ± 0.65 |
| TI-PLD | 41.61 ± 0.81 | 87.16 ± 0.43 |

*Paper experiment: 15,000 training, 1,000 validation, and 1,000 test images per dataset. Accuracy (%) is summarized across nine spatial sampling positions from shared optical acquisitions. The tutorials below use simulated physical transformations.*

## Quick start

Train a Scattering PNN on grayscale CIFAR-10 with a pretrained CNN teacher and sequential PLD.

### 1. Install

The following commands use Linux, Python 3.10, and an NVIDIA GPU with a CUDA 12.4-compatible driver. [CPU and Windows setup](docs/tutorials.md#installation-options) is also available.

~~~bash
git clone https://github.com/MegaKeqing/PhysicalLocalDistillation.git
cd PhysicalLocalDistillation
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip --index-url https://pypi.org/simple
python -m pip install --no-deps torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt --index-url https://pypi.org/simple
python -m pip check
~~~

### 2. Prepare the data and teacher

~~~bash
python scripts/prepare_data.py cifar10 --root ../dataset
mkdir -p checkpoint/teacher_model/cifar10
curl --fail --location https://github.com/MegaKeqing/PhysicalLocalDistillation/releases/download/v1.0.0/cifar10_teacher.pt -o checkpoint/teacher_model/cifar10/best.pt
~~~

The dataset directory is shared by the example configurations. The [teacher guide](docs/tutorials.md#pretrained-teachers) includes checksums, the Fashion-MNIST teacher, and instructions for training a teacher from scratch.

### 3. Train

~~~bash
python main.py --config configs/cifar10_pld_seq.json
~~~

The trainer collects each block's simulated speckles once, optimizes its digital layer, and passes the learned representation to the next block. It then trains the classification head and evaluates the complete student chain.

### 4. Read the result

~~~bash
python -c "import json; r=json.load(open('result/cifar10_pld_seq/result.json')); print('Test accuracy: {:.2f}%'.format(100*r['test']['accuracy']))"
~~~

The example run reached **47.71%** test accuracy. Its output directory contains the selected model (`best.pt`), learning curves (`history.csv`), the configuration (`config.json`), and final metrics (`result.json`). For a new run, choose a fresh directory with `--output result/cifar10_pld_seq_run2`.

## Training tutorials

Each tutorial covers the teacher prerequisite, training commands, and generated outputs.

| Goal | Guide |
|---|---|
| Train a CNN teacher or use a released teacher | [Teachers](docs/tutorials.md#teachers) |
| Compare BP with simultaneous local PLD | [Scattering PNN: BP and PLD](docs/tutorials.md#scattering-pnn-bp-and-pld) |
| Train one block at a time with fixed speckles | [Sequential PLD](docs/tutorials.md#sequential-pld) |
| Train with teacher-injected block inputs | [TI-PLD](docs/tutorials.md#ti-pld) |
| Compare BP, SS-DFA, and two teacher architectures | [Optical-dynamics PNN](docs/tutorials.md#optical-dynamics-pnn) |
| Change datasets, depth, physical mismatch, or local targets | [Configuration reference](configs/README.md) |
| Find a command for an existing configuration | [Command index](TASK.md) |

### Sequential PLD and teacher injection

![Acquisition and optimization schedules for PAT, sequential PLD, and TI-PLD](assets/training-schedule.png)

**Sequential PLD** trains and freezes one block before collecting responses for the next. **TI-PLD** uses teacher representations as inputs to later blocks, so their responses can be collected before training the upstream student. At inference, the image passes through the complete student network.

*Conceptual schedule from the paper: the TI-PLD time scaling assumes parallel acquisition and optimization resources across blocks; N is the number of samples, L the number of blocks, and E the training epochs. The supplied trainer executes the independent stages sequentially on the configured device.*

## Code guide

| Path | Contents |
|---|---|
| [main.py](main.py) | Training entry point for every JSON configuration |
| [pld/models.py](pld/models.py) | Scattering PNN, CNN, and MLP |
| [pld/trainers.py](pld/trainers.py) | BP and simultaneous local PLD |
| [pld/staged.py](pld/staged.py) | Sequential PLD and TI-PLD |
| [pld/single_map.py](pld/single_map.py) | Optical-dynamics PNN |
| [pld/single_map_trainers.py](pld/single_map_trainers.py) | SS-DFA and Optical-dynamics PNN local training |
| [pld/losses.py](pld/losses.py) | MSE, PMSE, CKA, MI, and KL + cross-entropy |
| [configs/](configs/) | Dataset and method configurations |

Configuration identifiers are `dpnn` for Scattering PNN and `single_map` for Optical-dynamics PNN.

## Citation

If you use this work, please cite:

~~~bibtex
@misc{wu_physical_local_distillation,
  title = {Teacher-Defined Local Representation Targets for Training Deep Photonic Neural Networks},
  author = {Wu, Shifei and Jiang, Junjie and Wang, Hao and Fu, Xing and Liu, Qiang},
  howpublished = {\url{https://github.com/MegaKeqing/PhysicalLocalDistillation}}
}
~~~

## License

The code is released under the [MIT License](LICENSE).

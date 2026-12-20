# SFT publication inventory

This snapshot includes the current local MS-SWIFT working tree, including
uncommitted ZDTaichu5.1 adaptations. It is intended to be installed from this
directory. The original training checkout remains unchanged.

## Model-specific code

| Location | Purpose |
| --- | --- |
| `swift/model/models/zdtaichu5_1.py` | HF model/processor loading, constraints and saved-file registration |
| `swift/template/templates/zdtaichu5_1.py` | Image/video encoding, positions, packing and supervised loss masks |
| `swift/megatron/model/zdtaichu5_1.py` | HF-to-MCore decoder mapping and vision/projector integration |
| `swift/megatron/trainers/sample_loss.py` | Sample-normalized SFT loss |
| `examples/models/zdtaichu5_1/` | Training configuration/entry, optional SSH controller, data conversion and validation |
| `tests/general/test_zdtaichu5_1*.py` | Data/template and isolated launcher tests |
| `tests/general/test_prepare_robocasa.py` | RoboCasa data conversion tests |
| `tests/megatron/test_zdtaichu5_1.py` | Model mapping, positions and trainer loss tests |

The model also has integration changes in model/template registries, model
architecture metadata, processor saving, Megatron arguments/configuration and
the trainer. These changes are included with the upstream framework sources.

## Excluded files and deployment settings

Git metadata, local agent instructions, Python caches/build products, installed
environments, datasets, models/checkpoints, logs, controller state and credentials
are excluded. Models and datasets must be provided separately.

Personal account names, machine paths, cluster nodes and network interface defaults
in the model example have been replaced with generic values. The controller's CUDA
and compiler cache locations accept environment overrides. Configure paths accessible
on every training node; `/path/to/...` is a placeholder.

The adapter requires a `nemotron_dynamic` HF export, `USE_MCORE_GDN=1`, MTP=0 and
`video_pruning_rate=0`. It uses `mcore-bridge`, whose checkpoint format differs
from NVIDIA Megatron Bridge. CPU tests do not establish GPU or CP gradient correctness.

## Publication verification

The ZDTaichu5.1 data/template, launcher, RoboCasa conversion, Megatron mapping/loss
and thinking-prefix test selection completed with 47 passed and 21 skipped.
The checkpoint-dependent tests skipped because no test checkpoint was configured.
Launcher tests use fake SSH/training executables; no cluster jobs were dispatched.
All Python files parsed, the three model-example shell scripts passed syntax checks,
and the source checkout hashes and upstream license were unchanged.

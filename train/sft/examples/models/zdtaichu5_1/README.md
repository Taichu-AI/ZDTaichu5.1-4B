# ZDTaichu5.1

[中文接入文档](../../../docs/source/Megatron-SWIFT/ZDTaichu5_1.md) ·
[English guide](../../../docs/source_en/Megatron-SWIFT/ZDTaichu5_1.md)

From the repository root, convert reference-path Energon data to standard SWIFT JSONL:

```bash
python examples/models/zdtaichu5_1/prepare_data.py \
  --mixture /path/to/MetadatasetV2.yaml \
  --output /path/to/swift_data
DATA_MANIFEST=/path/to/swift_data/manifest.json \
  bash examples/models/zdtaichu5_1/run_train.sh --dry-run
```

Use a separate directory for pilot conversion with `--max-shards-per-source 1 --limit-per-shard 4`.
The full mixture has not been converted as part of the code integration.
For the same SSH workflow as the Bridge controller, edit `train_config.sh`, then run:

```bash
bash examples/models/zdtaichu5_1/train_control.sh start --dry-run
# Run the following as root, as with the Bridge controller:
bash examples/models/zdtaichu5_1/train_control.sh start
bash examples/models/zdtaichu5_1/train_control.sh status
bash examples/models/zdtaichu5_1/train_control.sh stop
```

`NODES` defaults to `node-a node-b`; their order determines node ranks.
An empty `MASTER_ADDR` selects the first node. The controller connects to `root@node`, switches to `SSH_USER`
(default `trainer`), activates `VENV_PATH` or `CONDA_ENV` and launches `run_train.sh` in the background.
Set the remote environment to one with this checkout's SWIFT/MCore dependencies installed.
All nodes need the same absolute repository, model, manifest, data and output paths on shared storage.
`NPROC_PER_NODE` is SWIFT's equivalent of Bridge's `GPUS_PER_NODE`.

Each start saves the original and resolved configuration in `$OUTPUT_DIR/config_backups/`, including shell
overrides, before dispatch. Logs are `$OUTPUT_DIR/run_logs/ssh*_rank*.log` (`LOG_DIR` overrides this).
Status and stop verify saved session PIDs, process start times and job markers under `$OUTPUT_DIR/.train_control/`;
keep the same `NODES` and `OUTPUT_DIR` when managing the job. Stop sends TERM, then KILL after `STOP_TIMEOUT`.
Dry-run checks batch/parallel settings and prints dispatch commands without SSH or launching training.
Local preflight, including dry-run, activates the configured Python environment in a subshell, so the root login
does not need `python` on its initial PATH. Remote workers activate their environment under `SSH_USER` as well.
Local and per-node preflight also check that `mcore-bridge>=1.6.5` is installed and its module is discoverable.
For a missing dependency, activate the configured environment and run `python -m pip install 'mcore-bridge>=1.6.5'`.
NVIDIA `megatron-bridge` is a separate package and does not provide `mcore_bridge`.
The controller reports SSH dispatch, not successful distributed/model initialization; inspect the rank logs.

`run_train.sh` also remains usable directly on each node with `NNODES`, `NODE_RANK` and `MASTER_ADDR` set.
It uses the current active environment and does not initiate SSH itself.

Rows containing `<|image_pad|>` / `<|video_pad|>` without the corresponding media are retained in `rejected/`
with their source key, original record and reason. The training template also rejects orphan visual tokens before
packing; `strict=false` skips these rows, while `strict=true` raises the encoding error.
Conversion format version 3 requires a new output directory for data previously converted with version 2.

For the RoboCasa `image_ref` / `reasoning_content` / OpenAI tool-call export, use its dedicated converter:

```bash
python examples/models/zdtaichu5_1/prepare_robocasa.py \
  --input /path/to/robocasa/messages.jsonl \
  --output examples/models/zdtaichu5_1/data/robocasa365_pyrualean_mobile_v3 \
  --manifest examples/models/zdtaichu5_1/data/manifest.json
```

Set `DATA_MANIFEST` to the converted `data/manifest.json`; datasets are distributed separately. Only the original train episodes enter
`datasets`; original val episodes are separate in `validation_datasets` and are not automatically evaluated by the launcher.
Each row remains a complete episode. Ordered PNG references, tool arguments, reasoning and source metadata are retained;
media are never copied or re-encoded. Tool results and subsequent image observations become one SWIFT tool-response query.
Missing reasoning remains missing and is counted; no reasoning is invented. Metadata and call-ID/message-index maps are JSON
strings for Arrow compatibility, with source file/line/byte offsets for retrieval.
Conversion resumes at completed source-chunk boundaries. Keep the input and options fixed when reusing an output directory.
Rejected source rows remain in `rejected/`; optional `--check-media` records missing paths without discarding rows.
Use `--limit 4` in a separate pilot output directory. Conversion retains long episodes without slicing images or tools;
training still rejects media episodes beyond `SEQ_LENGTH`. The manifest reports whether media and token lengths were checked.

Add `--model "$MODEL"` when converting to count tokens afterwards, or use `prepare_robocasa.py --stats-only
--output <converted-root> --model <hf-checkpoint> --max-length 76800 --workers 4` on existing data.
Optional `--data-dir <train/data>` selects one directory. Results in `<converted-root>/token_stats/summary.json`
separate all/eligible/overlength episodes, total/text/image/loss tokens and length percentiles; adjacent JSONL files
contain per-episode counts and errors. Counts use the real training template and image-header dimensions with the
checkpoint grid algorithm, without pixel decoding, model execution or padding. Defaults use patch bounds 4–13312;
match training overrides. Reports resume in 1000-row chunks without rewriting training data; use `--force-stats` after replacing
images. The conversion manifest remains unchanged; the separate summary records token eligibility.

Training uses streaming epochs: set `NUM_TRAIN_EPOCHS=1` in `train_config.sh` (or override it through the environment).
The launcher keeps streaming packing and passes `--num_train_epochs`. It automatically derives the backend's required
`--train_iters` safety cap from episode counts, so users do not specify iterations. There is no full image-processing
pass before training. Current SWIFT finishes an additional step from the next pass and can drop incomplete DP tails.
The cosine schedule uses the automatic cap, since the number of packs per streaming epoch is unknown in advance.
The default is 2 epochs. The controller freezes the epoch setting for all nodes; `SAVE_STEPS` remains an optimizer-step checkpoint interval.
For weighted multi-source mixtures, the cap uses ten times estimated draws and is not an exact epoch length.

Override `SEQ_LENGTH=131072` or `262144` and choose TP/PP/CP for the available hardware.
The example preserves Bridge's per-pack sample-loss averaging through `calculate_per_token_loss=false`.
It also explicitly selects `cross_entropy_fusion_impl=te`, matching Bridge. The native implementation casts the
entire vocabulary-logit tensor to FP32, which can exhaust memory at long sequence lengths with TP=1.
Set `MODEL` to a complete compatible HF export before launching training.

CPU checks performed during integration on 2026-10-26:

- Real checkpoint tokenizer/processor: thinking and direct-answer prefix masks and inference prefixes.
- 391 visual/projector tensor names and shapes, including the video embedder, matched the source checkpoint.
- Real image/text/video pilot: 16 source rows converted, no conversion rejects or missing paths;
  all 16 passed standard dataset loading, media decoding, tokenization and collation.
- Four real pilot rows also passed CP=4 padding/encoding with `max_length=262144`.
- Two-process CPU Gloo checked sample-loss global counts and gradients.

These checks do not run the language model. GPU HF/MCore conversion precision, forward/backward,
packed GDN isolation, TP/CP model gradients, checkpoint resume, and 128K/256K training remain unvalidated.
The validation environment used Transformers 5.17.0, mcore-bridge 1.6.5, torch 2.10.0,
and the local Megatron Core 0.18.0rc0 checkout. No GPU was available on the integration host.

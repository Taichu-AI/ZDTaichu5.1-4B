# ZDTaichu5.1 Megatron training

ZDTaichu5.1 combines the Qwen3.5 hybrid decoder, a dynamic-resolution C-RADIO tower and a separate video patch embedder.
Use `megatron sft --model_type zdtaichu5_1 --template zdtaichu5_1` with `mcore-bridge`.
NVIDIA Megatron Bridge registrations and training checkpoints use a different interface.

## Environment and initialization

Install this checkout in a dedicated environment: `pip install -e '.[megatron]'`, plus `timm` and `decord`.
The adapter requires Transformers `>=5.17,<5.20`, `mcore-bridge>=1.6.5`, and Megatron Core with GDN CP/THD support.
It preserves the per-layer HF `layer_types` order and serializes the attention pattern without whitespace for MCore's parser.
A Core version number of `>=0.16` alone does not prove the required CP implementation is present.
Use `USE_MCORE_GDN=1`, MTP=0 and `video_pruning_rate=0`.

Pass a complete custom HF export, including weights, tokenizer, processors and Python code.
The released `MODEL` is a placeholder; set it to a complete compatible HF export containing weights and processor files.
HF initialization restores weights only, not the previous Bridge optimizer, scheduler or Energon cursor.
Resume a subsequent SWIFT checkpoint with `MCORE_MODEL=... FINETUNE=false`; keep dataset, shard and parallel
configuration consistent, and validate streaming data resume separately.

## Standard data

Store thinking answers as `<think>\nreasoning\n</think>\n\nanswer`, and direct answers as plain answer text.
Use `<image>` / `<video>` with top-level `images` / `videos` absolute-path lists.
System messages, multiple turns, tools, and assistant `loss` / `loss_scale` are supported.

```json
{"messages":[{"role":"user","content":"<image>Describe this image"},{"role":"assistant","content":"A direct answer"}],"images":["/absolute/path/image.jpg"]}
```

```bash
python examples/models/zdtaichu5_1/prepare_data.py \
  --mixture /path/to/MetadatasetV2.yaml --output /path/to/swift_data
# Alternatively: --jsonl /path/to/images.jsonl /path/to/videos.jsonl
```

The converter reads only train shards, restores Bridge-style omitted opening tags and maps `train` to `loss`.
Sources remain separate; manifest probabilities are normalized YAML blend weights.
Media remain path references: they are never embedded, copied or re-encoded. The converter reads reference-path
JSON parts without executing source Python loaders. Unsupported rows remain in `rejected/`.
`--check-media` records missing paths as `media_issues` while retaining the source row.
Conversion does not validate video decoding or training readiness.
Rows containing `<|image_pad|>` / `<|video_pad|>` without corresponding media also remain in `rejected/`,
including their source key, original record and reason. The training template checks again before packing,
including direct JSONL inputs: `strict=false` skips invalid rows, while `strict=true` raises the encoding error.
The conversion format is now version 3; reconvert version-2 outputs into a new output directory.
Audio rows, unclosed thinking blocks, and replies ending in `<|FINISH_REASON_LENGTH|>` are currently retained
in rejected output with their reasons. Length-truncated replies require separate EOS-mask alignment.
Every shard completes atomically with input size, mtime and options recorded for resume.
Do not reuse an output directory after changing inputs or pilot settings.
Start with `--max-shards-per-source 1 --limit-per-shard 4` in a separate pilot directory.
Relative media paths resolve against the source JSONL/shard directory; normalize other source conventions first.

### RoboCasa multi-turn tool-call data

The `robocasa365_pyrualean_mobile_v3/messages.jsonl` export uses `image_ref` blocks, tool calls with
`content=null`, and separate `reasoning_content`. Use its dedicated converter:

```bash
python examples/models/zdtaichu5_1/prepare_robocasa.py \
  --input /path/to/robocasa/messages.jsonl \
  --output examples/models/zdtaichu5_1/data/robocasa365_pyrualean_mobile_v3 \
  --manifest examples/models/zdtaichu5_1/data/manifest.json
```

Set `DATA_MANIFEST` to the converted `data/manifest.json`; datasets are distributed separately. Only original `split=train` episodes enter
`datasets`; `validation_datasets` records original `split=val` episodes separately. The launcher does not automatically
enable evaluation on that field. Each complete episode remains an independent row. Images become `<image>` placeholders
and ordered absolute references, without copying or re-encoding media. Reasoning becomes supervised `<think>...</think>`;
canonical `tool_call` contents are JSON strings preserving function names and arguments. User image observations following
tool results are folded into the corresponding `tool_response`, preserving SWIFT query/response alignment.
Source metadata, call IDs and message-index maps are JSON strings for Arrow compatibility; source file, line and byte
offsets support retrieval. Calls missing reasoning are retained and counted without inventing text.

Each source chunk completes atomically and can be resumed; do not change inputs or options in the same output directory.
Rejected raw rows remain in `rejected/`. Optional `--check-media` records missing image paths while retaining rows;
the default does not check every image. Use `--limit 4` in a separate pilot directory.
Conversion retains complete long episodes without cutting visual or tool spans; training still rejects media episodes
exceeding `SEQ_LENGTH`. Manifest `eligibility` distinguishes media-path checks from token-length checks; conversion alone
does not establish full training readiness.

Add `--model /path/to/hf_checkpoint` to count tokens after conversion, or audit existing shards directly:

```bash
python examples/models/zdtaichu5_1/prepare_robocasa.py --stats-only \
  --output examples/models/zdtaichu5_1/data/robocasa365_pyrualean_mobile_v3 \
  --model /path/to/hf_checkpoint --max-length 76800 --workers 4
```

Optional `--data-dir /path/to/train/data` selects one directory. `token_stats/summary.json` reports total, text,
visual and loss-bearing tokens, length percentiles, and eligible/overlength episodes per split and shard.
`token_stats/*.jsonl` retains per-episode counts and errors. Text includes system/tools, role/vision delimiters,
thinking prefixes and EOS. Counting uses the actual SWIFT training template (`preserve_thinking=true` and the example
loss mask), image-header dimensions and checkpoint grid policy. Patch bounds default to 4–13312; override with
`--min-num-patches`/`--max-num-patches` to match training. It does not decode pixels, run the model, or count
packing/padding. Token eligibility does not establish pixel decodability. Reports are separate from training JSONL,
conversion state and manifest; consult `summary.json` for the audit. Work is divided into resumable 1000-row chunks
for parallelism within large shards, checking data, model and template identity. After replacing media, use
`--force-stats` to check the images again.

The example trains by streaming epochs. Set positive integer `NUM_TRAIN_EPOCHS=1` in `train_config.sh`, or override it
through the environment. The controller freezes this value for every node. The launcher passes `--num_train_epochs`,
`--streaming true` and `--packing true`; encoding and packing happen while sampling, without a full image-processing pass.
The backend still requires `train_iters`. The launcher derives this safety cap from manifest episode counts, so users
do not configure iterations. For one dataset, an intact episode produces at most one pack: the cap is
`ceil(episodes * epochs / global_batch) + epochs + 1`, with a minimum of 301 to accommodate the existing 300-step warmup.
Missing row-count metadata requires scanning JSONL lines only, without processing media. Weighted `all_exhausted`
mixtures repeat smaller sources; their safety cap uses ten times estimated weighted draws and is not an exact epoch length.
Training stops on exhausted iterator passes; the current framework draws from the next pass for an additional step,
and DP dispatch drops incomplete tail groups. Packed epoch lengths are unknown beforehand, so cosine scheduling
still uses the automatic safety cap rather than exact epoch progress. Overlength/encoding failures do not enter packs;
global batch counts packs. `SAVE_STEPS` remains an optimizer-step checkpoint interval, independent of epoch stopping.

## Thinking modes and loss

The template masks the opening `<think>\n` and empty thinking blocks. Reasoning text, the closing `</think>`
of nonempty blocks, answers and EOS remain supervised. Existing opening tags are not duplicated.
At inference, `--enable_thinking true` prefills an open thinking block; `false` prefills a closed empty block.
Keep training prefixes consistent with the exported `chat_template.jinja`.

The example sets `--sft_loss_normalization sample --calculate_per_token_loss false`, matching the original Bridge
configuration: average tokens within each sample, average samples within each pack, then average packs over
DP/microbatches. Setting `calculate_per_token_loss=true` instead averages original samples globally; these differ
when packs contain different numbers of samples. CP uses global per-sample token counts and, in global-sample
mode, a single CP sample-count owner to avoid duplicate normalization.
Token masking uses `--loss_scale default+ignore_empty_think+ignore_think_prefix` independently of sample averaging.

## Launch and long context

```bash
DATA_MANIFEST=/path/to/swift_data/manifest.json \
  bash examples/models/zdtaichu5_1/train_control.sh start --dry-run
# Run start/stop/status as root, as with the Bridge controller:
bash examples/models/zdtaichu5_1/train_control.sh start
bash examples/models/zdtaichu5_1/train_control.sh status
bash examples/models/zdtaichu5_1/train_control.sh stop
```

Configure `DATA_MANIFEST`, `MODEL`, `NODES` and a Python environment with this checkout's SWIFT/MCore dependencies.
The default nodes match Bridge: `node-a node-b`, assigning node ranks in order.
An empty `MASTER_ADDR` selects the first node; `NPROC_PER_NODE` corresponds to Bridge's `GPUS_PER_NODE`.
The controller connects to `root@node`, switches to `SSH_USER` (default `trainer`), then activates `VENV_PATH`
or `CONDA_SH` / `CONDA_ENV`. An explicitly empty `CONDA_ENV` keeps the remote login environment. No dependencies are installed.
All nodes need the same absolute repository, model, manifest, data and output paths on shared storage.

All nodes pass preflight before background dispatch. Each start saves the original and resolved configuration,
including environment overrides, under `$OUTPUT_DIR/config_backups/`; workers use that same resolved configuration.
Logs default to `$OUTPUT_DIR/run_logs/ssh*_rank*.log`, overridden with `LOG_DIR`.
Status and stop verify session PIDs, process start times and job markers in `$OUTPUT_DIR/.train_control/`,
instead of matching the shared `sft.py` name. Keep the same `NODES` and `OUTPUT_DIR` when managing the job.
Stop sends TERM, waits `STOP_TIMEOUT` seconds, then sends KILL if necessary.
`start --dry-run` validates locally and prints dispatch commands without SSH or training.
Local preflight, including dry-run, activates the configured Python environment in a subshell; the root login's
initial PATH does not need `python`. Remote preflight and workers still activate their environment under `SSH_USER`.
Local and per-node preflight check that `mcore-bridge>=1.6.5` is installed and its module is discoverable.
If missing, activate the configured environment and run `python -m pip install 'mcore-bridge>=1.6.5'`.
NVIDIA `megatron-bridge` is a separate package and does not provide `mcore_bridge`.
Successful dispatch does not establish successful distributed/model initialization; inspect the rank logs.
The example explicitly sets `cross_entropy_loss_fusion=true` and `cross_entropy_fusion_impl=te`, matching Bridge.
SWIFT's default native implementation casts the entire vocabulary-logit tensor to FP32; long sequences and a large
vocabulary with TP=1 can require tens of additional GiB.

The per-node `run_train.sh` remains available: set matching `NNODES` / `MASTER_ADDR` and distinct `NODE_RANK` on each node.
It uses the current active environment, defaults an empty `MASTER_ADDR` to `127.0.0.1`, and does not activate environments or SSH.
Override `train_config.sh` values through environment variables. The released defaults use sequence length 131072,
TP=2, full tuning, micro/global batch 1/16, LR 2e-5, minimum LR 5e-6, warmup 300, Adam epsilon 1e-5 and
weight decay 0.033, with streaming packing and two training epochs. Global batch counts packed sequences.

128K means `SEQ_LENGTH=131072`; 256K means `SEQ_LENGTH=262144`, including text, visual tokens and template overhead.
Increasing TP/CP reduces DP; the script checks batch divisibility.
MCore injects visual features before CP sequence splitting. Both GDN and full attention must preserve packed
sample isolation. The vision tower/projector are replicated on embedding ranks; CP does not automatically
divide vision compute or memory proportionally.
Image raw-patch bounds default to `ZDTAICHU_MIN_NUM_PATCHES=4` and `ZDTAICHU_MAX_NUM_PATCHES=13312`.
Video defaults are 2 FPS, at most 256 frames and target 1024 raw patches per frame, overridden with
`ZDTAICHU_VIDEO_*`. Overlength multimodal rows are rejected explicitly to avoid orphaned grids or visual spans.
Without environment overrides, the loader respects exported processor settings; the launch script sets its baseline explicitly.
Audit rejection rates before choosing final sequence lengths and visual budgets.

Validate CPU encoding/processors, short GPU forward/backward and conversion precision, packed isolation,
TP/CP gradient equivalence, checkpoint resume, then 128K/256K memory, throughput and long-context quality.
The checkpoint field `max_position_embeddings=262144` does not establish these runtime properties.

```bash
ZDTAICHU51_TEST_MODEL=/path/to/zdtaichu5_1_hf \
  pytest tests/general/test_zdtaichu5_1.py tests/loss_scale/test_ignore_think_prefix.py -q
```

Set `ZDTAICHU_*` environment variables to match training, then run
`validate_data.py --manifest ... --model ... --cp-size 4 --output report.json` to check real media decoding,
encoding and CP-aligned padding for the first four rows per source. This runs no model and does not replace GPU
GDN/attention parallelism validation.

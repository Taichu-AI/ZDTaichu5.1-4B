# Robot reinforcement learning examples

- [LIBERO](libero.md): `bash examples/taichu/libero_submit_megatron_async.sh`
- [RoboTwin](robotwin.md): `bash examples/taichu/robotwin_submit_megatron_async.sh`

Both entry points use the [shared policy](../../docs/examples/taichu/reward-policy.md)
and read released Parquet start manifests directly. Run commands from `train/rl`.
The scripts also resolve that directory when invoked by absolute path.

Paths starting with `/path/to/`, the `192.0.2.*` node addresses and
`*.example.com` service hosts are placeholders. Replace them for your deployment
or override them with environment variables, for example:

```bash
export MODEL_PATH=/path/to/models/taichu5_1_sft
export VERL_ENV_PREFIX=/path/to/envs/verl
export PYRUA_ROOT=/path/to/PyRUA-Lean
export RPENT_ROOT=/path/to/RPent
```

Also configure the simulator interpreter/resources, critic endpoint and executable
paths in the selected entry script. `CUDA_HOME` defaults to `/usr/local/cuda` and
can be overridden. The ZDTaichu5.1 Megatron-Bridge plugin is bundled under
`verl.models.mcore.zdtaichu5_1` (default `MBRIDGE_EXTERNAL_LIB`) and registers
into official `megatron-bridge` (`0.4.0`) automatically.

Submit to an existing Ray cluster:

```bash
cp examples/taichu/runtime_env_async.example.yaml examples/taichu/runtime_env_async.yaml
export RAY_JOB_ADDRESS=http://<head>:<dashboard-port>
bash examples/taichu/libero_submit_megatron_async.sh
bash examples/taichu/robotwin_submit_megatron_async.sh
```

The scripts contain the training configuration and call `ray job submit` directly.
Configure `TRAIN_NODE_ADDRS_JSON`, `ROLLOUT_NODE_ADDRS_JSON`, node/GPU counts and
model/dependency/service paths for the existing cluster. Models, datasets, external
resources and run directories must be accessible at the configured paths on its
nodes. `RAY_JOB_ADDRESS` is the Dashboard HTTP(S) endpoint; the submitted driver uses
`RAY_CLUSTER_ADDRESS=auto` to join the running cluster.

Set `RUN_NAME` for output paths and `RESUME_MODE=auto` to resume a compatible run.
Environment overrides and trailing Hydra overrides are accepted.
`DRY_RUN_CONFIG=True` prints the resolved configuration without submitting and does
not require `RAY_JOB_ADDRESS`. `RAY_JOB_ID` optionally sets the submission ID;
otherwise Ray generates one. Submission follows logs using the native Ray CLI.
Use `ray job status`, `ray job logs` and `ray job stop` with the Dashboard address
and submission ID for job operations.

| Location | Purpose |
| --- | --- |
| `libero/` | Shared robot agent, critic and LIBERO simulator integration |
| `robotwin/` | RoboTwin agent, simulator and GPU placement |
| `*_submit_megatron_async.sh` | Independent submission to an existing Ray cluster |
| `launch_config.py` | Shared agent/simulator and Ray runtime configuration preparation |
| `libero_sim_python.sh` | LIBERO simulator interpreter adapter |
| `runtime_env_async.example.yaml` | Credential-free runtime configuration template |

Local Ray cluster provisioning, private runtime configuration, cluster records,
legacy datasets and training artifacts are excluded from this public snapshot.
Released training/validation start manifests are hosted separately in `TaichuAI/ZDTaichu5.1-RUA-RL` (see `train/data/README.md`). PyRUA, RPent, the
model bridge and simulator resources remain external dependencies.

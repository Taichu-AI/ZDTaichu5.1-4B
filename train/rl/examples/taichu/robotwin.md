# RoboTwin reinforcement learning

Submit to an existing Ray cluster (see [submission options](README.md)):

```bash
RAY_JOB_ADDRESS=http://<head>:<dashboard-port> \
  bash examples/taichu/robotwin_submit_megatron_async.sh
```

Set `MODEL_PATH`, cluster node addresses and the dependency/service paths in the
launcher's configuration section or environment. PyRUA, RPent, the model bridge and
simulation resources retain their current installation and behavior.

RoboTwin keeps its existing SAPIEN/cuRobo assets, simulation interpreter and
GPU placement. `ROBOTWIN_ASSETS_PATH`, `ROBOTWIN_SIM_PYTHON` and `RPENT_ROOT`
continue to point at the existing resources.

Set `DATA_ROOT` to the downloaded `TaichuAI/ZDTaichu5.1-RUA-RL/data/robotwin` directory (containing `train.parquet` and `validation.parquet`), or set `TRAIN_FILE` and `VAL_FILE` directly. Validation identities
are fixed by the published file; launch-time validation resampling has been removed.

The algorithm matches [the shared LIBERO policy](../../docs/examples/taichu/reward-policy.md):
 critic, outcome-separated rewards, uniform request sampling, outcome-direction filtering and explicit-code-error
positive-credit filtering, with optional success replay and difficulty sampling. Actor loss uses official
verl PPO vanilla, with no reference-policy KL loss.

`TRAIN_BATCH_SIZE` and `PPO_MINI_BATCH_SIZE` count start groups and must be equal.
`ROLLOUT_N` counts trajectories per start. Megatron uses dynamic token microbatches
inside each full-batch update. `MAX_TURNS`, `MAX_ENV_STEPS`, `EPISODE_BUDGET_S` and
`PYTHON_MEMORY_LIMIT_GIB` retain their existing execution safeguards.

Use `TEST_FREQ` and `VAL_BEFORE_TRAIN` to control evaluation. Validation reports native
success and does not call the LLM critic. Failed validation cases use fresh simulators
for the configured retries.

The code/schema and loss objective changed in this cleanup. Use a new `RUN_NAME` for
the first run. Subsequent runs created with this version can use `RESUME_MODE=auto`.

The independent submission entry point delegates Python configuration construction to
`examples/taichu/launch_config.py`. It prepares the agent, simulator environment and
Ray runtime configuration without launcher-side model/file/parameter preflight checks.
`RESUME_STEP` and `RESUME_FROM_PATH` still select checkpoint paths; the training
framework handles checkpoint loading. CuPy path fallback and proxy bypass remain.

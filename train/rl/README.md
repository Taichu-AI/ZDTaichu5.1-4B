# Robot reinforcement learning on verl

Fully asynchronous LIBERO and RoboTwin reinforcement learning with Megatron and vLLM.
Both environments share the current LIBERO reward policy, request-level LLM GAE,
uniform request sampling, success replay and difficulty sampling.

## Training

The launchers retain the existing PyRUA, RPent, model bridge and simulator resource
integration. Configure their paths, model checkpoint, cluster addresses and services
in the environment or in the launcher's configuration section.

From the repository root, enter `train/rl`. All paths below are relative to this
training directory. The Ray cluster must already be running.

```bash
cd train/rl
cp examples/taichu/runtime_env_async.example.yaml examples/taichu/runtime_env_async.yaml
export RAY_JOB_ADDRESS=http://<head>:<dashboard-port>

bash examples/taichu/libero_submit_megatron_async.sh
bash examples/taichu/robotwin_submit_megatron_async.sh
```

Configure `TRAIN_NODE_ADDRS_JSON`, `ROLLOUT_NODE_ADDRS_JSON`, node/GPU counts and
shared model/dependency paths for the existing cluster. The submission scripts call
`ray job submit` directly. Local cluster provisioning and control scripts are excluded.

Download the released start manifests (`TaichuAI/ZDTaichu5.1-RUA-RL`, see [`../data/README.md`](../data/README.md)) and set `DATA_ROOT` to the downloaded `data/libero` or `data/robotwin` directory (or set `TRAIN_FILE` and `VAL_FILE` separately). Launching training
does not regenerate, resample or overwrite these datasets.

Set `RUN_NAME` to identify outputs and optionally `RAY_JOB_ID` to select a Ray
submission ID. Use the native Ray CLI to inspect jobs or follow their logs:

```bash
ray job status --address="$RAY_JOB_ADDRESS" <submission-id>
ray job logs --address="$RAY_JOB_ADDRESS" --follow <submission-id>
ray job stop --address="$RAY_JOB_ADDRESS" <submission-id>
RUN_NAME=<run> RESUME_MODE=auto bash examples/taichu/libero_submit_megatron_async.sh
```

## Algorithm

- Native simulator outcomes and measured execution errors determine the rewards.
- The LLM critic estimates post-request values; `DSH_CRITIC_ENABLE=False` uses zero values.
- GAE uses gamma 1 and lambda 0.9, followed by group centering and EMA scaling.
- Each trajectory samples up to 8 requests uniformly without replacement.
- With `OUTCOME_ADV_FILTER=True`, successful trajectories keep positive advantages and failed trajectories keep negative advantages. Explicit protocol/code errors also block positive credit.
- Verified success replay and difficulty sampling use the original training start identities.
- The actor calls the official verl `ppo_loss` / `compute_policy_loss_vanilla` implementation.

The policy adapter maps request inclusion weights to official `rollout_is_weights`
and token credit to `response_mask`. The policy gradient retains inverse-probability
request weighting and full-trajectory token normalization. PPO clipping replaces the
previous custom ratio rejection. Entropy regularization and entropy reporting are disabled by default.
This is a deliberate objective change. Start a new run: old optimizer/replay/checkpoint
schemas are not migrated by this cleanup.

One full start-group batch is submitted per optimizer update:
`PPO_MINI_BATCH_SIZE=TRAIN_BATCH_SIZE`, one PPO epoch and one weight sync per update.
Megatron handles dynamic token microbatches. Cross-submission streaming accumulation,
score centering, top-k collection, old reward policies and mixed-environment training
have been removed.

## Layout

| Path | Purpose |
| --- | --- |
| `examples/taichu/` | Independent existing-cluster submission scripts and simulator utilities |
| `examples/taichu/libero/` | Shared robot agent, LIBERO simulator and critic |
| `examples/taichu/robotwin/` | RoboTwin environment, GPU placement and simulator |
| `verl/trainer/ppo/robot_policy.py` | Request rewards, GAE, sampling and credit |
| `verl/experimental/fully_async_policy/robot_training.py` | Fully asynchronous robot training adapter |
| `tests/taichu/` | Robot-specific CPU tests |

See [reward policy](docs/examples/taichu/reward-policy.md),
[customizations](docs/CUSTOMIZATIONS.md), [LIBERO](examples/taichu/libero.md),
[RoboTwin](examples/taichu/robotwin.md), and [dataset downloads](../data/README.md).

## Validation

```bash
PYTHONPATH="$PYRUA_ROOT/src:$PWD${PYTHONPATH:+:$PYTHONPATH}" python -m pytest -q tests/taichu
```

See [validation results and environment limits](docs/VALIDATION.md).
CPU tests cover rewards, replay, credit, PPO weighting, simulator lifecycle and validation
admission. GPU training, service availability and simulator resource installation require
the existing deployment environment.

The underlying training framework is [verl](https://github.com/verl-project/verl).
Original copyright and license notices in upstream files are preserved; see [LICENSE](LICENSE) and [Notice.txt](Notice.txt).

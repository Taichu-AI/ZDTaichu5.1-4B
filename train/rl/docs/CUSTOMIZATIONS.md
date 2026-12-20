# Customizations retained after the first cleanup

Comparison baseline: [official verl `fa856c3d`](https://github.com/verl-project/verl/commit/fa856c3d97fbf93c059322298cc24bec3a944bfe).
This is a verified nearby upstream baseline, not a proven original fork point.
Differences can therefore include older version drift as well as local customization.
This inventory includes existing working-tree updates, not just the last local commit.

## Official code reused directly

The following files exactly match that upstream baseline:

- `verl/trainer/ppo/core_algos.py`
- `verl/workers/utils/losses.py`
- `verl/workers/utils/padding.py`
- `verl/workers/engine/base.py`
- `verl/experimental/fully_async_policy/message_queue.py`
- `verl/experimental/separation/ray_trainer.py`

The actor uses official PPO vanilla. Request-level reward, GAE, sampling, credit and
replay remain task-specific, outside the loss implementation. The old SAO objective,
score centering, sampler top-k and cross-submission gradient accumulation were removed.
The standard fused model kernel now processes all token positions; GPU throughput and
memory usage have not been benchmarked after removing the selected-head optimization.

## New core modules (11)

- `verl/experimental/fully_async_policy/difficulty_sampling.py`
- `verl/experimental/fully_async_policy/robot_identity.py`
- `verl/experimental/fully_async_policy/robot_metrics.py`
- `verl/experimental/fully_async_policy/robot_progress.py`
- `verl/experimental/fully_async_policy/robot_training.py`
- `verl/experimental/fully_async_policy/success_rebuild.py`
- `verl/experimental/fully_async_policy/success_replay.py`
- `verl/experimental/fully_async_policy/validation_retry.py`
- `verl/models/mcore/taichu_text_modalities.py`
- `verl/models/taichu_modalities.py`
- `verl/trainer/ppo/robot_policy.py`

`robot_policy.py` owns outcome rewards, post-state request GAE, group centering, uniform
request selection and token credit. `robot_training.py` adapts those results to the
standard PPO input fields and manages the fully asynchronous update lifecycle.
Request selection now samples only after explicit-error, outcome-direction and version-credit filtering;
its inclusion correction uses that filtered pool and keeps the original trajectory
token denominator. Outcome-direction filtering is enabled by default: failures lose positive credit and successes lose negative credit. Explicit protocol/code errors also block positive credit. The critic, reward calculation and official PPO loss are unchanged.
The remaining async helpers implement replay, difficulty sampling, identity, progress
and validation retry. The modality modules adapt the existing Taichu model interface.

## Existing core files with differences (34)

- `verl/checkpoint_engine/base.py`
- `verl/experimental/agent_loop/__init__.py`
- `verl/experimental/agent_loop/agent_loop.py`
- `verl/experimental/fully_async_policy/detach_utils.py`
- `verl/experimental/fully_async_policy/fully_async_main.py`
- `verl/experimental/fully_async_policy/fully_async_rollouter.py`
- `verl/experimental/fully_async_policy/fully_async_trainer.py`
- `verl/experimental/separation/utils.py`
- `verl/models/mcore/bridge.py`
- `verl/models/mcore/model_forward.py`
- `verl/models/mcore/model_forward_fused.py`
- `verl/models/mcore/registry.py`
- `verl/single_controller/ray/base.py`
- `verl/trainer/config/_generated_ppo_megatron_trainer.yaml`
- `verl/trainer/config/_generated_ppo_torchtitan_trainer.yaml`
- `verl/trainer/config/_generated_ppo_trainer.yaml`
- `verl/trainer/config/_generated_ppo_veomni_trainer.yaml`
- `verl/trainer/config/rollout/rollout.yaml`
- `verl/trainer/ppo/metric_utils.py`
- `verl/trainer/ppo/ray_trainer.py`
- `verl/trainer/ppo/v1/agent_loop_tq.py`
- `verl/trainer/ppo/v1/trainer_base.py`
- `verl/utils/megatron_utils.py`
- `verl/utils/model.py`
- `verl/utils/tokenizer/tokenizer.py`
- `verl/utils/tracking.py`
- `verl/utils/transferqueue_utils.py`
- `verl/workers/config/rollout.py`
- `verl/workers/engine/megatron/transformer_impl.py`
- `verl/workers/engine_workers.py`
- `verl/workers/rollout/llm_server.py`
- `verl/workers/rollout/replica.py`
- `verl/workers/rollout/utils.py`
- `verl/workers/rollout/vllm_rollout/vllm_async_server.py`

The retained engine-worker hook applies the existing trajectory-count LR warmup.
Megatron/model-forward changes support the existing model bridge, packed Taichu VLM
inputs and assistant modality tokens. Rollout changes preserve exact-prefix transcripts,
behavior-policy versions, simulator placement/admission, retry and native-success metrics.
Other differences from the historical baseline still warrant individual review.

## Environment and launch modules

- `examples/taichu/libero/agent_loop.py`
- `examples/taichu/libero/async_rollout.py`
- `examples/taichu/libero/budget.py`
- `examples/taichu/libero/dsh_config.py`
- `examples/taichu/libero/manager.py`
- `examples/taichu/libero/memory_guard.py`
- `examples/taichu/libero/robot_agent.py`
- `examples/taichu/libero/robot_critic.py`
- `examples/taichu/libero/robot_evidence.py`
- `examples/taichu/libero/robot_value.mjs`
- `examples/taichu/libero/robot_value.py`
- `examples/taichu/libero/sim_health.py`
- `examples/taichu/libero/sim_pool.py`
- `examples/taichu/libero/simulator.py`
- `examples/taichu/libero/simulator_admission.py`
- `examples/taichu/libero/value_pool.py`
- `examples/taichu/robotwin/__init__.py`
- `examples/taichu/robotwin/async_rollout.py`
- `examples/taichu/robotwin/robot_agent.py`
- `examples/taichu/robotwin/sim_optimize.py`
- `examples/taichu/robotwin/simulator.py`
- `examples/taichu/launch_config.py`
- `examples/taichu/libero_sim_python.sh`
- `examples/taichu/libero_submit_megatron_async.sh`
- `examples/taichu/robotwin_submit_megatron_async.sh`
- `examples/taichu/runtime_env_async.example.yaml`

Tests are in `tests/taichu/` and the existing Taichu multimodal/fused-forward regression
files elsewhere under `tests/`. Start manifests are hosted separately in `TaichuAI/ZDTaichu5.1-RUA-RL`; no dataset
preparation script is needed at launch.

## Scope of this cleanup

Removed RoboCasa, mixed-environment training, other task training launchers, runnable
upstream examples/recipe submodule and unused policy shell launchers, old turn-level DSH/GP-GAE, legacy reward/sampling branches, value-probe
scripts and their tracked artifacts, dataset preparation scripts and obsolete tests.
General upstream framework modules, utilities and tests remain available.

PyRUA, RPent, the model bridge and simulator resources are unchanged. LIBERO's external
`captain_harness` import, `CAPTAIN_ROOT` / `PYRUA_CAPTAIN_SRC` contract and existing resource
paths are deliberately retained. Internal classes, configuration keys, schemas, filenames
and metrics use robot naming. Old optimizer/replay schemas are not migrated; start a new run.

The published runtime environment template contains no service credentials. Existing
ignored machine-local runtime configuration has not been modified.

## Critic implementation

There is one critic implementation, with no version selector:

- `examples/taichu/libero/robot_critic.py`: service calls, retries, zero-value fallback and asynchronous group completion.
- `examples/taichu/libero/robot_value.py`: event/milestone contract validation and curve diagnostics.
- `examples/taichu/libero/robot_evidence.py`: measured simulator evidence.
- `robot_value.md` / `robot_value.mjs`: the review prompt and evidence/submission tools.

Reward calculation has one implementation. Its mode parameter and launcher/configuration
selector have been removed; outcome rewards and penalties are unchanged.

## Directory consolidation and remaining cleanup

Published submission entry points, the simulator wrapper and runtime template live under
`examples/taichu/`, beside the `libero/` and `robotwin/` environment implementations.
Private cluster operations and machine-local runtime files are excluded from this
public snapshot. Published start manifests are hosted separately in `TaichuAI/ZDTaichu5.1-RUA-RL`.

Removed old DSH group-reward diagnostics, the unused advantage-metrics argument,
sampler top-k metadata forwarding, stale curriculum cleanup, and the single-choice
request-sampling mode selector. The shared advantage function and separation trainer
now match the selected upstream baseline. Uniform request sampling is unchanged.

The published RoboTwin entry point submits directly through the native Ray CLI. Its unused VLA
lifecycle/topology/probe/service scripts and their dedicated tests were removed,
along with the unused synchronous LIBERO loop and manager classes. Existing external
PyRUA, RPent, bridge and simulator resources were not changed.

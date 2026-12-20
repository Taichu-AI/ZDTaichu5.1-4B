# First cleanup validation

The existing `verl2` Python environment was used with PyRUA on `PYTHONPATH`.
No GPU training, Ray job submission or external service request was performed.

## CPU tests

```bash
XDG_CACHE_HOME=/tmp/verl2-test-cache \
FLASHINFER_WORKSPACE_BASE=/tmp/verl2-test-cache/flashinfer \
PYTHONPATH="$PYRUA_ROOT/src:$PWD${PYTHONPATH:+:$PYTHONPATH}" \
python -m pytest -q tests/taichu tests/models/test_taichu_fused_forward_on_cpu.py \
  -k 'not async_critic_finishes_before_cleanup'
```

Result: 222 passed, 2 deselected, 11 subtests passed.

The two deselected cases check asynchronous critic artifact cleanup. Running them
separately with a 25-second process timeout completed the noncompact case but timed
out while checking compact cleanup through `asyncio.to_thread`. The synchronous
cleanup test passed. This async/thread wakeup limitation was also recorded before
the cleanup; that path still needs verification in the training environment.

The environment also emits a `multiprocess.resource_tracker` shutdown exception
about `_thread.RLock._recursion_count` after otherwise successful commands. Successful
test and configuration commands exited with status 0.

## Configuration and data

- Both new launchers passed `bash -n`.
- Both launchers composed their Hydra configuration with `DRY_RUN_CONFIG=True`,
  temporary output directories and the credential-free runtime template.
- The configuration checks used an empty checkpoint architecture declaration;
  they do not validate real model loading or GPU kernels. LIBERO was checked with
  the critic disabled and RoboTwin with it enabled; the latter used a CLI placeholder
  and the existing Node executable, without calling a reviewer.
- Published start identities are unique within each file. Training/validation
  identities are disjoint for both environments. Counts are LIBERO 6,711 / 80 and
  RoboTwin 5,000 / 100.
- File hashes are recorded in each dataset's `manifest.json`.
- The shared loss, core algorithms, padding, engine base and message queue exactly
  match official verl `fa856c3d`.
- Custom module imports, Python syntax, Ruff checks and `git diff --check` were checked.

The objective now uses official PPO clipping and entropy aggregation. Start a new run
to assess learning behavior and GPU memory/throughput; no live benchmark is claimed.

## Critic naming and reward configuration follow-up

The critic runner and asynchronous group join now share `robot_critic.py`. Value
validation, evidence and prompt/tool files have no version suffix. Critic version
selection and reward-mode selection were removed without changing the reward rules.
The CPU suite again passed 222 tests with the same two cleanup cases deselected.
Both launcher configuration checks passed; generated configurations contain neither
a critic version selector nor a reward-mode selector.

## Consolidated examples and unused code cleanup

Training launchers, Ray helpers, runtime templates and environment integration now
share `examples/taichu/`; the old launcher directory and intermediate operations
directory are removed. Existing private runtime settings and cluster records moved
with the launchers and remain ignored by Git.

Removed old DSH group-reward metrics, the unused advantage-metrics argument, top-k
metadata forwarding, obsolete curriculum cleanup, the single-choice request sampler
selector, unused synchronous LIBERO entry classes and unused RoboTwin VLA management
scripts. The separation trainer and shared advantage function match upstream again.

The final CPU regression command included `tests/taichu`, the Taichu fused-forward
tests, multi-trajectory advantage tests, generic PPO metric tests and rollout-token
budget tests, with the same async-cleanup exclusion as above. Result: **248 passed,
2 deselected, 8 subtests passed**.

Both moved launchers passed configuration dry-runs when invoked by absolute path
from `/tmp`. The generated agent configuration uses the moved simulator wrapper;
no obsolete reward or request-sampler mode selector is present. All retained shell
scripts pass `bash -n`. The external resources and existing training budget defaults
were preserved. No Ray job or GPU training was started.

## Independent existing-cluster submission

Both `*_submit_megatron_async.sh` scripts passed shell syntax, help and missing-address
checks. Static checks confirmed they do not source helpers or call another launcher
or any Ray lifecycle script. Both configuration dry-runs completed from `/tmp` with
the credential-free runtime template, a placeholder checkpoint and the critic disabled.
The resolved configurations use official PPO vanilla and `ray_init.address=auto`.
The existing resource-tracker shutdown exception described above remains; both
commands exited with status 0.

A local executable substituted for the Ray CLI captured each full submission command.
Checks verified `job submit`, the runtime-env file, the training Python/module,
trailing Hydra overrides, driver address, proxy bypass and repository working directory.
Explicit and automatically assigned submission-ID paths were covered. No real Ray
submission, cluster operation or GPU training was performed.

## Filter before request sampling

Request sampling now excludes zero-advantage and fully uncredited requests before
the uniform draw. Added regression cases cover a full eight-request budget after
direction/execution/version filtering, smaller pools, unlimited selection, empty
pools, deterministic draws and preserved valid-trajectory normalization. An official
PPO loss/gradient check covers unequal request lengths and partially credited
requests: averaging the possible one-request draws matches the full filtered-pool
loss and gradient with the original trajectory-token denominator.

The CPU regression command from the consolidated cleanup was repeated with the same
two async-cleanup cases excluded: **255 passed, 2 deselected, 8 subtests passed**.
Ruff lint/format checks, Python syntax, changed-file whitespace checks and all four
training/submission shell syntax checks passed. The previously recorded resource
tracker shutdown exception remains; the suite exited with status 0. No running
training job was stopped or restarted.

## Dashboard metric consolidation

Removed individual-task dashboard series while retaining coverage and macro rates.
Robot log output now canonicalizes rollout progress, difficulty and generation
timing into their existing top-level groups and removes equivalent success-rate,
terminal-return and critic-timing aliases. Recent-window and current-batch cohorts
remain separate; canonical entries take precedence regardless of insertion order.
Raw collection and training state are preserved. Batch assembly also tolerates a
missing optional configuration when collecting generic rollout timing.

The progress, outcome-reward, difficulty-sampling and detach-metric CPU tests passed:
**85 passed**. Replaying a saved training-metric payload preserved cohort values
and async queue/version diagnostics. Ruff checks and changed-file whitespace checks
passed. The existing resource-tracker shutdown exception remains; pytest exited 0.

## Remove outcome-direction filtering

Removed the outcome-direction selector and branch from the shared policy and all
four training/submission launchers. Both successful and failed trajectories retain
both advantage signs. Positive credit is suppressed only for explicit protocol or
attributable code errors; physical nonachievement, budget exhaustion and unknown
receipts do not independently suppress it. Terminal reward rules and official PPO
are retained, as are version masks, verified replay exemptions and sampling from
the filtered nonzero-signal pool. The effective manifest identifies the error-only
positive-credit rule.

Regression cases cover both outcome signs, malformed XML, syntax/runtime/memory
errors, physical failures, unknown receipts, finish statuses, replay, empty pools
and inverse sampling weights. The CPU regression suite, including the detach-metric
tests, passed **264 tests, 2 deselected, 8 subtests**. The same two known async-cleanup
cases remain excluded. All four shell scripts passed syntax checks; Ruff lint and
format checks passed for the changed Python modules. Active source, scripts and
policy documentation contain no old outcome-filter selector. No training task was
restarted or submitted.

## Restore outcome-direction filtering

Restored `OUTCOME_ADV_FILTER=True` in all four LIBERO/RoboTwin training and
submission entry points. The shared adapter reads `algorithm.robot_outcome_adv_filter`:
failed carriers lose positive advantages and successful carriers lose all negative
advantages, including negative advantages on code-error requests. Explicit protocol
and code errors still block positive advantages first. Native post-replay outcomes
determine direction; shaped returns and replaced fresh outcomes do not.

Both filters precede request sampling, preserving the filtered-pool inclusion
weights and original token denominator. Setting the option to False retains the
error-only behavior for controlled comparisons. Effective manifests record the
option; outcome rejection counts/ratios are reported alongside explicit-error
rejections. Entropy remains disabled by default. Difficulty history initialization
and running jobs were not modified.

Enabled/disabled, replay, empty-pool and sampling-budget cases passed in the CPU
regression suite: **270 passed, 2 deselected, 8 subtests passed**. The same two known
async-cleanup cases remain excluded. Ruff lint/format, all four shell syntax checks
and changed-file whitespace checks passed. The previously recorded resource-tracker
shutdown message remains; pytest exited with status 0.

## Public snapshot in train/rl

This snapshot includes the independent LIBERO/RoboTwin Ray submission scripts and
published training/validation start manifests. Private cluster provisioning/control
scripts, their job-controller test, machine-local runtime configuration, credentials,
legacy data and training artifacts are excluded. Entry-point documentation targets
the public layout. The original training checkout was not modified.

From this copied directory, the CPU regression suite (robot tests, fused-forward,
advantage/metric/rollout-budget and detach-metric checks) passed **265 tests,
2 deselected**. The same two known async-cleanup cases remain excluded. Syntax checks
passed for 604 Python and 40 shell files. The published dataset hashes/sizes and
entry-point documentation links passed. No cluster or external service was started.
The previously recorded resource-tracker shutdown exception remains; pytest exited 0.

## Simplified LIBERO submission entry point

Removed 200 lines of launcher-only preflight checks and unused training-row reads
from the independent LIBERO entry point, in both the training checkout and public
snapshot. Functional agent/runtime configuration generation, simulator resource
setup, token-budget clamping, CuPy path fallback and proxy bypass remain.

With a local Ray CLI substitute, compared the original launcher with both simplified
copies. Submission arguments and generated agent, runtime and LIBERO/PRO resource
configurations matched after normalizing run names/output directories and temporary
CuPy paths. Critic-enabled configuration was exercised without calling its service.
Both scripts passed shell and embedded-Python syntax and out-of-directory help
checks. No actual Ray submission, training or external-resource modification was
performed. Training algorithm files were not changed.

## Extract submission configuration Python

Both independent submission scripts now call `examples/taichu/launch_config.py`;
no Python heredocs or `python -c` source remain in either shell entry point. The
helper shares critic/runtime preparation and handles simulator configuration,
proxy-host extraction, CuPy detection and LIBERO-PRO discovery. RoboTwin-only
preflight checks and diagnostic row counting were removed, while resume-path
selection and functional environment initialization were retained. The source and
public submission scripts/helper are identical.

Baseline comparisons with a substituted local Ray CLI passed for LIBERO and
RoboTwin in both source and public directories. Generated agent/runtime/resource
configuration and Ray submission arguments match after normalizing run paths and
temporary CuPy paths. Additional baseline comparisons passed with the critic
disabled, LIBERO VLA enabled, and RoboTwin explicit-step resume plus action video
and simulator-pool reuse disabled. Shell/Python syntax, help, IPv6 host extraction,
Ruff lint/format and changed-file whitespace checks passed. No real Ray job, model
loading or external service call was performed; algorithm modules were unchanged.

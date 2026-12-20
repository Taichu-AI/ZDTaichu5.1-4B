# Robot outcome-separated rewards

Both launchers use this single reward policy; there is no reward-mode selector. This changes the
training objective; it has not been benchmarked in a live GPU training run.

## Terminal base

Host success takes priority and receives +1, including corrected errors and a
missing finish call. Unsuccessful trajectories receive:

| Outcome | Base |
| --- | ---: |
| Normal exploration until request/context/action/time budget exhaustion | 0 |
| Unsubstantiated failure/stuck finish or stopping without a tool | -0.20 |
| Generation-limit stop, explicit code/protocol termination, or ending with three consecutive invalid requests | -0.20 |
| Claiming success without host success | -0.40 |

Three consecutive invalid requests means format errors, syntax errors, runtime
errors before any tool execution, or measured code memory violations. Physical
execution failures are not classified as invalid code. No exemption for a
model's unsupported claim that a task is impossible is implemented.

Recognized simulator/transport/service infrastructure failures are retried or
skipped as whole groups before scoring and queue admission. A normal episode
wall-time budget is a valid exploration failure, not infrastructure failure.

## Request charges

Only successful trajectories pay `REQUEST_COST=0.01` per original model request
whose index exceeds `REQUEST_COST_AFTER=30`. Observations, no-tool responses and
finish requests count; physical action counts do not affect this charge.

All trajectories can pay these error charges once per original model request:

| Evidence | Charge |
| --- | ---: |
| Malformed response, invalid arguments, unknown tool | 0.02 |
| Python syntax error | 0.03 |
| Python runtime error before any environment tool call | 0.02 |
| Python error after an environment tool call | 0.01 |
| Measured code memory violation | 0.02 |
| Physical failure, unknown cause, infrastructure failure | 0 |

Each malformed request costs 0.02 even after the episode reaches its other
cost limits. A request with both format and code errors pays the format fee
plus only the excess of the code fee over 0.02. There is no auxiliary code loss.

Successful episodes have a shared 0.30 limit for late requests and code errors.
Failed episodes pay no request fee and have a 0.10 limit for code errors.
Format costs are independent of both limits and do not count toward
`reward/cost_cap_rate`. Repeated format errors can make a successful episode's
total return negative.

## Positive task credit

Check the generated PyRUA tool markup against the recorded call before GAE.
Positive advantage is always masked for explicit protocol or attributable code errors:
malformed/mismatched markup, invalid arguments, unknown tools, multiple calls in a
single request, syntax errors, classified runtime errors (including errors after a
physical action), and measured code memory violations. A rejected positive
advantage and its credit mask are both zeroed. The outcome-direction rule below
also applies to both advantage signs.
For older replay records the trainer repeats the markup check from the original
token IDs.

Physical failure to reach a target, truncated movements, exhausted execution
budgets and missing/unknown receipts do not by themselves constitute code errors.
A valid finish request remains subject to the native outcome-direction rule;
false success and unsupported early stopping retain their terminal reward penalties.

## Outcome advantage direction

LIBERO and RoboTwin default to `OUTCOME_ADV_FILTER=True`, passed as
`algorithm.robot_outcome_adv_filter`. After full-trajectory GAE and group centering:

| Native trajectory outcome | Positive advantage | Negative advantage |
| --- | --- | --- |
| Success | Keep unless an explicit protocol/code error blocks it | Zero |
| Failure | Zero | Keep |

The outcome is the trained carrier's host-confirmed result after success replay;
it is independent of shaped return and the fresh trajectory a replay replaced.
This also masks negative advantages on erroneous requests in successful trajectories.
`OUTCOME_ADV_FILTER=False` disables only the outcome-direction rule; explicit errors
continue to block positive credit. Both filters run before the request draw.

`robot/success_negative_filtered_requests` and
`robot/failure_positive_filtered_requests` count requests masked by outcome direction.
Their `*_adv_filtered_ratio` metrics divide by context-eligible request counts for
the corresponding outcome. Explicit positive-code errors are counted first, so a
failed positive request with a code error is not counted again as an outcome rejection.

`robot/error_positive_filtered_requests` counts rejected positive requests before
sampling. `robot/error_positive_filtered_ratio` divides by the full context-eligible
candidate count. Positive and negative advantage mass sum absolute retained
advantages weighted by credited token count and sampling weights before PPO
clipping; they measure training signal, not gradient norms.

## Request sampling

Compute rewards and GAE on the complete trajectory, then apply the explicit-error,
outcome-direction and token-version filters to every context-eligible request.
Only a request with nonzero advantage and at least one credited token enters the
sampling pool. Each trajectory samples uniformly without replacement up to
`RANDOM_REQUESTS=8` requests from this pool; smaller pools are used in full.
`RANDOM_REQUESTS=-1` uses the complete filtered pool. A trajectory with no trainable
requests remains in the batch with an empty training mask. Verified native-success
replay retains its existing old/unknown-version exemption; future tokens stay masked.

For a filtered pool of M requests and a draw of K, the inverse inclusion weight
is M/K. The loss denominator remains the total assistant-token count across the
original context-eligible requests, including those filtered out, and the original
valid-trajectory count. Filtering therefore spends the request budget on usable
signals without changing the full-trajectory PPO policy-loss target.

`robot/eligible_requests` retains its original raw nonempty-span count;
`robot/success_eligible_requests` and `robot/failure_eligible_requests` count the
context-eligible candidates. `robot/trainable_requests` counts the filtered pool,
`robot/selected_requests` counts the final draw, and
`robot/no_trainable_trajectories` counts trajectories with no usable requests.
Version/age diagnostics now cover the entire context-eligible pool, rather than
only the sampled requests; their absolute counts differ from older runs.

## Consistency and replay

The allocated request charges feed both GAE and the group-relative total return
before request subsampling. Dashboard rewards use the same calculation. Raw
terminal bases remain in rollout/replay records; successful replay carriers are
rescored from the original episode and request records, never charged twice.
Fresh outcome rates remain attached to the newly sampled trajectories even when
a cached success replaces one failed trajectory.

Monitor `reward/success/{min,mean,max}`, `reward/failure/{min,mean,max}`,
`reward/outcome/*_rate`, `reward/{request,format,code}_penalty/mean`, and
`reward/cost_cap_rate`. Held-out validation still reports native success only.

## Actor objective

Both launchers use the official verl `ppo_loss` and `compute_policy_loss_vanilla`.
Token credit is applied through `response_mask`. Request inclusion weights are mapped
to `rollout_is_weights`, including the full-trajectory token denominator and the valid
trajectory count. The adapter does not implement its own loss or autograd operation.

PPO clipping intentionally replaces the former ratio-rejection objective. Both submission
launchers default to `ENTROPY_COEFF=0.0` and `calculate_entropy=False`, disabling
entropy regularization and its diagnostic calculation.
KL and reference policy are disabled. Cross-submission streaming accumulation and the
old auxiliary code loss have been removed. Use a new run for this objective.

## Validation

```bash
python -m pytest -q tests/taichu/test_robot_outcome_rewards_on_cpu.py \
  tests/taichu/test_robot_ppo_on_cpu.py tests/taichu/test_success_replay_on_cpu.py
```

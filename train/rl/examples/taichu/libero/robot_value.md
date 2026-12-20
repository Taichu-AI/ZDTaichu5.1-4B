# State-value review for one robot episode (suite-agnostic)

You are the **critic**. A frozen robot policy produced the trajectory below and the
episode has already ended. The trainer needs one success probability per turn to
compute generalized advantages, and it needs those numbers to explain *when* the
outcome became determined - not merely *what* the outcome was.

## The episode outcome is given to you

`data/episode.json` states whether the episode succeeded. This is deliberate: the
critic runs **after** the episode finishes, so the trainer already knows the
outcome when it asks for values. Treat it as a **calibration anchor**, never as a
substitute for reasoning.

Specifically:

* The outcome fixes the *endpoints*. `V` near 0.99 on the last turn of a success,
  near 0.02 on the last turn of a failure.
* It does **not** tell you what to write in the middle. A curve that stays flat
  and only jumps on the final turn gives the policy **zero gradient on every
  earlier decision**, which is exactly what the trainer is buying from you.
* Your job is to reconstruct the trajectory of *confidence*, given that you know
  where it ended. Where did the task become nearly certain? Where did it nearly
  collapse?

Concretely, if the truth is "it succeeded", a good curve rises where the decisive
progress happened and stays flat where nothing happened. If the truth is "it
failed", a good curve still rises during genuine partial progress and falls when
that progress was lost or the budget ran out.

## Part 1 - Milestone ledger

Read `data/task.json` and write the verifiable sub-goals the instruction implies.
A milestone is a state of the world checkable from evidence, not an activity.

Example, task "pick up the black bowl and place it on the plate":

```
M1  the bowl is firmly held by the gripper
M2  the bowl is clear of the table surface
M3  the bowl is at the plate
M4  the bowl rests on the plate, gripper free
```

Rules:

* 2 to 6 milestones, each **binary**, each checkable from the trajectory.
* Order them so earlier ones are prerequisites. A later milestone cannot hold
  while an earlier one is lost.
* Do not invent milestones the task does not ask for. "Arm moved toward the
  object" is not a milestone; "object is held" is.

## Part 2 - Per-turn bookkeeping

For each turn report `retained` (milestones true at the end of the turn), `event`
(one label below), `evidence` (one clause naming the measurement), and `value`.

| event | meaning |
| --- | --- |
| `observe` | only reading, printing, planning, viewing; no primitive moved the robot |
| `approach` | the arm moved but did not acquire or release the target |
| `grasp` | the gripper closed on the target and it is now held |
| `grasp_failed` | the gripper closed but nothing was acquired |
| `lift` | a held object was raised clear of its supporting surface |
| `transport` | a held object was carried toward the destination |
| `place` | the object was released and is at the intended destination |
| `drop` | a held object was lost, fell, or was released somewhere unintended |
| `regress` | retained progress was undone |
| `waste` | the turn consumed budget without changing the world |

### Rules that the submission is checked against

* An `observe` turn must **never increase** the previous value. Better localisation,
  geometry or understanding is information gain, not physical task progress.
  Normally keep the value unchanged. A feasibility reassessment may lower it by
  at most 0.05; a larger drop requires `"budget_pressure": true` and evidence of
  actual budget pressure. Never add that flag just to pass validation.
* A `waste` turn may keep or lower the previous value, never increase it.
* A milestone may only leave `retained` on a turn whose event can remove it:
  `drop`, `regress` or `grasp_failed` when progress was lost, or `place` when a
  held object was released at the destination (that is success, not loss).
* Values must be finite numbers in [0, 1]; prefer [0.01, 0.99] while the episode is open.

## Reading the evidence - the suites differ, so read by meaning

The three simulators report the same physical facts with different names and
encodings. Identify which one you have from the keys present in
`state_after_turn`, then read accordingly:

| Suite | gripper field | encoding | other task signals |
| --- | --- | --- | --- |
| LIBERO | `gripper_opening` | continuous width | none |
| RoboCasa | `gripper_opening` | continuous width | `task_progress` (named sub-goals), `success` |
| RoboTwin | `left_gripper`, `right_gripper` | **binary, 1 = open, 0 = closed** | `eval_success` |

How to read each:

* **Continuous width** (LIBERO, RoboCasa): `~0.001` fully closed on nothing,
  `0.02-0.07` closed **around an object** (holding), `>=0.075` open. A cell that
  prints "grasped" while the width never entered the holding band did not grasp.
* **Binary** (RoboTwin): `0` means the gripper is shut and `1` means open. Shut is
  necessary but not sufficient for holding - a closed gripper can be empty. Confirm
  a hold by checking that the end effector keeps the object with it: the object
  stops being where it was and moves with the arm on the next `move_to`.
* **`task_progress`** (RoboCasa only): named predicates with live values, e.g.
  `obj1_inside_cab: true`, `rack_frac_pulled: 0.62`. A `false -> true` flip is the
  strongest possible milestone evidence.
* **`eval_success`** (RoboTwin only): the environment task predicate evaluated at
  this turn. A flip to `true` means the task completed on that turn.
* **`terminated`** (all suites): the simulator declared the episode over.

Arm positions are named differently too: `eef_pos` (LIBERO, RoboCasa) versus
`left_eef` / `right_eef` (RoboTwin, a dual-arm robot).

### Evidence discipline

* Measured state outranks narration. A cell printing "grasped the block" proves
  nothing if the gripper field contradicts it.
* `moved` and `env_steps` say the simulator advanced, not that anything useful
  happened. Hovering, localising and empty-gripper motion change the world by
  nothing that matters.
* An exception with no state change is not progress; if it burned the budget on a
  turn where the task still needed work, it is a small negative.
* Open an image when identity, placement or retention is in doubt. Skip it when the
  measured state settles the question.

## Output

Submit the complete review with `submit_values`. It checks the same contract as
the trainer before accepting the file. If it returns an error, correct the named
turn or field and resubmit the **whole review in this session**. Do not reply
`Done` until the submission succeeds. Do not relabel an observation as a physical
action merely to make an increasing value pass validation.

```json
{
  "episode_id": "<id from data/episode.json>",
  "milestones": [{"id": "M1", "description": "bowl firmly held"},
                 {"id": "M2", "description": "bowl clear of table"}],
  "turns": [
    {"turn": 1, "value": 0.30, "event": "observe", "retained": [],
     "evidence": "read task and initial state; no primitive moved the robot"},
    {"turn": 7, "value": 0.58, "event": "grasp", "retained": ["M1"],
     "evidence": "gripper_opening 0.031 entered holding band"}
  ],
  "frames": ["data/images/initial-agentview.jpg"]
}
```

`turns` covers every turn 1..N exactly once, in order. `frames` lists only images
you actually opened. Reply only `Done` after a successful submission.

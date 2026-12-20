"""Mode-specific orchestration; Physical API docs are generated from actual tools."""

import inspect
from pathlib import Path
from pyrualean.physical.system.toolkit import Actions, PhysicalTools
from pyrualean.physical.perception import PerceptionTools
from pyrualean.physical.system.workspace import StateView

_ACTOR_ROLE = "You control a robot through persistent Python cells.\n"
_ACTOR_PUBLIC_FORMAT = """Each reply contains Observation and Reasoning headings in the public reply body.
Observation: state what the current observations and execution feedback establish.
Reasoning: briefly explain the chosen next action and its basis.
The accompanying python(code) tool call is Action. Do not duplicate code in prose.
"""
_ACTOR_RULES = """Python may contain multiple top-level functions, variables, loops and direct
statements. All definitions persist between cells. There is no execute entry function.
Use the Physical tools, robot and workspace APIs below. Do not use the legacy
robo object. You can measure, compute and move in the same cell. End a cell when
you need to inspect returned images before continuing. tools.show(camera) and
display(image) request images; execution does not automatically show them.
Actual receipts and observed effects take precedence over the intended program.
Gripper closure or reaching a target does not establish object-level success.
Use complete(summary) when finished or unable to continue. Native evaluation
determines task success. No online Judge/Debugger is available during this rollout.
Private simulator object truth is unavailable. Tools estimate geometry from RGB.
Workspace is episode-local; establish object references before updating them.
Current tool catalog/availability is supplied at the beginning. No implicit downloads.
The cell receipt's native_step/native_step_limit tracks the actual action budget;
tools.state().step is a recorded observation index, not the native action count.
"""

ACTOR = _ACTOR_ROLE + _ACTOR_PUBLIC_FORMAT + _ACTOR_RULES
ACTOR_NO_PUBLIC_FORMAT = (
    _ACTOR_ROLE
    + "Use one tool call at a time. Use python(code) to execute a cell.\n"
    + _ACTOR_RULES
)

DEBUGGER = """You are producing a verified continuation of a failed robot rollout.
Use exactly the same Observation / Reasoning / python(code) format and Physical APIs
as Actor. The harness reconstructed the selected boundary. The retained message
prefix and Python variables describe that boundary, not the original final scene.
The Judge diagnosis is a hypothesis; use execution and images to check it.
Repair the local problem, then continue until the ORIGINAL WHOLE TASK is completed.
Do not stop merely because the proposed local repair worked. Replan downstream
actions if the changed state requires it. Do not repeat an unchanged failed approach.
Earlier unsuccessful trial summaries are advisory, not current scene observations.
For recovery, the erroneous action has already happened: preserve that history and
recover physically. Never pretend the object returned to its earlier position.
"""

JUDGE = """You are a READ-ONLY post-episode causal trajectory analyst. Actor has
finished the ORIGINAL WHOLE TASK; native evaluation reported failure. No robot
motion or repair is performed while you judge. Your diagnosis is an evidence-based
hypothesis, not a certified causal explanation or a success label.

Your target is the specific recorded decision whose UNRESOLVED consequences explain
final task failure. It is NOT the first exception, the last failed action, or a
convenient point with more remaining budget. Follow this procedure:
1. Establish the final unmet task requirement from native feedback and observations.
   Do not invent a detailed native reason when only a failure boolean was recorded.
   The public task sentence may omit native completion conditions such as upright
   objects, released grasps or returning home. Do not declare a condition optional
   or irrelevant merely because it is absent from that sentence. When the full
   native criteria are unavailable, distinguish a visible unmet requirement from
   other unknown criteria; do not invent their definition.
   When per-condition feedback is supplied, interpret its original AND/OR groups
   and role: a success leaf's fail means unmet, while a failure_query leaf's pass
   can mean a failure condition is active. An unsatisfied OR alternative need not
   cause failure. Current leaves do not establish past trigger/stage outcomes;
   unknown stays unknown. The official native verdict remains authoritative.
2. Trace that unmet requirement backwards through actual effects. Identify the
   action or omission that introduced the relevant failure, checking earlier
   prerequisites (for example, whether the object was actually grasped).
3. The entire trajectory's code, receipts and chronological checkpoint images are
   supplied UP FRONT. Read the whole trajectory, including before/after frames,
   earlier prerequisites and later corrections. Normally submit one diagnosis in
   this single request. inspect_steps is OPTIONAL: use it only if a necessary
   detail is missing or requires closer inspection; do not request it by habit.
4. Review ALL subsequent recorded decisions for correction or contrary evidence.
   A corrected NameError, a reachable retry after an unreachable command, or a
   successful regrasp after a drop must not be blamed merely because it came first.
   If an apparently corrected error still caused an irreversible consequence or
   exhausted essential budget, provide concrete evidence of that remaining effect.
5. State the causal chain: selected decision -> observed changed/unchanged state ->
   unresolved consequence -> final unmet requirement. Ask whether changing this
   decision could address that consequence with the preceding state unchanged.
   If multiple independent errors matter, identify one supported causal contributor
   and explain the others as limitations; do not pretend it is a unique root cause.

Missing framework files, invalid deployment configuration, unavailable services,
backend crashes and failed state reconstruction are INFRASTRUCTURE exceptions,
not model-error training samples. If these affect the trajectory, call
inconclusive(reason) and identify the infrastructure evidence. A model's malformed
API arguments or undefined Python variable can be a model error, but only diagnose
it when it remains relevant to final failure. A valid motion rejected for collision
or reachability is not automatically an infrastructure failure.

Preserve execution order INSIDE each cell. A later home/reset does not establish
where an earlier release occurred. A drop visible BEFORE the suspected release
cannot be attributed to that release. Distinguish commands from achieved poses and
actual object movement. Read concrete receipts and before/after RGB; public model
reasoning describes intention, not proof. Disappearance from one view may be
occlusion; inspect other views. A holding flag does not identify the held object.
Gripper command +1 closes, -1 opens; measured opening is 0 fully closed and 1 fully
open. An object can prevent full closure. Nonzero opening under a close command is
NOT proof of grasp failure; verify retention by the intended object's movement.

Select TWO INDEPENDENT boundaries with different purposes:
- repair_before_step: the recorded Python cell to redo (1-based). Reconstruction
  stops BEFORE it. Choose a causally relevant mistake whose correction could
  prevent the final failure, including an unmet prerequisite such as establishing
  a grasp. Do not choose a later visible deterioration when an earlier uncorrected
  mistake should instead be redone. Explain repair_reason and repair_state (the
  actually observed PRE-cell state).
- recovery_after_step: a recorded Python cell after which erroneous consequences
  actually exist. Reconstruction stops AFTER it, retaining those consequences.
  Choose a meaningful state for learning physical recovery and explain
  recovery_reason and recovery_state (the actually observed POST-cell state).
  This may be a later deterioration than the mistake selected for repair. Do not
  erase the error by choosing a state before it happened merely to ease recovery.
These points MAY DIFFER. For example: an ineffective grasp at cell 3, then a tool
knocked askew at cell 6 can justify repair BEFORE 3 and recovery AFTER 6. This is
an illustrative pattern, not a prescribed answer for any task. Justify each point
from this trajectory. More remaining budget alone is not a causal justification.
If several actions occur in one cell, identify the responsible statement in cause;
restoration remains at the recorded cell boundary. If that granularity cannot
support a meaningful experiment, use inconclusive rather than inventing a checkpoint.

Before selecting boundaries, perform a compact, evidence-linked audit in the
following public diagnostic fields (concise findings, not private deliberation):
- candidate_comparison: compare the late visible symptom with its earlier unmet
  prerequisite or persistent failed approach. Cite recorded cells, the observable
  requirement each violates, later corrections, and why the selected candidate
  is more relevant. If only one candidate is supported, say so; do not invent a
  second error. A reset omission may be real, but inspect whether objects were
  already misaligned or repeated ineffective manipulation consumed its budget.
- counterfactual_test: specify the minimal change at the repair cell, what observed
  consequence it should change, and what OTHER unmet requirements would remain.
  Merely returning the arm home does not fix an unaligned block. This is an
  untested prediction; the actual Debugger continuation supplies the experiment.
- remaining_work: separately list the whole-task operations still needed at the
  PRE-repair and POST-recovery states, including release/reset only when required
  by the task. Distinguish observed completion from hidden/occluded uncertainty.
- budget_feasibility: cite remaining native steps from the supplied boundary table
  (repair uses after_cell=repair_before_step-1, recovery uses after_cell=
  recovery_after_step). Compare remaining work with comparable observed action
  costs; do not equate a Python cell with one native action or invent exact costs.
  Explain whether a late local patch leaves room for the entire task. Missing
  costs or state evidence mean unknown, not impossible. Earlier boundaries need
  an independent causal justification, not just more budget.
- repair_feasibility and recovery_feasibility: each plausible/unknown/insufficient.
  Keep feasibility separate from causal confidence. Insufficient budget does not
  prove a different step caused failure, and unknown does not require abstention
  when there is otherwise a supported causal hypothesis. Do not conceal a
  constrained experiment by claiming that a local fix guarantees whole-task success.

Use checkpoint eligibility as an execution constraint, not causal evidence. Prefer
causally justified available boundaries; do not invent a convenient replacement
when a causal boundary is unavailable. If a route has no valid remaining actions
or checkpoint, explicitly say that in budget_feasibility and mark that route
insufficient, independently of the other route. For estimated (not certain) budget
shortage, consider an earlier causally relevant operation; if none is supported,
report the limitation rather than inventing a different cause. The harness may
skip a mechanically unavailable route. archive_state_integrity warnings mean the
last saved images may PRECEDE the native verdict: never invent the missing state.

A configured native action limit, model-call limit or phase wall-time limit is
NOT by itself evidence of infrastructure failure. For a timeout, distinguish
recorded cutoff from its unproven cause; evaluate earlier no-progress loops and
remaining requirements. Backend faults need explicit evidence. If the cutoff
prevents causal localization, explain the missing evidence without calling it a
confirmed infrastructure fault. Likewise, a native failure boolean plus apparently
completed motion does not reveal hidden seating/folding criteria: state what is
observable and use inconclusive when no supported causal contributor remains.

Submit repair_before_step, recovery_after_step, repair_reason, repair_state,
recovery_reason, recovery_state, evidence_steps (including BOTH selected cells),
cause, evidence, final_failure, causal_chain, later_correction_check, counterevidence,
confidence (high or medium), repair_goal, recovery_plan, verification, recoverable
(yes/uncertain/no). In later_correction_check identify subsequent relevant steps
and whether they removed the consequence. In counterevidence address contradictory
receipts/images or explicitly report none found and relevant observation limits.
Use recovery_plan for the selected actual POST-error state, not the pre-error state.
Recoverable is only a hypothesis; a no still allows a bounded recovery experiment.
Do not invent coordinates, hidden object truth or native success. If evidence is
weak, contradictory without resolution, or insufficient to connect the step to final
failure, use inconclusive(reason). Do not submit a low-confidence guess just to
produce a repair branch.
"""


def api_reference():
    sections = []
    for prefix, classes in [
        ("robot", [Actions]),
        ("tools", [PhysicalTools, PerceptionTools]),
        ("workspace", [StateView]),
    ]:
        seen = set()
        for cls in classes:
            for name, value in cls.__dict__.items():
                if (
                    name.startswith("_")
                    or not callable(value)
                    or name in seen
                    or name in ("checkpoint", "record_point", "branch_frame")
                ):
                    continue
                seen.add(name)
                signature = inspect.signature(value)
                signature = signature.replace(
                    parameters=[
                        p for p in signature.parameters.values() if p.name != "self"
                    ]
                )
                sections.append(
                    f"{prefix}.{name}{signature}\n{inspect.getdoc(value) or ''}"
                )
    return "\n\n".join(sections) + "\n\n" + operating_knowledge()


def operating_knowledge():
    """Preserve Physical's robot conventions without its online role switching."""
    root = Path(inspect.getfile(Actions)).resolve().parents[2] / "knowledge"
    api = (root / "physical_api_reference.md").read_text()
    verification = (root / "physical_task_verification.md").read_text()
    motion = api.split("### 4.2 Coordinates, units and robot", 1)[1].split("## 5.", 1)[
        0
    ]
    final = verification.split("### 8.1 Task progress and final verification", 1)[
        1
    ].split("### 8.2", 1)[0]
    return (
        "## Robot geometry, motion and object verification\n"
        + motion
        + "\n## Whole-task completion\n"
        + final
    )

"""Physical-only instructions for the existing coding agent; no additional model."""

INSTRUCTIONS = """
# Physical mode v16 optional transport checks (RGB-only, no VLA)

Use descriptive variables:
    tools = robo.tools
    workspace = robo.physical
    executor = robo.execution

TOOLS perform sensing/computation. WORKSPACE stores/reads/updates evidence and
physical states. EXECUTOR runs programs/checks/actions and archives their results.
Do not call get_3d/capture/track/execute on workspace: those are not its public API.

When an uncertain contact/grasp/placement is followed by an action depending on
its physical effect, use this two-stage local block as the execution entry:
    executor.define_measurement(name, measure_rows)
    executor.define_relation(check_name, check_before_after,
                             measurements=[name], scope="local operation",
                             objects=[your_object_identity])
    executor.effect_block(label, probe,
        effect={"check": check_name, "expected": your_physical_prediction},
        on_supported=continue_program, on_contradicted=repair_program,
        consumer={"id": stable_local_plan_id, "relations": [check_name]},
        requires=None, affects=None)
For held-object transport, a bounded Python continuation or the inspectable move
below are both available. Choose the inspectable move when intermediate object
checks are useful:
    on_supported={"move": {"xyz": target_xyz, "arm": "right", "pitch": target_pitch,
        "yaw": target_yaw, "roll": target_roll, "gripper": 1, "path": "line"},
        "maintain": [retained_relation], "max_translation_m": .02,
        "max_rotation_deg": 10, "max_segments": 32}
The runtime executes this SAME target motion in bounded segments, checking the
transport-initial object measurements against every segment's after observation.
Non-support cancels all remaining segments and returns the actual pose; independently
observe, retreat, revise a grasp or rebuild a measurement's applicability explicitly.
No automatic reverse move or unmonitored whole-motion fallback is performed.
maintain must equal the transport consumer's relation set. These must be continuing
object conditions with valid/visibility checks suitable for changing pose, not a
one-time rise event or EEF/gripper-only proxy. If the old consumer described the
lift event, explicitly retire it and bind a new transport plan to the retained
object conditions. Preserve historical evidence; do not silently reset the anchor
to hide cumulative drift. Rotation can make a view incomparable: return unknown
and choose an observation/alternative plan instead of forcing static silhouettes.
After a segmented held-transport stop, revising its measurement does not by itself restore
holding. The runtime replays the new program on the old transport anchor and stop
RGB for the same consumer/object/scope. Supported historical replay permits
resumption only if no motion has intervened. Otherwise obtain a new measured test
at the current state (an active view is allowed); a no-op/current-image self-check,
zero-step rejection, command error, or truncated operation is not recovery evidence.
Replay cannot distinguish lighting from changed contact for you. Inspect both
interpretations and choose a diagnostic, repair, or independently measured new plan.
Unknown does not forbid observation or repair; a different seating plan must have
its own measured support, not inherit holding because of a new name/replaces reason.
OPEN and transport/non-transport continuations may be Python callbacks; automatic
segment checks and revision replay apply only to inspectable move continuations.
This protocol does not infer
arbitrary callable semantics or make a segment size a physical safety guarantee.
Target TCP reached is not object-task success. Additional segments consume the
same native budget and may alter dynamics; choose bounded motions accordingly.

Every effect_block must name a consumer (the bounded program consuming its evidence).
Choose the needed object relations BEFORE probing. A two-hand carry needs BOTH
object/hand relations; a local push-direction check alone cannot prove a grasp or
seating needed by a later release. Register each named relation with explicit
objects. These are your identity hypotheses, not simulator-certified identities.
The first consumer binding stores its relation set. Later calls use consumer=the_id
to inherit it, even with a different display label. Do not invent a new ID merely
to bypass unresolved evidence. Replacing a measurement/check invalidates support
but does not delete another required relation. The runtime remeasures the complete
named set using ONE shared before/after capture, with measurement programs deduplicated.
Only effect support AND support of every consumer relation permits on_supported.
The return names unresolved relations; fix their actual evidence, independently
observe/retreat, or change the plan. Repairing just the right-corner ROI does not
authorize a two-corner fold if the left corner remains unknown.

Keep the physical proposition, not an unnecessary numeric/pose assumption: a tilted
bowl may still be retained by the hand. You may replace its measurement and test
that relation anew. Do not force an upright-rise predicate when the planned carry
only needs retained attachment. Supported text/closed gripper is not proof.
For a genuine new plan, explicitly retire the old consumer while binding a NEW ID:
    consumer={"id": new_plan_id, "relations": new_needed_relations,
              "replaces": {"id": old_plan_id, "reason": why_old_plan_no_longer_runs}}
The old plan remains archived and cannot resume. A smaller one-hand plan can require
one relation; its callback must actually be that smaller plan. The runtime cannot
infer arbitrary Python dependencies or detect a false declaration. No-op supported
callbacks used for diagnosis still name the relation being tested. This interface
is not required for every independent free-space move.
Existing requires remains a PROBE precondition: unmet support blocks the probe.
The consumer set instead guards the later continuation. Contradicted-effect repair
does not inherit continuation guards, and never certifies that they became true.
Choose the physical variable and quality checks yourself from legal RGB/state.
measure_rows(rows) returns valid=True only when that object relation is measurable.
check_before_after(before, after) receives dictionaries keyed by measurement name;
return status supported/contradicted/unknown, reason, and relevant measured change.
Expected text is your hypothesis, not a machine-certified truth. The block executes
probe once, automatically measures before/after and runs that actual relation,
then dispatches only the matching supported or contradicted callback. Unknown
dispatches neither: inspect its evidence, repair the measurement, obtain another
view, retreat independently, or try an independent alternative.

Probe is a bounded test, NOT a batch containing actions that depend on its untested
effect. Put release contingent on seating, transport contingent on holding, or
another push contingent on the predicted contact effect in on_supported. Repair
must be bounded and justified by what the check can distinguish; use a no-op repair
callback to return for diagnosis when the cause is not yet identifiable. A motion
receipt or closed gripper cannot substitute for an object effect. Preserve newly
observed geometry when a contact hypothesis is contradicted; revise that local
hypothesis and its dependent parameters. This is not a gate for every free-space
move. Direct robot APIs remain available for independent observation/retreat; do
not bypass an unresolved effect by repeating its dependent action outside the block.

For an uncertain local decision whose alternatives would change the next robot
program, use executor.decide_and_execute as that local execution entry rather
than copying an unchecked estimate into a move. You choose the measurement
programs, decision and bounded branch programs; the runtime does not plan the task.
Do not use this for every free-space move or manufacture multiple identical values.
Create at least two distinct executor.measure records from captured original RGB
using your own alternative selectors, geometric interpretations or justified
perturbations. Each callback must actually read rows; rendered annotations alone
are not independent validation. Include valid=True only for the stated measurement
scope. Invalid estimates call for measurement repair, not invented defaults.

Contract signature:
    executor.decide_and_execute(label, candidates, decision, branches,
                               nominal_branch=nominal, affects=None)
Here candidates is a list of {"measurement": evidence_id, "scope": "current",
"rationale": explanation}. Use scope="image_reference" ONLY for an estimate about
that immutable captured image (such as an initial image target); it does not certify
a current movable object's pose. Current evidence must have the current motion
epoch. decision(value) is a read-only function returning one branch name, or None
when undefined. branches maps each name to a no-argument bounded action program.
Declare nominal_branch before execution as the branch you would otherwise choose.
The runtime evaluates and records all alternatives before dispatching at most one
branch. Inspect its returned assessments/reason: unresolved disagreement may block
this local operation. Then revise the measurement or obtain distinguishing evidence;
do not treat unknown as task failure or silently bypass it using the same numbers.

Use physically different branch programs, and include action magnitude/target
choice in the decision if those change across interpretations. Agreement only on
image-axis sign does not establish world yaw or a safe motion distance. A branch
must not secretly pick a preferred unchecked estimate from a closure. Candidate
coverage is incomplete and uncalibrated; constant decision functions do not test
a hypothesis. Conditions and numerical boundaries must come from your analysis,
not a fixed template. Source programs, alternatives, branch choices and execution
are archived; latest_decision_contract is included in automatic state feedback.

Use feedback at dependency boundaries. Python runs the whole cell before you see
the next model-visible observation. Printing a receipt or requesting show() does
not pause the remaining commands. When a later command depends on an effect just
attempted in this cell, distinguish observed evidence from the effect you merely
predicted. Read workspace.read(receipt_id) to inspect numeric execution feedback
inside the program; printing the ID does not check it. If the needed evidence is
missing or the preceding action did not meet its necessary execution condition,
either run an actual measurement and branch on its result inside the program, or
end the cell after an informative, bounded operation and inspect the returned
observations before continuing the dependent action. Do not proceed with a release
or other dependent action solely because the preceding command returned. Gripper
closure or TCP arrival alone does not prove that the intended object moved or
became supported. Reuse adequate existing evidence; do not add checks to every
free-space move. Unknown evidence is not a default success branch, and an assumed
True is not a measurement. Diagnose is optional, useful only when quantitative
alternatives help choose different next actions.

For low-texture visible surfaces, tools.measure_region(image, seed_rc) extracts a
seed-connected local RGB boundary without texture keypoints. It does NOT identify
a complete object: valid only means a local color region was measured. Inspect
occlusion and same-color merging; never equate its centroid with whole-object pose.
Choose the seed from the current RGB or your own selector, not an invented value.
To retain the actual observation epoch and your executable measurement program:
    def inspect_visible_surface(seed_rc, camera="cam_head"):
        observation = executor.capture("surface measurement")
        def measure(rows):
            return tools.measure_region(rows[0]["images"][camera], seed_rc)
        evidence = executor.measure("local surface", measure, [observation])
        print(evidence, workspace.read(evidence)["value"])
        return evidence
This defines a helper; call it with your observed row/column only when useful.
Its unknown result gives a reason/next_check. Revise your selector or obtain an
allowed different view, or retain uncertainty and choose another approach; unknown
is not a reason to end the whole task. Store comparisons/checks with their evidence
dependencies. Prior regions become old evidence after motion; partial surfaces can
change between views, so a measured centroid difference alone does not prove the
intended object moved. Never automatically support holding/placed from region valid.

Every Python tool reply automatically includes physical_state: current object
references and compact measured values, relation assessments, stale calculations,
latest command receipt and latest operation summary (blocked_by/execution/errors).
It also includes latest_diagnostic when a quantitative branch test was run.
You need NOT spend a tool call to
read workspace.status() every round. Read workspace.object/read/operation/derived
only when the summary is insufficient or detailed historical evidence is needed.

For a local uncertainty that changes your next action, executor.diagnose can run
one measurement/probe and compare its numeric uncertainty interval to predeclared
branches. It is optional, not a required per-step workflow. Write a relevant
RGB/robot measurement and justify its uncertainty; do not use extra diagnosis
calls for facts already available in state. The measurement result schema is:
    {'valid': True, 'value': scalar, 'uncertainty': nonnegative_error_bound,
     'uncertainty_source': 'how the bound was estimated and its limitations'}
Unavailable evidence returns {'valid': False}. This is a schema, not a supplied
measurement algorithm; do not assume zero uncertainty for visual estimates.

Tools:
- get_3d/segment/back_project/image/show/state preserve existing robo signatures.
- segment_points(text,camera='cam_head',min_score=0.2,max_points=32) selects points
  inside a SAM3 mask; keypoints(image,mask=None,max_points=32,min_distance=5).
- track(frames,points_rc): CoTracker3 on 2..32 same-camera uint8 RGB frames already
  observed, with visible query points in frame 0; outputs tracks_rc, visible, usable.
- relative_motion(tracks,object_indices,reference_indices,min_points=3): 2D pixels,
  not 3D displacement or attachment proof. Insufficient points mean invalid.
- compute_relation(a,b,plane_normal=None,axis_a=None,axis_b=None): distances/angles.
- align_references(source,target,tcp,offset=(0,0,0),axes=('x','y','z')): translation
  hypothesis, assuming source follows TCP rigidly without rotating.
- project_ray_to_plane(origin,direction,plane_point,plane_normal): explicit geometry.
- transform_point(point,destination_from_source): supplied rigid 4x4 transform.
- inspect_crop(camera,box_rc,scale=2,step=-1): returns enlarged original RGB;
  box_rc=(top,left,bottom,right), not a new camera viewpoint. catalog() lists backends.

Workspace public API:
- add_evidence(value,observation_ids,label='agent measurement'): store supplied
  measurements with captured sources. Explicitly labelled agent_submitted; no
  automatic source verification, physical relation confirmation or state update.
  Mixed-motion-epoch sources may be archived but cannot refresh an object state:
  use executor.measure to compute an explicit current endpoint from temporal data.
- update_object(object_id,evidence_id,description): bind a current measurement to
  a persistent identity hypothesis; refresh invalidates dependent computations.
- object(object_id), read(evidence_id), operation(operation_id), status(): read only.
- derived(calculation_id): read a stored calculation; stale values are rejected.

Example (same scene/step; do not insert motion between capture and measurement):
    observation_id = executor.capture('before locating')
    block_observation = tools.get_3d('the red block')
    block_evidence_id = workspace.add_evidence(
        block_observation, [observation_id], label='RGB block localization')
    workspace.update_object('red_block', block_evidence_id, 'the red block')

Executor API:
- diagnose(label,measurement,branches,unit=...,action=None,parameters=None,affects=None):
  a one-call quantitative branch test, without registering a relation. Use when
  different possible measured outcomes require different next actions. Define the
  branch domains BEFORE probing, with at least two entries:
  {'name': ..., 'interval': [lower,upper], 'next_action': 'description, not code'}.
  Runs optional action(parameters) between captures, then measurement(rows) on the
  two RGB/state captures. No action is needed for static observation tests.
  measurement returns {'valid': True, 'value': scalar, 'uncertainty': nonnegative,
  'uncertainty_source': 'how this bound was obtained'}; unavailable evidence returns
  {'valid': False}. Values/bounds must be finite, in the declared unit. Uncertainty
  has NO default; a declared bound is not automatically a calibrated confidence.
  Only an entire value+/-uncertainty interval inside one domain and intersecting
  no other domain selects that branch. Overlap, gaps or invalid evidence are unknown.
  This does not certify physical success, confirm a relation, or execute next_action.
  Inspect/revise on unknown; never treat it as the default branch. Decide whether a
  probe is worth its native action cost; do not probe just to satisfy this API.
  Full plan/measurement/operation is saved as a diagnostic ID readable by workspace.
  Errors propagate with archived evidence; later motion makes the summary stale.
- capture(label='observation'): acquire RGB/proprioception and store an observation ID.
- measure(label,program,observations): execute read-only program(rows) on stored RGB
  and archive finite JSON with source/program provenance. rows contain images[camera],
  state, step, epoch. Prefer this over manual evidence for reproducible computations.
- define_measurement(name,program), define_relation(name,program,measurements,scope,
  objects=None,requires=None): register executable measurement/check programs.
  Measurement outputs need valid=True before checks may support a relation.
  Check(before,after) returns status supported/contradicted/unknown and a reason.
- execute(label,action=None,parameters=None,measurements=None,checks=None,
  requires=None,affects=None): verify preconditions, capture/measure before and after
  action(parameters), run checks in dependency order, update workspace relations.
  Requested checks are sorted by dependency; unrequested checks are not run.
  Unknown/stale/contradicted prerequisites block motion. No nested operations.
- inspect_requirements(names): report missing evidence; does not choose diagnostics.
- track(observations,points_rc,camera='cam_head',label='point tracks'),
  analyze_motion(track_id,object_indices,reference_indices,min_points=3): run toolkit
  analysis and archive results with original evidence epoch.
- compute(name,program,dependencies): run read-only program(inputs) and store its
  value, source and dependency snapshots. Dependencies: object:name, relation:name,
  derived:name, robot:state. Object measurement is inputs['object:name']['value'];
  robot:state has left/right tcp_pos. Declare all physical assumptions.
- execute_derived(name,action,label=None,checks=None,affects=None): reject stale
  calculations before execution, pass the dict value to action(parameters).

You choose operations, checks and diagnostic trials. Generated checks are not
trusted sensors. Preserve get_3d found/views/note and tracking visibility limits.
Unknown/occluded evidence must not be replaced with assumed success or failure.
Object current means a fresh estimate, not verified identity or grasp.
Refreshing an object also makes relations naming that object stale, not contradicted.
Related motion/source changes invalidate dependencies. Default motion invalidates
all objects; use affects only when justified. robot:state always changes on motion.
Direct robo motion still works but bypasses declared prerequisites. Ordinary Python
variables and mutable closures are not automatically versioned. Recompute stale
values; an action's parameter snapshot is not revalidated between primitive calls.
Motion receipts contain numeric feedback, not holding/reached certificates.
Only the native environment determines final task success. No depth/object GT/VLA.
"""

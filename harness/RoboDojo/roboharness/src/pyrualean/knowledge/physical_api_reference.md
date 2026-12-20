## 2. Writing programs: basic and robot-related interfaces

### 2.1 Basic programming interfaces

Use these predefined programming facilities:

- `np`: NumPy arrays, matrices, coordinate calculations and numerical computation.
- `math`: trigonometry, square roots and other mathematics.
- `print(...)`: output text, variables and intermediate results to inspect after the program returns.
- `display(image)`: attach an image array such as a crop or annotated image for review after the program returns. It does not pause execution.

These are general programming facilities, separate from the three robot-related interfaces. Combine them with ordinary Python variables, functions, branches and loops.

### 2.2 Robot-related interfaces

- **tools: physical toolkit.** Read images, localize and measure objects, analyze geometry and relative motion, and precheck/preview candidate motion.
- **robot: robot actions.** Move arms, open/close grippers, home, and execute saved joint plans.
- **workspace: physical workspace.** Maintain object size and position as Actor, read reusable programs, and save supported task experience; Debugger can read objects but cannot update them.

All three may be combined in one program; they do not require separate rounds. Define a named function:

```python
def NAME(...task_parameters...):
    ...
```

The harness calls it. robot, tools, workspace, np, math, print and display are directly available; do not pass the three interfaces as function parameters. Keep object estimates and supported task experience in workspace. Pass other intermediate values as task parameters to later functions.

Choose the function scope, action count and observation timing yourself. A program may combine measurements, calculations, branches, loops and several actions, or only return measurements. There is no need to choose a sensing/action mode. Use a separate measurement program only when you need its returned information before deciding the next program.

### 2.3 Program structure, feedback and access boundaries

Define exactly one top-level named function matching the submitted program name. Parameters should be task inputs such as target coordinates; no robot, tools or workspace parameter is required. Define helpers inside the function. Do not use decorators. The top level contains only that definition and allowed imports, not direct action calls; the harness invokes the function.

Function locals do not automatically persist into the next program. Store object estimates and task experience in their workspace sections, reuse saved function versions, and pass other computed values through parameters when needed.

Program feedback includes stdout, stderr, the return value, exception information and action receipts. Long output is truncated. Images are on demand: use tools.show(camera) or display(image) in the program to attach the views you want. Motion, measurement and workspace updates do not automatically attach images. Put tools.show at the end of an action program when you need fresh images to check its outcome in the next Observation; no separate observation-only call is required. tools.image(camera) returns an array for computation; use display to see it. Before/after RGB is archived for diagnosis and can be read with tools.frame; archival does not send it to the model. Historical observations do not become current evidence automatically.

Allowed computation imports include numpy, math, time, json, re, PIL, cv2 and scipy. time is not predefined; import it if needed. Waiting or timing does not replace native actions to advance simulation. Do not use os, sys, subprocess, pathlib, networking, file I/O, Python private internals, getattr or setattr. Use public data interfaces and workspace for records.

Service or argument failures may raise exceptions such as ToolError or ValueError. Handle ordinary measurement exceptions if you have a valid alternative. After controller rejection or blockage, further motion in the program stops: do not swallow the exception and force the old action chain to continue. EpisodeFinished means the episode has ended; stop the program.

For controller faults, execution_issue distinguishes a zero-step motion_target_rejected from motion_execution_stopped. It includes the failed target/receipt and preceding native steps. This is execution feedback, not an object-success judgment. For a zero-step IK rejection, first revise the target/orientation/route or use tools.check_motion; a physical sandbox is not mandatory. Earlier commands in the same function may already have released or moved an object. Inspect their effects and continue from the current state rather than replaying the whole function. Contact/retention failures may need Debugger even if the controller reported no error.

A program containing only measurements, printing or display still consumes a program call and time. Only actual native actions consume the native-action budget. tools.state().step is a recorded-state index, not cumulative native actions. Use the task card and execution receipts for budgets.

## 3. tools: physical toolkit — obtain and analyze information

Use tools for observations, estimated geometry, analysis and candidate-motion checks. Robot motion is issued through robot. The categories below organize tools in the same tools namespace, not additional namespaces or mandatory execution stages.

Camera names are cam_head, cam_left_wrist and cam_right_wrist. Images are uint8 RGB, normally (480,640,3). Pixel coordinates are (row,col), with (0,0) at the upper left, not a normalized 0–1000 scale. Check the actual image shape.

### 3.1 Images, camera calibration and robot state

```python
tools.image(camera='cam_head', resolution='high', step=-1)
tools.show(camera='cam_head')
tools.state(step=-1)
tools.camera_meta(camera='cam_head', step=-1)
tools.inspect_crop(camera, box_rc, scale=2, step=-1)
```

- image returns an RGB array; show attaches the current camera image to this turn's feedback. step=-1 is latest, 0 initial. Reading an array does not display it to the model; use display when needed. resolution is 'high'.
- State contains step, task, left, right, truncated; state.arm('left') selects an arm. ArmState contains tcp_pos (world grasp point, metres), pitch/yaw/roll (degrees), eef_pos (end-link position, metres), eef_quat (unit quaternion [w,x,y,z]), gripper (normalized opening), and joints (six joint angles, radians). truncated means the native-action budget is exhausted. This is robot proprioception, not object truth or task success.
- camera_meta returns shape, intrinsic_matrix (3x3 K), extrinsic_matrix (4x4 camera-to-world; Isaac -Z forward, +Y up). Wrist calibration changes with the arm; pair it with RGB at the same recorded step.
- inspect_crop takes integer box_rc=(top,left,bottom,right), with exclusive bottom/right bounds, and integer scale 1..4. It returns resized RGB for display, not a new viewpoint or additional visual detail.

Examples: print(tools.state().right.tcp_pos); display(tools.inspect_crop('cam_head', [100,200,220,340], scale=2)).

**Evidence images and interface lookup**

- tools.observe(label='program observation') captures current RGB and returns an evidence ID.
- tools.frame(evidence_id, camera='cam_head') reads saved RGB; tools.branch_frame(evidence_id, image_name) reads branch RGB, not main-scene state.
- tools.catalog() describes backend capability/limitations; tools.describe(name) returns the public signature and available documentation. Use 'get_3d_depth' or 'tools.get_3d_depth' for tools, 'robot.move_to' for actions, 'workspace.update_object' for workspace methods, or 'programs.' plus an exact program_id for a saved function. Documentation lookup does not execute the function or move the robot. Do not inspect private implementation attributes.

- tools.get_source(name, include_helpers=True) reads the real Python implementation of a predefined public function or a saved Actor/Debugger program. Use a qualified name such as 'tools.get_3d_depth', 'robot.move_to', or 'workspace.update_object', or the exact saved program_id (optionally 'programs.' + program_id). It returns source, signature, description and selected helper implementations; saved functions also include preconditions. If a function has several versions, select its exact program_id. This reads code without executing it or moving the robot; it does not provide arbitrary file/module/private-state access.

Use source lookup when understanding a computation or repairing/recombining a function would change the next action, rather than reading every function routinely. Print implementation text with result['source']; selected calculation helpers are in result['helpers']. Helpers shown inside source are explanatory implementation details, not extra public APIs. Build new named functions with the documented tools/robot/workspace interfaces, test the relevant behavior, then retain useful versions and operating experience.

```python
def inspect_function(function_name):
    result = tools.get_source(function_name)
    print(result['signature'])
    print(result['source'])
    for helper in result['helpers']:
        print(helper['name'])
        print(helper['source'])
```


Before writing workspace state inside reusable/sandbox functions, obtain local evidence with e=tools.observe('current scene'). Do not hard-code main-scene IDs in branch code or relabel an old measurement with new evidence.

### 3.2 Basic physical measurement: segmentation, depth and size

```python
tools.segment(text_prompt, camera='cam_head', min_score=0.2)
tools.estimate_depth(camera='cam_head')
tools.estimate_size(text_prompt, camera='cam_head', min_score=0.2)
```

Describe one visible object by color, shape and position. min_score is the segmentation confidence threshold. These tools read observations and do not move the robot.

- Segment (segment): found, centroid, area_px, score, box, camera. centroid is the floored mean mask pixel (row,col). score is in [0,1], possibly None if not found; missing masks have area_px=0 and centroid=None. box is the segmentation service's bounding box; do not assume it is inspect_crop's box_rc without conversion. This result does not contain 3D coordinates or a full mask array; use segment_points for foreground point selection.

- estimate_depth returns a dictionary with valid, depth_m[H,W], valid_mask[H,W], valid_fraction, camera, step, shape, intrinsic_matrix, extrinsic_matrix, source, depth_type, metric_scale_valid and reason. depth_m is estimated optical-axis depth in metres, not camera-to-point range or sensor depth. It uses DA3 1.1 with synchronized three-camera RGB and known metric calibration, without SAM or simulator truth. Inspect valid and valid_mask before numerical use. Invalid pixels are NaN; unavailable or stale inference returns valid=False. It returns data without displaying it; inspect selected values or explicitly display a visualization, rather than printing a whole map. Unchanged RGB/calibration reuses the backend's depth prediction.
- estimate_size returns a dictionary with found, valid, length_m, width_m, height_m, top_z, long_axis_deg, grasp_yaw, views, camera, step, source, size_type and reason. It uses RGB multi-view shape fitting: length/width are the footprint's minimum bounding-rectangle sides, height is above the table, and top_z is world top height. It is not DA3 size estimation. valid requires all three dimensions; unavailable fields remain None. grasp_yaw is a suggested downward closing direction, not a guaranteed grasp. A handle/spout can enlarge the footprint. The table-support/shape assumptions can fail for held, suspended, stacked, hollow or occluded objects; read views/reason and inspect RGB. Do not use these estimates as hidden thickness or exact hole clearance.

```python
def measure_dimensions(text_prompt):
    size = tools.estimate_size(text_prompt)
    print(size)
    if size['valid']:
        print(size['length_m'], size['width_m'], size['height_m'])
```


### 3.3 Three-dimensional localization and pixel back-projection

Use explicit backend names. Prefer get_3d_depth for text-selected visible surfaces and back_project_depth for a pixel you select yourself; choose the multiview methods when their shape/support assumptions are appropriate. A 3D result is an estimate, not an automatically chosen affordance or grasp point.

Choose for the geometry you need, not the object name alone:

- Prefer depth for visible curved or concave surfaces and parts not supported directly by the table, such as bowl interiors, holder cavities, handles or raised objects. Select an actual material surface rather than a hole/background. Tiny or thin parts, edges and occlusion can still be inaccurate.
- Multiview geometry can suit clearly segmented, table-supported shapes such as blocks, cans or upright bottle bodies when the support/shape model fits, especially with two or more consistent views and no warning. Thin pens or flat pieces may be blurred in learned depth; geometric estimates can be an alternative only when their support assumptions fit and views agree. Containers, stacks and held objects can violate those assumptions.
- Use RGB, mask identity and returned validity/notes to assess the estimate. A depth surface point and a geometric object center are different quantities; do not average them as interchangeable estimates. Choose a surface pixel for a particular contact location and use estimate_size separately for dimensions. You need not call both backends for every object.


```python
tools.get_3d_depth(text_prompt, camera='cam_head', min_score=0.2, *, pixel_rc=None)
tools.get_3d_multiview(text_prompt, camera='cam_head', min_score=0.2)
tools.back_project_depth(row, col, camera='cam_head')
tools.back_project_multiview(row, col, camera='cam_head')
```

**Depth-based localization and projection**

get_3d_depth combines text-based SAM segmentation and DA3 depth. It returns a dictionary: found, valid, xyz, depth_m, point_type, source, camera, step, metric_scale_valid, scale_basis, reason and segmentation_score. Read result['valid'] before result['xyz']. Default point_type='visible_surface_median' is the coordinate-wise median of visible segmented world points; it is not an object volume center and may not lie on a real surface. It does not provide center_xyz, top_z, height_m, length_m, width_m, grasp_yaw or views. Use estimate_size separately when dimensions are needed.

Optional pixel_rc=[row,col] requests that particular visible pixel, with point_type='visible_surface_pixel'; it must lie in the text-selected mask. Text masks can select the wrong instance. For similar objects or ambiguous descriptions, PREFER choosing the intended absolute RGB pixel yourself and calling back_project_depth instead: no text or SAM is used.

back_project_depth returns a dictionary: valid, xyz, depth_m, pixel_rc, camera, step, point_type='visible_surface_pixel', source, segmentation_used=False, metric_scale_valid, scale_basis and reason. xyz is world metres; depth_m is optical-axis metres. No geometry fallback occurs when depth inference fails. Change the view/selector or measure again; do not invent depth. Neither depth interface returns complete dimensions, a contact guarantee or task success.

Depth is inferred jointly from the current synchronized three RGB views and known K/C2W, not simulator depth. Camera baselines provide metric scale; metric_scale_valid is calibration validity, not an accuracy certificate. Tiny objects, boundaries, holes, background and occlusion can produce errors. Use actual image dimensions, NOT normalized 0–1000 coordinates. For grasp/contact height, select a visible surface pixel rather than treating a median as an actual contact point. Pair calibration and images at the same step; refresh changed positions after motion.

```python
def measure_surface(row, col, camera='cam_head'):
    point = tools.back_project_depth(row, col, camera=camera)
    print(point)
    if point['valid'] and point['xyz'] is not None:
        print(point['xyz'], point['point_type'])
```

**Multi-view geometric localization and projection**

These methods fit geometry to calibrated RGB silhouettes and shape/support assumptions; they are not a stereo-disparity model. Their object-center estimate and a depth visible-surface median are different physical quantities.

```python
tools.get_3d_multiview(text_prompt, camera='cam_head', min_score=0.2)
tools.back_project_multiview(row, col, camera='cam_head')
```

Describe one visible object by color, shape and position; min_score is the segmentation confidence threshold. get_3d_multiview and segment read current observations without moving. back_project_multiview intersects a pixel ray with an estimated surface; a pixel alone does not determine true depth.

- ObjectSight (get_3d_multiview): found means a mask passed the threshold, not that 3D geometry succeeded. center_xyz is the footprint's minimum bounding-rectangle center at half-height above the table, not necessarily a grasp point. top_z is world height of the top; height_m is height above the table. length_m/width_m are long/short footprint sides; long_axis_deg is the long-axis direction from +x (-90..90 degrees); grasp_yaw suggests a downward grip across the narrow side. views counts agreeing views; score is segmentation confidence; centroid is the mask-center pixel; area_px its pixel count; camera the camera name; note explains limitations. Geometry may be None even with found=True.
- SeenPoint (back_project_multiview): pixel, xyz, depth_m, camera, surface. xyz is world coordinates. depth_m is estimated optical-axis depth, not sensor depth. surface='object' means estimated object surface; 'table' means table intersection, including fallback for objects too flat or far to measure. Thin suspended parts are unreliable.

State, ArmState, ObjectSight, Segment and SeenPoint are immutable result objects: read their attributes rather than assigning to them. Save revised estimates in new variables or workspace. get_3d_multiview/back_project_multiview also support string-key indexing/get. Do not treat None as zero. Missing camera/service or invalid pixels may raise an error.

```python
def measure_object():
    sight = tools.get_3d_multiview('white bowl', camera='cam_head')
    print(sight)
    if sight.found and sight.center_xyz is not None:
        print(sight.center_xyz, sight.top_z, sight.grasp_yaw)
    seg = tools.segment('white bowl', camera='cam_head')
    if seg.found and seg.centroid is not None:
        row, col = seg.centroid
        point = tools.back_project_multiview(row, col, camera='cam_head')
        print(point.xyz, point.surface)
```

**Multi-view measurement and viewpoint guidance**

- Three colour cameras, 640x480, and no depth image.  `cam_head` is the
  authority for identity and coarse geometry: which object, which
  destination, the overall layout.  The wrist cameras show what an arm is
  about to grasp or is holding, and a measurement needs one of them to be
  three-dimensional.
- `get_3d_multiview(text, camera)` segments the object and measures it in 3D from the
  cameras that see it: `center_xyz` (footprint centre, half its height),
  `top_z`, `height_m`, the footprint `length_m` x `width_m` (the smallest
  rectangle around it), its long axis `long_axis_deg` (from +x) and
  `grasp_yaw`, the `yaw` that closes pointing-down fingers across its narrow
  side (a cube's: across two faces).  `center_xyz` is the middle of that
  rectangle: a handle, a spout or a tail belongs to the footprint and pulls
  the middle away from the body's.  A hollow one (bowl, bin) gives its rim as
  `top_z`.  Nothing moves.
- One camera cannot tell how tall a thing is: a low deep object and a tall
  shallow one look the same from it.  `views` says how many cameras agreed on
  the measurement.  With `views >= 2` and no `note`, a block, a can, a bowl or
  the body of a bottle is sometimes estimated within 1-3 mm in favorable views, including height; this is not an accuracy guarantee.  A `note`
  that the cameras agree only roughly means the second camera saw part of it
  or saw it badly: the position is usable, the height may be centimetres off.
  With `views == 1` the height is a guess, the tallest upright shape that
  fits the one image: close for a box or a can, wrong for a bowl, a cup, a mug
  or anything wider above than below, and for a tall thing that tapers.
  `center_xyz` is then off, along the line away from the robot, by about half
  of what the height is wrong by, and `note` says that it is a guess.
- The view that settles a measurement is from above.  For something low it
  is the one a top grasp passes through anyway: the gripper pointing straight
  down with its grasp point 8-10 cm above the object (`move_to([x, y, top_z +
  0.09], arm, pitch=90)`).  For something tall (a bottle, a holder) or further
  out, where a gripper pointing straight down does not reach, tilt it:
  `pitch=45` to `60`, the grasp point over the object and 5-10 cm above its
  top (for a 19 cm bottle near the robot, `move_to([x, y + 0.04, 1.03], arm,
  pitch=60)`; at that height an arm reaches to about y = 0.05).  The wrist
  camera then looks down on the object while the head camera sees it from the
  side, which can improve geometry. Do not assume 1-2 mm accuracy on a block or 3-4 mm on a bottle from viewpoint alone.  So: `get_3d_multiview` from where you are for a first position,
  move above it, `get_3d_multiview` again, and grasp or place by the second reading.  Do
  the same over the place where something is to be put down (a stack, a slot,
  a container) just before lowering onto it.
- At the start each wrist camera sees the table ahead of its own arm, from
  about y = -0.15 outward and some 40 degrees to either side; what lies close
  to the robot's edge of the table, or under a gripper, it does not see.
  Measure everything you will handle once while both arms are home, and check
  `views`.  A level gripper cannot be brought nearer to the robot than where
  it starts, so there is no "from short of it" view of a near object: look
  from above.
- An arm over the table hides what lies behind and under it from the head
  camera.  Of an object half hidden, one camera gives a place that can be
  10 cm off; `note` then says that the arm is in front of part of it, or (when
  it was measured taller before) that the arm hides part of it and no
  position is given.  Of an object fully hidden the segmenter returns the
  best OTHER match for your words: a part of the gripper, a different object,
  something beyond the table.  The signs are a `score` below about 0.4, a
  centre far from where the object was, or a `note` that the mask lies on the
  robot's own arm or that what it shows is not on the table (no position
  then either).  In every one of these cases move the arm aside or `home` it
  and `get_3d_multiview` again; never act on a low-score reading that disagrees with an
  earlier good one.
- An object measured once with `views >= 2` keeps its height: a later
  `get_3d_multiview` with the SAME prompt uses it when only one camera sees the object
  then, or when the cameras agree on it less well than they did (`note` says
  so).  A new height replaces it once the old one no longer fits what the
  camera shows (the object fell over).
- `get_3d_multiview` takes the object to stand on the table.  Something lying on top of
  another object, inside a container or in a gripper is not measured
  correctly (it comes out further away and larger): work out where it is from
  where you put it and from the images.
- `segment` + `back_project_multiview` give one mask and one point.
  `back_project_multiview(row, col, camera)` segments whatever is under that pixel,
  measures it as `get_3d_multiview` does and returns where the pixel's ray meets it
  (`surface == "object"`); a pixel on the table top itself returns that point
  of the table, exactly (`surface == "table"`), and so does one on something
  too flat or too far to measure.  A thin part in mid-air (a peg, a handle)
  is not measured reliably.
- These tools read the current observation. Update geometry after an action changes it; if current images confirm it unchanged, reuse the estimate following section 5.
- A mask is the best match for the text, not proof of identity.  Describe one
  object by colour, shape and position; check `score` and where `centroid`
  falls in the image before acting on it.  If a name finds nothing, try what
  it looks like (`"yellow cube"` for a textured block).  Words like "left"
  or "front" do not make it choose another of several alike objects: when two
  prompts give the same centre they found the same object; tell instances
  apart in the image (or with `segment`'s box) instead.  What the robot's own
  arm hides of an object is not measured: it comes out smaller and
  off-centre (move the arm away first).
- `tools.image(camera)` returns the recorded picture as an array for your own
  analysis.

### 3.4 Tracking and geometric analysis

**Local regions, keypoints and tracking**

```python
tools.measure_region(image, seed_rc, color_tolerance=0.08)
tools.keypoints(image, mask=None, max_points=32, min_distance=5)
tools.segment_points(text_prompt, camera='cam_head', min_score=0.2, max_points=32)
tools.track(frames, points_rc)
tools.relative_motion(tracks, object_indices, reference_indices, min_points=3)
```

- measure_region extracts the seed-connected, similar-color region; color_tolerance is in (0,1). It returns valid, status, reason and available area_px, bbox_rc, centroid_rc, contour_rc. Inspect reason on failure. A local visible region is not a complete object.
- keypoints uses Shi-Tomasi; optional mask is a same-sized boolean foreground mask. Returns points_rc, valid, count, method, reason. max_points is 1..256, min_distance at least 1 pixel.
- segment_points segments then selects foreground points, returning points_rc, valid and camera/step metadata. Verify the selected instance visually.
- track uses CoTracker3 on 2..32 same-camera, same-size uint8 RGB frames and points visible in frame 0. Returns tracks_rc[T,N,2], visible/usable[T,N], usable_fraction and model provenance. Check catalog if unavailable; never invent tracks.
- relative_motion takes the track result and disjoint object/reference point-index lists. It returns valid, per-frame frames (including relative_displacement_rc_px), and reason. Units are pixels; this is not 3D rigid-pose estimation or proof of a stable grasp.

For example, select points=tools.keypoints(frames[0]), then pass points['points_rc'] to tools.track. Use segmentation to constrain selection when object identity matters. Do not mix different cameras into one tracking sequence.

Use tracking when a single image cannot distinguish an empty grasp from a later slip, or when measuring object motion after a push could change the next action or repair. Compare object and gripper/reference motion across frames; trajectories provide evidence, not a grasp verdict or a causal diagnosis. If current images already show the result clearly, judge directly without tracking. Prefer a fixed camera; wrist-camera motion, occlusion and tracking errors can mimic object motion. Do not interpret raw pixel displacement as world displacement. Select frames spanning the relevant action and points visible in the first selected frame; current segment_points selections must not be applied to an earlier frame without establishing correspondence.

**Explicit geometry**

```python
tools.compute_relation(a, b, plane_normal=None, axis_a=None, axis_b=None)
tools.align_references(source, target, tcp, offset=(0,0,0), axes=('x','y','z'))
tools.project_ray_to_plane(origin, direction, plane_point, plane_normal)
tools.transform_point(point, destination_from_source)
```

- compute_relation takes same-frame 3D points and returns delta_xyz=b-a, distance_m; a plane normal adds signed_plane_distance_m from a to the plane through b; providing both axes adds axis_angle_deg.
- align_references assumes source remains attached to TCP with unchanged orientation. It translates TCP so source reaches target+offset, returning target_tcp_xyz, translation_xyz, source_minus_tcp_xyz and the assumption. axes selects coordinates to align. It does not verify attachment.
- project_ray_to_plane returns xyz and constructed=True. Degenerate/parallel rays or intersections behind the origin raise an error. It is not measured depth.
- transform_point applies the supplied 4x4 rigid destination-from-source matrix to a point and returns xyz. Translation is in metres and the rotation must be valid.

Example: tools.compute_relation([0,0,0.8], [0.1,0,0.8]) describes a 0.1 m separation. These calculations process supplied estimates; they produce no new physical observation.

### 3.5 Motion precheck and visual preview

```python
tools.check_motion(xyz, arm='right', pitch=None, yaw=None, roll=None, obstacles=None)
tools.preview_plan(plan_id, cameras=None)
```

Use these tools before committing to a candidate when its approach, orientation or clearance is uncertain, not only after an IK error. Choose a concrete question for the check; ordinary low-risk movements do not all need planning or previews. Both Actor and Debugger can use them without moving the robot or starting a physical sandbox.

check_motion uses cuRobo v2 to find a joint path to your proposed world TCP pose. It does not select the task-relevant point or automatically align the gripper. Supply obstacles as current RGB-estimated world boxes in metres, e.g. [{'name':'holder_wall', 'center_xyz':[...], 'size_xyz':[...], 'evidence_ids':[current_id]}]. The table is included; the fixed base mount is excluded because it intersects its mounting surface. A solid box cannot represent a container's empty opening; choose an approach above it or model the visible walls, rather than treating the whole container as free space or filling its opening with a solid obstacle.

Read status=plan_found/no_plan_found/unavailable and limitations. Only plan_found provides a plan_id for preview or execution. no_plan_found does not prove unreachability; unavailable is a backend/configuration failure, not evidence about the target. Collision checks cover a single-arm sphere model, not fingers, the other arm, held objects, contact or grasp stability.

preview_plan displays the candidate fingers (magenta), target TCP (yellow) and TCP path (cyan) on current RGB. Compare them with visible object boundaries, openings and support edges. The finger wireframe uses the current opening; it does not predict a different future opening. Camera poses are current, including wrist cameras: this is not a future wrist-camera image. Use the head view and another useful view when a single projection is ambiguous. The overlay has no occlusion, held-object geometry or physical-response prediction.

The overlay returns an image and projection metadata, not finger-to-object distances, collision labels or a grasp-quality score. Apparent separation in a 2D view does not establish 3D clearance: a finger can project beside an object while lying above, below or behind it. Use this as a visual clue for obvious misalignment, not an automatic finger/contact check. The following are possible uses, not task-by-task validated capabilities.

Examples of useful questions:

- **Thin-object grasp:** Before grasping a pen, key or screw, inspect the projected finger positions and closing direction for obvious offsets from the intended body region. Looking as though the fingers straddle it in the image does not establish their 3D placement or eventual contact. A visually plausible pose still needs actual grasp/lift verification.
- **Insertion or narrow placement:** For a pen/tube holder, keyhole, charger socket, coin slot or toaster, inspect the gripper's approach relative to the opening. Also measure the held object's tip/axis and its offset from TCP: the preview does not draw the pen, key or plug. A centred TCP alone cannot prove the tip is aligned. With unchanged orientation, align_references can compute the corresponding translation; after rotation, re-estimate the attachment relation.
- **Hanging and stacking:** Before approaching a mug rack, peg, bowl rim or advanced stack, inspect the projected finger placement for obvious overlap with the visible fixture; this does not measure 3D finger clearance. Check object-to-support alignment separately and verify seating/support before release. The held mug/bowl and the other arm are not collision-checked.
- **Crowded storage or occlusion:** Before entering a toolbox/stand, moving a bulky object past neighbours, or retreating an arm that hides the target, compare candidate approaches using explicit estimated obstacle boxes. For occlusion, propose a viewpoint yourself, then check fresh RGB after moving; the planner does not predict visibility or choose viewpoints. Reobserve moving targets before acting on old conveyor positions.
- **Large reorientation:** Before standing up a held pen, turning a key or tilting a bottle/cup, check alternative target poses rather than repeating a rejected wrist-flip path. Inspect the target fingers and path, but account separately for the held object's swept volume. A valid path cannot predict liquid flow, ball landing or retained grasp.
- **Pressing, pushing and folding:** A preview may help place fingertips near a button or contact region. It cannot establish press depth, pushing response, cloth deformation, stable support or the correct task sequence; these require actual observations and, when needed, physical diagnosis.

You can check a few plausible poses and preview the successful plans in one measurement program, then compare the returned images. Keep printed results compact. If visual review is needed, return before executing: images are seen only after return. Change an unsuitable target and plan again; do not merely acknowledge a mismatch and execute the old plan.

```python
def preview_candidate(target_xyz, arm='right', pitch=None, yaw=None, roll=None, obstacles=None):
    plan = tools.check_motion(target_xyz, arm=arm, pitch=pitch, yaw=yaw, roll=roll, obstacles=obstacles)
    print({key: plan[key] for key in ('status', 'plan_id', 'error') if key in plan})
    if plan['status'] == 'plan_found':
        tools.preview_plan(plan['plan_id'], cameras=['cam_head'])
    return plan.get('plan_id')
```

After inspecting the returned preview, pass the chosen printed/returned ID as a later program parameter:

```python
def execute_checked_plan(plan_id):
    result = robot.execute_plan(plan_id)
    tools.show('cam_head')
    return result
```

robot.execute_plan follows the stored joint waypoints with gripper KEEP; move_to plans independently. A separately requested line descent/insertion is a new trajectory, not execution of the previewed joint path; assess its own receipts and physical feedback. IDs are episode-local and single-use. Any intervening motion, gripper change or edit to workspace object records/notes invalidates the plan; print/return the ID rather than adding a workspace object just to remember it. Replan when the state or geometry changes. Native actions determine execution timing, not cuRobo velocity/acceleration replay; tracking faults stop execution. There is no automatic fallback. A synthetic preview is not evidence of a completed grasp/placement, and a found plan does not prove the physical task effect. Inspect actual post-action RGB.

## 4. robot: robot actions — change the physical environment

### 4.1 Actions and execution feedback

```python
robot.move_to(xyz, arm='right', gripper=0,
              pitch=None, yaw=None, roll=None, path='line')
robot.set_gripper(arm, gripper, opening=None)
robot.home(arm='both')
```

- move_to: xyz is three finite world coordinates, metres. arm is 'left' or 'right'; the other holds. gripper is 1 close, -1 open, 0 maintain the last command; use 1 while carrying. Angles are degrees, None retains current orientation. path='line' is straight-or-nothing, 'joint' swings joints and is unsuitable near objects, 'auto' allows joint fallback. Default is 'line'. fine forces short straight segments; transit passes path to the underlying planner.
- set_gripper: arm is required, gripper is 1 or -1; opening is only valid with -1, in (0,1]. Example: robot.set_gripper('right', -1, opening=0.5).
- home: arm is 'left', 'right' or 'both' (default). It preserves the gripper command. The underlying swing stops when all joint errors are below 0.01 rad or after 25 swing actions, so returning does not guarantee homing succeeded.
- robot.execute_plan(plan_id): follow the stored joint path with KEEP, without replanning; see motion precheck constraints in section 3.5.

Actions are synchronous; the next Python statement runs after return. The result is a receipt dictionary with tool, parameters, values, commands and other metadata. For example, receipt=robot.move_to(target, arm='right'); print(receipt['values']).

move_to values include target_xyz, start_xyz, final_xyz, dist_to_target_m, orientation_error_deg, final pitch/yaw/roll, path, ik_error, note, blocked, steps_used, truncated. path is line, joint or None; note may describe an approximate reachable pose; ik_error explains rejection. fine returns its last subsegment's receipt: steps_used there is not the total program cost; use execution records for total cost.

set_gripper values include commanded, opening, steps_used, step, step_limit, truncated. home includes arm, max_joint_error_rad, steps_used, truncated. Unavailable fields may be None. Action receipts do not expose holding, reached or held-object width_m. estimate_size provides a geometric width_m estimate; it is not a held-object measurement. Use numeric errors and RGB to assess effects, not receipts alone as object-success proof.

World xyz uses metres; angles use degrees. CLOSE=1, OPEN=-1, KEEP=0; detailed semantics below. Choose profile='fine' for intermediate targets <=1 cm/5 degrees, or 'transit' for the underlying motion planner. fine specifies target resolution, not guaranteed physical speed or success.

Describe the function's expected physical effect. On completion, the caller receives receipts and any explicitly requested images without an extra judge model call. Controller errors stop subsequent commands, retain partial before/after evidence on disk, and return for observation and debugging decisions.

Images and results reach the model after the function returns. display attaches an image without pausing. See section 6 for observation timing. Native-action, model-call and time budgets still apply.

### 4.2 Coordinates, units and robot

- Two ARX-X5 arms, `"left"` and `"right"`, stand side by side at the near edge
  of a table; the head camera looks down the table from the robot's side.
  World frame: x across the table (the LEFT arm is at negative x and on the
  LEFT of the head image), y away from the robot towards the far edge, z up;
  metres and degrees.  The arms' bases are at x = -0.30 and +0.30, y = -0.45.
- The table top is at z = 0.765.  Read object heights from the scene
  (`estimate_size` or selected depth surface points), never assume them.
- The task instruction in the task card (also `tools.state().task`) is generated by the benchmark for this
  layout and is authoritative: read it before planning and obey it verbatim.

### 4.3 Grasp point and orientation

- `move_to` drives an arm's GRASP POINT: the middle of the finger pads, 0.145 m
  out from the end-effector link along the pointing direction.
  `tools.state().left.tcp_pos` reports it; `eef_pos` is the link behind it.  The
  pads span about 1.2 cm either side of the grasp point and the fingertips
  reach 1.3 cm beyond it, so pointing straight down the grasp point cannot go
  lower than about 1.5 cm above the surface under it.
- The orientation is three angles (`tools.state().left.pitch`, `.yaw`, `.roll`):
  `pitch` 0 points level and 90 straight down; `yaw` is the heading of the
  pointing direction on the table, 0 away from the robot, +90 towards the
  robot's left (-x); `roll` turns the fingers about the pointing direction.
  The starting pose is level, pointing away, `0, 0, 0`.
- Pointing straight down (`pitch=90`), `yaw` alone sets how the fingers lie:
  they close along the line at `yaw` degrees from +x (counter-clockwise seen
  from above), and `roll` reads 0.  An EMPTY open gripper's fingers are
  interchangeable, so `yaw` and `yaw + 180` are the same grasp and such a
  move may arrive at either (`note` says so).  Holding something, a move
  always arrives at exactly the angles asked: that is how a held object is
  turned (pouring, standing something up, twisting).
- An angle you leave out of `move_to` keeps its current value: a plain
  position move does not turn the gripper.

### 4.4 Motion

- `move_to(xyz, arm, gripper, pitch, yaw, roll, path)` solves the arm's
  inverse kinematics for the full pose in the library (not in the simulator)
  and commands joint angles. The Physical action wrapper defaults to
  `path="line"`. With explicitly selected `path="auto"` the grasp point follows a
  straight line, about 2 cm or 8 degrees per native action; where the line
  cannot be followed the joints swing straight to the solution (up to 0.15 rad
  per joint per action) - away from objects only.  `path="line"` is the line
  or nothing: use it for every approach, descent and lift near objects.
- In earlier simulator checks, pointing-down targets over the table arrived within
  0.1 mm and 0.3 degrees, and line descents stayed on the line. These figures do
  not certify a new action. Read numeric pose errors and blocked/IK diagnostics
  in the operation receipts; object outcomes require RGB verification.
- Nothing moves when the pose is out of reach or every way there puts the arm
  into the table: `ik_error` says which, `steps_used` is 0, and for a pose
  out of reach it names nearby poses that ARE reachable ("reachable instead:
  pitch=45 at this position, or z=0.860 with this orientation").  Take one of
  those, or the other arm; do not repeat the pose.  A pose missed by at most
  2 cm and 8 degrees is taken anyway: the arm goes to the closest reachable
  pose and `note` says how far off it is.
- Reach depends on height and pitch (measured from the arm's kinematics and
  joint limits, pointing away from the robot).  Straight down (`pitch=90`)
  the grasp point must stay LOW: at z = 0.80 an arm reaches out to y = 0.0
  (0.05 straight in front of it), at z = 0.90 to y = -0.05, at z = 1.0
  nowhere.  At `pitch=60` it reaches to y = 0.15 at z 0.80 and 0.05 at z 1.0;
  at 45 to 0.2 / 0.1; level (`pitch=0`) to about 0.3 at any of these heights.
  Across, pointing down near the table, the right arm reaches from x = -0.15
  to 0.75 at y = -0.3, from -0.1 to 0.7 at y = -0.15 and from 0.1 to 0.5 at
  y = 0.0; the left arm is the mirror image.
- So: a top grasp suits objects lower than about 0.15 m, approached from at
  most 6-8 cm above; take tall objects (bottles, cups) from the side, level or
  slightly tilted (`pitch` 0-30, `yaw` towards the object), at about half
  their height.  To carry something over a rim higher than about 0.9 m (a
  box, a holder) hold it at `pitch` 30-60 or level: pointing straight down
  cannot get that high.  Beyond that reach use the other arm, or push or hand
  the object closer first.
- Carrying past things: lift first (straight up, `path="line"`), travel
  above everything in the way, come down over the destination.  A container
  or fixture an arm bumps moves, and most tasks check where it ended up.
- `blocked` set means the arm stopped short of its waypoints: something is in
  the way (an object, the other arm).  Look before trying again.
- The other arm holds its joints during a motion.  Move one arm at a time and
  keep the idle arm out of the working arm's way.
- To twist something held (a key, a cap, a knob), `move_to` the same point
  with another `roll` (straight down: another `yaw`); the last joint turns
  and the grasp point stays.  The wrist joint stops at about +-178 degrees.
- `home(arm)` returns one arm, or `"both"`, to the joint angles it started
  with and keeps the grippers as they are: a grasp point below 1.0 m first
  goes straight up by up to 6 cm, then the joints swing straight back.  It
  took 5 native actions from a short reach and more than 10 from a long one;
  inspect numeric joint/pose errors and current robot state to decide whether
  another home command is needed. Release what you hold and
  get clear of tall things before it: the swing plans no path.
- A press (button, switch, key) is a motion: close the gripper, come down
  pointing straight down over the point, `move_to` a grasp point 1-2 cm
  BELOW where the fingertips would touch (they reach 1.3 cm beyond the grasp
  point) with `path="line"`, then back up.  The fingertips stop where the
  button bottoms out, so a nonzero target error can occur there: measured on
  `swap_blocks`, every command from 1 to 2.8 cm deep stopped about 7 mm below
  the button's top, the bottom of its travel.  Nothing reports whether a press
  registered; look for the effect the task expects.  Count your presses: a
  task that asks for three fails with two or four.
- In a few tasks a third arm, driven by the benchmark, takes part (an
  opponent's moves, a demonstration to watch).  It moves only while native
  actions run - your motions, or `set_gripper(arm, -1)` on an open
  gripper, which spends about 2 actions and moves nothing - and an opponent
  may wait until both your arms are back near their start before it plays.
  When the instruction says to wait or to watch, home both arms and let time
  pass that way, looking at the head camera, until it has finished.
- For budgeting: a 10 cm line costs about 5 native actions, a 40 cm swing
  with a 90 degree turn about 15; `steps_used` reports it.  Every native action
  counts against the episode's budget (the task card states it; native step counts
  and step_limit in execution receipts tell you where you stand). When it is spent the
  state reports `truncated` and no motion is possible.

### 4.5 Gripper and grasp/placement

- Two conventions. Commands are signed: CLOSE=1 closes / holds,
  OPEN=-1 opens, KEEP=0 keeps commanding what the gripper
  was last told (a held object stays squeezed, a partial opening stays).
  Reported openings (`tools.state().left.gripper` and receipt opening) use
  1.0 for open and 0.0 for closed. These readings alone do not certify contact,
  retention, object identity or task completion.
- `robot.set_gripper(arm, gripper, opening=None)` runs a full stroke without
  moving the arms (typically 2 to 10 native actions). Its gripper argument must
  be CLOSE=1 or OPEN=-1; KEEP=0 is valid for move_to but NOT set_gripper.
  An explicit opening is accepted ONLY with OPEN=-1 and 0 < opening <= 1.
  For example, `robot.set_gripper('right', -1, opening=0.55)` requests a partial
  opening, even if this narrows a currently fully open gripper. Do not use
  CLOSE=1 or KEEP=0 together with opening.
  The nominal gap is about 0.002 + 0.109 * opening metres (0.5: 5.7 cm).
  This geometric estimate helps choose clearance between neighbours; it is not
  a measured object width or proof that an object is held.
- The fingers are position-controlled: the squeeze grows with how far the
  object keeps them from closing (about 23 N per cm per finger), so a thin
  part is held weakly.  Grasp it near its centre of mass and turn it in small
  steps.
- Confirm that the INTENDED object moves with the arm after a lift, using
  wrist/head RGB and its former location. An empty former location alone is
  insufficient: the object could have fallen. A held object is hard to
  localize because the gripper covers it. Describe uncertain retention in Observation, and leave an unlocalized object
  position null; neither closure nor successful TCP motion proves retention.
- Carry with `gripper=1` in every `move_to` that transports an
  object; `-1` in a motion drops it.
- Thin and flat parts (handles, boards, a set square) are easy to miss or let
  slip: close across the thin side and inspect the actual finger/object contact
  and object motion. Revise a missed or unstable grasp from RGB evidence; do not
  infer retention from an opening reading alone.
- A top grasp with these tools: localize with `tools.get_3d_depth` and estimate its top/orientation with `tools.estimate_size` or selected visible depth points; `robot.set_gripper(arm, -1)`;
  `move_to` above it pointing down (`pitch=90`, 8-10 cm above the estimated top (`size['top_z']` when size is valid)) and
  remeasure from there (see section 3); choose yaw from the visible axis or a valid size estimate’s grasp_yaw and
  descend with `path="line"` until the pads cover the top part of the object
  (a 3.5 cm block: grasp point about 1.8 cm below its top, and never lower
  than 1.6 cm above the table: a target below that is refused);
  `robot.set_gripper(arm, 1)`; lift with `path="line"`; confirm. A side grasp
  of an upright object: level (`pitch=0, roll=0`: the fingers close
  horizontally), `yaw` pointing from the arm's base at the object, grasp
  point 3-5 cm above its top; then down with `path="line"`, the open fingers
  passing on either side of it, to about half its height.  An approach from
  short of the object, towards the robot, is often out of reach this close to
  the base.
- To put something down, lower it with `path="line"` until its bottom is just
  above the surface (support top + object height, plus a few mm), open, and
  lift straight up before moving sideways.

## 5. workspace: objects, reusable programs and task experience

The workspace has three public sections: objects, programs and skills. Objects belong to this episode. Reusable programs and experience are stored by task name; at episode startup, only this task's entries are loaded into programs and skills. Objects are rebuilt for each episode; old layout coordinates are never carried into a new layout. Function lists and experience are provided automatically before requests: first the complete snapshot, then updates. Use the latest entries; workspace.status() returns the complete current public view. Put visual judgments in this reply's Observation, not a separate judging or bookkeeping call.

### 5.1 objects: current size and position

Objects display only size=[length,width,height] in metres and position=[x,y,z] in world metres; unknown/stale positions are null. Keep a stable point meaning: visible surface, object center, grasp target and robot TCP are different quantities. Size and position are independent; a size measurement does not refresh coordinates, and a position measurement does not refresh size.

For an object you are about to manipulate whose position will be reused across programs, first choose a stable object/point ID and its reference, and bind it during the measurement program you already need. Pass object_id to the measurement so the framework records its actual evidence, method and epoch; do not separately copy bookkeeping IDs. A SAM text prompt is only a selector, never an automatically unique object identity: check the visible instance before reusing an ID. Temporary one-off pixel calculations do not all need object records.

```python
def measure_part(row, col):
    workspace.bind_object('part_surface', reference='surface_point')
    tools.back_project_depth(row, col, object_id='part_surface')
    return workspace.read('part_surface')

def approach_part(clearance):
    p = workspace.read('part_surface')['position']
    if p is None:
        return  # obtain the missing observation/measurement instead of inventing xyz
    robot.move_to([p[0], p[1], p[2]+clearance], arm='left', pitch=90)
```

These functions may also be combined: binding, bound measurement, reading and motion are allowed in one execute with affected_objects=['part_surface']; registration is checked before the first native action. No separate registration or measurement round is required. Submit the first program with affected_objects=[] and the second with affected_objects=['part_surface'] if it can affect that part. A free-space retreat may use []; unrelated objects then retain their coordinates. Omit the scope or use ['*'] when impacts are unknown. Scope is Actor's estimate, not automatic contact detection. Motion invalidates the affected position; it never writes the robot target/TCP as object position.

Bound measurement methods: get_3d_multiview (and geometric get_3d) write object_center; back_project_depth/back_project_multiview and DA3 get_3d_depth/get_3d_da write surface_point. get_3d with pixel_rc is also a surface point. Use separate IDs for different reference points; a mismatch is rejected. Use tools.estimate_size(selector, object_id=...) to update size alone. Invalid measurements write null for that field, not zeros. The framework cannot prove that a valid selector chose the right physical instance.

In the next Observation, assess the real effect, then update in the next useful Python program without a separate bookkeeping reply. If fresh RGB shows an empty grasp left the object unchanged, workspace.confirm_unchanged('part_surface', explanation='...') retains the old estimate and its original measurement provenance. If it moved, remeasure with object_id when the next action needs its position; if unlocalized, workspace.update_object('part_surface', xyz=None) leaves it unknown. Confirmation is a visual consistency claim, not a new millimetre-accurate measurement. Do not localize after every motion by default.

When adapting Actor source for a sandbox trial, remove bind/update/confirm calls and measurement object_id arguments; use fresh measured local variables rather than trying to refresh the read-only object records. Publish the tested measurement/action function, and let Actor update its main-scene object record after actual execution inside its next useful program. Do not call an untested rewrite the same tested version.

Only main Actor may bind/update/confirm objects. Debugger and sandbox programs can read workspace and perform ordinary measurements, but must omit object_id; branch evidence cannot refresh main objects. Objects/programs/skills remain the three small public sections. Legacy update_object(..., evidence_ids=..., reference=..., method=...) and confirm_unchanged(name, evidence_ids, explanation) remain accepted. Metadata is optional at the public boundary when the current evidence/binding supplies it; a fresh text/size update never refreshes an old position.

### 5.2 programs: reusable operation functions

The current task's program entries show the callable signature, preconditions and description. description explains the actual procedure, calculations and implementation; it must not merely say that the function achieves a goal. The entry key is the exact program_id. Source is saved as real Python but file paths and validation fields are not part of the list.

Use tools.get_source(program_id) to inspect an implementation. Reuse it through program_id with code='', supplying current parameters after checking preconditions. To combine source with new logic in one program, keep one top-level named function and place copied helper functions inside it. Private/imported implementation names shown by source lookup are not additional public APIs.

Debugger may develop, test and publish a function with description, experience and applicability. Published Actor code removes debugging-only pauses; reuse the exact published version, not an earlier diagnostic or unexecuted rehearsal. Reusable programs are saved for later layouts of the same task. Ordinary candidate/failed programs remain in the execution archive rather than automatically becoming reusable skills.

Maintain the original physical objective when repairing code. Set revision_of to the failed program and give an evidence-supported change_reason. A new subgoal uses a new function instead of lowering the old expected result. A branch-supported function still requires observation after execution in main.

### 5.3 skills: text experience for this task

```python
workspace.add_skill(text, evidence_ids=None, kind='lesson')
```

Actor and Debugger may save useful lessons, observed failure patterns and locally successful methods. kind is 'lesson', 'failure' or 'local_success'. Describe the observation, useful change, numerical lesson when supported, and conditions where it applies. Avoid restating every action or treating an untested explanation as established. Do not store live object positions in skills; objects holds current coordinates.

The framework loads only experience for this task and retains updates for future layouts. These lessons are evidence from earlier attempts, not guarantees in a different scene. At completion Actor can submit experience with complete; the framework archives whole-task success experience only after the native environment actually reports success. A completion claim or successful sandbox alone does not certify whole-task success. Detailed images, receipts and execution history remain separately archived.

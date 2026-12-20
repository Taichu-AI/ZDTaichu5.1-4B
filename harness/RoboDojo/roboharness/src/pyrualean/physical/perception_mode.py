"""Process-local Physical perception protocol; independent coding never imports this."""
import os


def depth_mode():
    mode = os.environ.get('ROBOHARNESS_PHYSICAL_DEPTH_MODE', 'geometry').strip().lower()
    if mode not in ('geometry', 'da3_only'):
        raise ValueError('ROBOHARNESS_PHYSICAL_DEPTH_MODE must be geometry or da3_only')
    return mode


DA3_API = '''**Localization in this campaign: DA3-only**

`tools.get_3d(text_prompt, camera='cam_head', min_score=0.2, *, pixel_rc=None)`
is routed to `tools.get_3d_da` in this campaign. BOTH return a dictionary, never
ObjectSight. Read `result['valid']`, `result['xyz']`, `result['point_type']`,
`result['metric_scale_valid']`, `result['reason']`; do not use attribute access.
There are no center_xyz, top_z, height_m, length_m, width_m, grasp_yaw or views
object-geometry fields. Do not assume their values or copy old geometry examples.

Default xyz is a coordinate-wise median of visible segmented world points in
meters, not a volume center or guaranteed contact point. For a particular visible
surface point prefer the direct back_project_da pixel interface below. Optional
`get_3d(..., pixel_rc=[row,col])` instead retains text-mask gating: its pixel must
lie inside that text target's RGB mask. This gate can select the wrong instance.
When multiple objects look similar or text may be ambiguous, PREFER selecting the intended absolute
(row,col) yourself in current RGB, then call
`tools.back_project_da(row, col, camera='cam_head')`. This directly maps that pixel
using DA3 + K/E: no text, no SAM, no geometry fallback. Pixels use the actual
current camera resolution (normally 480x640), NOT normalized 0–1000 coordinates.
Avoid boundaries, occluders and background unless that surface is intended. It returns a dictionary
(valid, xyz, depth_m, pixel_rc, camera, step, point_type, source,
segmentation_used=False, metric_scale_valid, scale_basis, reason).
`tools.back_project` is disabled in this mode: use back_project_da for a direct
pixel query, or get_3d with pixel_rc only when text-mask gating is intended.
No fallback to native geometric localization occurs when DA3 fails. Change view,
revise the RGB selector, or report uncertainty rather than inventing depth.

`tools.segment(text_prompt, camera='cam_head', min_score=0.2)` still returns the
RGB Segment object (found, centroid, area_px, score, box, camera), without 3D.
`tools.segment_points` can select visible target pixels. Inspect masks/identity in
RGB: text-SAM can select the wrong instance. DA3 uses synchronized three-camera
RGB + known K/metric camera poses only, never simulator depth or object truth.
This is joint current three-view inference, not a temporal video history.

```python
# Choose this absolute pixel from current RGB; no segmentation is required.
measurement = tools.back_project_da(240, 320, camera='cam_head')
if measurement['valid'] and measurement['xyz'] is not None:
    print(measurement['xyz'], measurement['point_type'])
else:
    print(measurement['reason'])
```
'''

DA3_GUIDANCE = '''### 3.2 DA3-only measurement guidance

Metric scale is supported by known nondegenerate camera baselines, not a guarantee
of accuracy. Results may fail on tiny objects, boundaries, holes and occlusion.
Do not turn a visible-surface median into a hidden volume center, full object size,
wall thickness or hole clearance. When deciding a grasp/contact height, query a
particular visible RGB pixel with `back_project_da(row,col,camera)` and verify the
intended surface in RGB. For multiple similar objects or ambiguous text, prefer
this self-selected absolute pixel path; it bypasses SAM entirely. Coordinates
come from the current camera's actual image dimensions, never normalized 0–1000.
Text-gated get_3d/get_3d_da remain optional, and may select the wrong instance.
Depth at boundaries, occluders and background can still be wrong. Use
multiple visible points if needed; they remain estimates, not task success or a
contact certificate. Images/calibration are paired at the current recorded step.
After motion request fresh measurements; stale capture or degenerate poses reject.
'''


def mode_api(api):
    """Replace incompatible geometry knowledge rather than append conflicting advice."""
    # Explicit tool names select their own backend. Both contracts can now be
    # documented together without changing legacy saved-program routing.
    if 'tools.get_3d_depth(' in api and 'tools.get_3d_multiview(' in api:
        depth_mode()  # Still reject invalid process configuration.
        return api
    if depth_mode() != 'da3_only':
        return api
    start = api.index('**Localization, segmentation and back-projection**')
    end = api.index('**Images, robot state and calibration**', start)
    api = api[:start] + DA3_API + '\n\n' + api[end:]
    start = api.index('### 3.2 RGB geometric-measurement guidance')
    end = api.index('## 4. robot:', start)
    api = api[:start] + DA3_GUIDANCE + '\n\n' + api[end:]
    if '## Calibrated learned visible-surface positions' in api:
        api = api.split('## Calibrated learned visible-surface positions', 1)[0]
    api = api.replace("get_3d.center_xyz uses reference='object_center'; a back_project pixel is 'surface_point', not automatically an object center or grasp point.", "DA3 get_3d pixel results use reference='surface_point'; a default visible-surface median is a constructed summary, not object_center, contact_point or a guaranteed grasp point.")
    return api

"""RGB/proprioceptive tools reused from code mode; no privileged simulator state.

These wrappers deliberately preserve the original result types and uncertainty.
A localization is not a grasp certificate or a persistent object tracker.
"""


class PerceptionTools:
    """Task-independent measurements; object-level conclusions live in the workspace."""

    def __init__(self, robot):
        from .tracking import CoTrackerBackend

        from .perception_mode import depth_mode
        self._depth_mode = depth_mode()
        self._robot = robot
        self._tracker = CoTrackerBackend()
        from .depth import DA3Backend
        self._depth = DA3Backend()

    def catalog(self):
        """List implemented tools and their limitations. No implicit model download."""
        catalog = {
            "measure_region": {"backend": "seed-connected RGB color boundary", "limitations": "local visible surface only; identity/completeness unknown"},
            "compute_relation": {"backend": "explicit point/plane/axis geometry"},
            "align_references": {"backend": "translation hypothesis with source/TCP offset"},
            "project_ray_to_plane": {"backend": "explicit geometry, not depth"},
            "transform_point": {"backend": "explicit calibrated rigid transform"},
            "inspect_crop": {"backend": "original RGB crop, no new view"},
            "get_3d_da": self._depth.availability(),
            "back_project_da": dict(self._depth.availability(), segmentation_used=False, result_type="dict", limitations="absolute RGB pixel to DA3 visible surface; no SAM, identity/size/contact guarantee or geometry fallback"),
            "get_3d": {
                "backend": "existing SAM3 + multi-view RGB geometry",
                "limitations": "estimated geometry; one-view height is ambiguous; not tracking",
            },
            "segment": {
                "backend": "existing SAM3 service",
                "limitations": "text match is not guaranteed object identity",
            },
            "back_project": {
                "backend": "existing RGB surface projection",
                "limitations": "estimated surface; no depth sensor or simulator object truth",
            },
            "image": {"backend": "existing RGB cameras"},
            "camera_meta": {
                "backend": "known RGB camera calibration + recorded robot proprioception",
                "limitations": "K, image shape and Isaac camera-to-world (-Z forward, +Y up); wrist pose follows requested step; no depth/object truth",
            },
            "show": {"backend": "existing RGB display"},
            "state": {"backend": "existing robot proprioception"},
            "track": self._tracker.availability(),
            "keypoints": {"backend": "Shi-Tomasi inside an optional mask"},
            "segment_points": {"backend": "SAM3 mask + Shi-Tomasi"},
            "relative_motion": {"backend": "paired 2D displacement comparison"},
        }
        if self._depth_mode == 'da3_only':
            catalog['get_3d'] = dict(self._depth.availability(), mode='da3_only', result_type='dict',
                                     limitations='DA3 visible surface only; no ObjectSight/height/size fields; no geometric fallback')
            catalog['back_project'] = dict(backend='disabled in DA3-only campaign',
                                           limitations='use back_project_da(row,col,camera); no SAM or geometric fallback')
        # Advertise explicit backends; legacy names remain callable for saved code.
        for name in ('get_3d', 'get_3d_da', 'back_project', 'back_project_da'):
            catalog.pop(name, None)
        catalog.update(
            estimate_depth=dict(self._depth.availability(), category='basic_measurement',
                                result_type='dict', limitations='axial depth array in metres; estimated visible surfaces, not simulator depth'),
            estimate_size=dict(category='basic_measurement', backend='SAM3 + calibrated multi-view shape/height estimation',
                               limitations='footprint rectangle and height above support table; unsuitable support assumptions can bias size'),
            get_3d_depth=dict(self._depth.availability(), category='localization_and_projection', result_type='dict',
                              limitations='visible-surface median or text-gated pixel; no full size or grasp guarantee'),
            get_3d_multiview=dict(category='localization_and_projection', backend='SAM3 + calibrated multi-view geometry',
                                  result_type='ObjectSight', limitations='footprint/half-height center; shape/support assumptions, not stereo disparity'),
            back_project_depth=dict(self._depth.availability(), category='localization_and_projection', result_type='dict', segmentation_used=False,
                                    limitations='absolute RGB pixel to estimated surface; no SAM or geometric fallback'),
            back_project_multiview=dict(category='localization_and_projection', backend='calibrated RGB geometry/table model',
                                        result_type='SeenPoint', limitations='estimated shape intersection; table fallback and thin suspended-part errors'))
        categories = {
            'image': 'images_and_calibration', 'show': 'images_and_calibration',
            'camera_meta': 'images_and_calibration', 'state': 'images_and_calibration',
            'inspect_crop': 'images_and_calibration', 'segment': 'basic_measurement',
            'measure_region': 'tracking_and_geometry', 'keypoints': 'tracking_and_geometry',
            'segment_points': 'tracking_and_geometry', 'track': 'tracking_and_geometry',
            'relative_motion': 'tracking_and_geometry', 'compute_relation': 'tracking_and_geometry',
            'align_references': 'tracking_and_geometry', 'project_ray_to_plane': 'tracking_and_geometry',
            'transform_point': 'tracking_and_geometry',
        }
        for name, category in categories.items():
            if name in catalog:
                catalog[name]['category'] = category
        return catalog

    def estimate_depth(self, camera='cam_head'):
        """Return current DA3 axial depth_m[H,W] in metres, with K/C2W and validity.

        Uses synchronized three-camera RGB and metric calibration, without SAM or
        simulator depth. This does not display an image. Check valid/valid_mask;
        negative, nonfinite or unobserved values are not usable measurements.
        """
        from .depth import query_depth
        return query_depth(self, camera)

    def estimate_size(self, text_prompt, camera='cam_head', min_score=0.2):
        """Estimate length_m/width_m of the footprint and height_m above the table.

        Reuses calibrated RGB shape fitting, not DA3 or privileged object data.
        Returns a dict; valid requires all three finite nonnegative dimensions.
        Read found, views and reason. A table-support assumption is unreliable
        for held, suspended, stacked or partially hidden objects. top_z and
        grasp_yaw are geometric estimates, not contact/grasp certificates.
        """
        import math
        sight = self._robot.locate(text_prompt, camera=camera, min_score=min_score)
        fields = ('length_m', 'width_m', 'height_m', 'top_z', 'long_axis_deg', 'grasp_yaw', 'views')
        result = {name: getattr(sight, name, None) for name in fields}
        valid = bool(sight.found) and all(isinstance(result[name], (int, float)) and
                    math.isfinite(result[name]) and result[name] >= 0
                    for name in ('length_m', 'width_m', 'height_m'))
        return dict(result, found=bool(sight.found), valid=valid, camera=camera,
                    step=self.state().step, source='rgb_multiview_shape_geometry',
                    size_type='footprint_rectangle_and_height_above_table',
                    reason=getattr(sight, 'note', None) or (None if valid else 'size estimate unavailable'))

    def get_3d_depth(self, text_prompt, camera='cam_head', min_score=0.2, *, pixel_rc=None):
        """Text-selected SAM3 + DA3 visible surface in world metres; returns a dict.

        Default xyz is the coordinate-wise visible-surface median, not a volume
        center. pixel_rc requests a specific surface pixel inside the text mask.
        Check valid, xyz, point_type and reason. No geometric fallback or size.
        """
        return self.get_3d_da(text_prompt, camera=camera, min_score=min_score, pixel_rc=pixel_rc)

    def get_3d_multiview(self, text_prompt, camera='cam_head', min_score=0.2):
        """Return ObjectSight from calibrated RGB silhouettes and shape fitting.

        Read found, center_xyz, views and note. center_xyz is the footprint
        rectangle center at half-height above the table, not a visible surface
        point or grasp point. This is not stereo-disparity estimation. Selecting
        this explicit method never depends on the legacy default depth mode.
        """
        return self._robot.locate(text_prompt, camera=camera, min_score=min_score)

    def back_project_depth(self, row, col, camera='cam_head'):
        """Absolute RGB pixel to DA3 world xyz dict, without SAM or geometry fallback.

        Check valid, xyz and point_type='visible_surface_pixel'. Uses the current
        camera resolution, not normalized 0-1000 coordinates; no object identity,
        full size or contact guarantee. Does not display images or move the robot.
        """
        return self.back_project_da(row, col, camera=camera)

    def back_project_multiview(self, row, col, camera='cam_head'):
        """Return SeenPoint from pixel ray / estimated RGB shape intersection.

        Read xyz, depth_m and surface ('object' or 'table'). Table fallback is
        possible and thin suspended parts are unreliable. Explicit selection
        bypasses legacy default-mode routing, not the geometric assumptions.
        """
        return self._robot.back_project(row, col, camera=camera)

    def measure_region(self, image, seed_rc, *, color_tolerance=0.08):
        """Measure a local visible RGB region, without motion or object claims.

        Use executor.measure over captured images to archive actual source epoch
        and your selector program. Unknown suggests revising measurement/view,
        not finishing the task. A valid region is not a complete-object pose.
        """
        from .regions import measure_region

        return measure_region(image, seed_rc, color_tolerance=color_tolerance)

    def get_3d(self, text_prompt, camera="cam_head", min_score=0.2, *, pixel_rc=None):
        """Estimate object geometry; default ObjectSight.center_xyz is a footprint/height
        center, not a visible surface point. With integer pixel_rc=[row,col], return
        a dictionary with xyz at that target's visible pixel using RGB geometry.
        Inspect found/valid, source and point_type; neither mode certifies a grasp.
        """
        if self._depth_mode == 'da3_only':
            return self.get_3d_da(text_prompt, camera=camera, min_score=min_score, pixel_rc=pixel_rc)
        if pixel_rc is None:
            return self._robot.locate(text_prompt, camera=camera, min_score=min_score)
        from .depth import query_surface
        return query_surface(self, text_prompt, camera, min_score, pixel_rc, da=False)

    def get_3d_da(self, text_prompt, camera="cam_head", min_score=0.2, *, pixel_rc=None):
        """RGB-only DA3 1.1 with synchronized three-camera K/metric Isaac C2W.
        Return dictionary xyz in world meters: visible_surface_median by default,
        visible_surface_pixel for pixel_rc=[row,col]. Never a volume center or
        complete object size. metric_scale_valid means valid calibrated baseline,
        not guaranteed accuracy. Missing model/degenerate cameras return valid=False.
        Current joint three-view inference is not a video Streaming history.
        """
        from .depth import query_surface
        return query_surface(self, text_prompt, camera, min_score, pixel_rc, da=True)

    def segment(self, text_prompt, camera="cam_head", min_score=0.2):
        """Text-prompted SAM3 segmentation, preserving the base Segment result."""
        return self._robot.segment(text_prompt, camera=camera, min_score=min_score)

    def back_project(self, row, col, camera="cam_head"):
        """Project row/col using the RGB adapter's estimated surface, not depth."""
        if self._depth_mode == 'da3_only':
            raise RuntimeError('back_project is disabled in DA3-only mode; use back_project_da(row,col,camera=...) without SAM')
        return self._robot.back_project(row, col, camera=camera)

    def back_project_da(self, row, col, camera="cam_head"):
        """Map an absolute integer RGB row/col directly through DA3 depth and K/E.
        No text prompt, SAM, GT or geometric fallback. Returns dict: valid, xyz
        (world meters), depth_m (axis meters), pixel_rc, point_type, source,
        camera, step, segmentation_used=False, metric_scale_valid and reason.
        Select the intended visible surface yourself in current RGB. A point is
        not an object center, full size, contact certificate or task success.
        Available in both default and DA3-only Physical modes.
        """
        from .depth import query_pixel
        return query_pixel(self, row, col, camera)

    def image(self, camera="cam_head", *, resolution="high", step=-1):
        """Read RGB at the requested step; no action or additional observation privilege."""
        return self._robot.image(camera, resolution=resolution, step=step)

    def show(self, camera="cam_head"):
        """Display the current camera image through the existing harness."""
        return self._robot.show(camera)

    def camera_meta(self, camera="cam_head", *, step=-1):
        """Read shape, intrinsic_matrix (K) and extrinsic_matrix at recorded step.

        extrinsic_matrix is Isaac camera-to-world: -Z forward, +Y up. Wrist
        poses use robot proprioception at step (-1 means current); head is fixed.
        Pair historical calibration with RGB from the same step. No depth or
        object pose is read, and calibration alone does not show task success.
        """
        return self._robot.camera_meta(camera, step=step)

    def state(self, step=-1):
        """Robot pose/opening at recorded step (-1=current); no object ground truth."""
        return self._robot.state() if step == -1 else self._robot.state(step)

    def keypoints(self, image, mask=None, max_points=32, min_distance=5):
        """Select textured points in row/column pixels; no learned object identity."""
        from .tracking import select_points

        return select_points(image, mask, max_points, min_distance)

    def segment_points(self, text_prompt, camera="cam_head", min_score=0.2, max_points=32):
        """Select points inside a current SAM3 mask. Report step for capture alignment.

        Unlike a bounding-box crop this uses the foreground mask. SAM3 can still
        select the wrong instance; inspect the RGB. Does not move the robot.
        """
        import numpy as np

        if camera not in self._robot.CAMERAS or not str(text_prompt).strip():
            raise ValueError("provide a supported camera and nonempty prompt")
        step = self.state().step
        result = self._robot._readonly(
            "segment",
            {
                "text_prompt": str(text_prompt),
                "camera": camera,
                "min_score": float(min_score),
                "include_mask": True,
            },
        )
        if not result.get("found"):
            return {
                "valid": False,
                "points_rc": [],
                "reason": "object not segmented",
                "camera": camera,
                "step": step,
            }
        shape = tuple(result["mask_shape"])
        mask = np.zeros(int(np.prod(shape)), dtype=bool)
        for start, end in result["mask_runs"]:
            mask[start:end] = True
        selected = self.keypoints(self.image(camera, step=step), mask.reshape(shape), max_points)
        return {
            **selected,
            "camera": camera,
            "step": step,
            "text_prompt": str(text_prompt),
            "segmentation_score": result.get("score"),
        }

    def track(self, frames, points_rc):
        """CoTracker3 on 2..32 same-camera uint8 RGB frames; points visible in frame 0.

        Returns JSON tracks_rc[T,N,2], visible/usable[T,N], usable_fraction and
        model provenance. No implicit robot action or ground-truth access.
        """
        return self._tracker.track(frames, points_rc)

    def relative_motion(self, tracks, object_indices, reference_indices, min_points=3):
        """Compare object/reference point displacements in pixels, not grasp success."""
        from .tracking import relative_motion

        return relative_motion(tracks, object_indices, reference_indices, min_points)

    def compute_relation(self, a, b, plane_normal=None, axis_a=None, axis_b=None):
        """Distances/angles of supplied same-frame estimates; no new sensor evidence."""
        from .geometry import relation

        return relation(a, b, plane_normal, axis_a, axis_b)

    def align_references(self, source, target, tcp, offset=(0, 0, 0), axes=("x", "y", "z")):
        """World-frame translation hypothesis; assumes unchanged source/TCP pose."""
        from .geometry import align_reference

        return align_reference(source, target, tcp, offset, axes)

    def project_ray_to_plane(self, origin, direction, plane_point, plane_normal):
        """Explicit ray-plane intersection, not measured depth."""
        from .geometry import ray_plane

        return ray_plane(origin, direction, plane_point, plane_normal)

    def transform_point(self, point, destination_from_source):
        """Rigid frame conversion using a caller-supplied calibrated transform."""
        from .geometry import transform_point

        return transform_point(point, destination_from_source)

    def inspect_crop(self, camera, box_rc, scale=2, step=-1):
        """Crop/resize existing RGB. box_rc=(top,left,bottom,right); no new viewpoint."""
        import numpy as np
        from PIL import Image

        frame = self.image(camera, step=step)
        box = np.asarray(box_rc, dtype=float)
        if (
            box.shape != (4,)
            or not np.isfinite(box).all()
            or not np.equal(box, np.floor(box)).all()
        ):
            raise ValueError("box_rc requires four integer pixel coordinates")
        top, left, bottom, right = box.astype(int)
        if not (0 <= top < bottom <= frame.shape[0] and 0 <= left < right <= frame.shape[1]):
            raise ValueError("crop outside image")
        if not isinstance(scale, int) or not 1 <= scale <= 4:
            raise ValueError("scale must be integer 1..4")
        return np.array(
            Image.fromarray(frame[top:bottom, left:right]).resize(
                ((right - left) * scale, (bottom - top) * scale)
            )
        )

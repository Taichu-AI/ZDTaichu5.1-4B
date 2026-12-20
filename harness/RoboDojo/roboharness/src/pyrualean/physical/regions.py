"""Local RGB surface evidence, never complete-object identity or physical success.

Adapted from HexaFuture/HexaShell library/rgb_point/silhouette.py,
commit d1a2a24dc4c528a652b359fd689398530ef941d8 (Apache-2.0).
Modified: explicit row/column inputs, structured unknowns, retained quality and
assumptions, no plane reconstruction. See licenses/HexaShell-Apache-2.0.txt.
"""

import cv2
import numpy as np


def measure_region(image, seed_rc, *, color_tolerance=0.08):
    """Extract a seed-connected local color surface from uint8 RGB.

    A usable boundary can be a gripper-occluded fragment. It does not establish
    persistent identity, completeness, depth, pose, attachment, or task progress.
    """
    result = {
        'valid': False, 'status': 'unknown', 'reason': None,
        'measurement_scope': 'visible_local_color_region_2d',
        'assumptions': {'object_identity': 'unknown', 'whole_object_visible': 'unknown',
                        'same_surface_across_frames': 'unknown', 'horizontal_plane': 'unknown'},
        'quality_calibrated': False, 'contour_rc': [],
    }
    image = np.asarray(image)
    seed = np.asarray(seed_rc, dtype=float)
    if (image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8
            or min(image.shape[:2]) < 3):
        result.update(reason='requires_uint8_RGB_image', next_check='Use the original captured RGB array.')
        return result
    if (seed.shape != (2,) or not np.isfinite(seed).all()
            or not np.isfinite(color_tolerance) or not 0 < color_tolerance < 1):
        result.update(reason='invalid_seed_or_tolerance', next_check='Provide finite row/column and tolerance in (0,1).')
        return result
    r, c = np.rint(seed).astype(int)
    if not (1 <= r < image.shape[0]-1 and 1 <= c < image.shape[1]-1):
        result.update(reason='seed_at_or_outside_image_border', next_check='Choose a visible interior pixel; do not infer hidden edges.')
        return result
    rgb = image.astype(float)/255
    color = np.median(rgb[r-1:r+2, c-1:c+2], axis=(0, 1))
    mask = (np.max(abs(rgb-color), axis=2) < color_tolerance).astype('uint8')
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    label = labels[r, c]
    result.update(seed_rc=[int(r), int(c)], color_tolerance=float(color_tolerance))
    if label == 0:
        result.update(reason='seed_not_in_local_color_component', next_check='Inspect local color variation and revise the measurement selector.')
        return result
    x, y, w, h, area = map(int, stats[label])
    result.update(area_px=area, bbox_rc=[y, x, y+h-1, x+w-1])
    if x == 0 or y == 0 or x+w >= image.shape[1] or y+h >= image.shape[0]:
        result.update(reason='component_touches_image_border', next_check='Inspect for merged background or obtain a view showing the boundary.')
        return result
    if area < 25 or min(w, h) < 4:
        result.update(reason='insufficient_visible_region', next_check='Inspect another visible surface or view; do not treat absence as no motion.')
        return result
    component = (labels == label).astype('uint8')
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)[:, 0]
    discrepancy = float(abs(cv2.contourArea(contour)-area))
    result['boundary_area_discrepancy_px'] = discrepancy
    if discrepancy > max(12, .2*area):
        result.update(reason='fragmented_or_holed_region', next_check='Inspect occlusion or color fragmentation; revise selector or view.')
        return result
    contour = contour[::max(1, int(np.ceil(len(contour)/160)))]
    rr, cc = np.where(component)
    result.update(valid=True, status='observed_local_region', reason=None,
                  contour_rc=contour[:, ::-1].astype(float).tolist(),
                  centroid_rc=[float(rr.mean()), float(cc.mean())],
                  next_check='Inspect boundary against RGB for occlusion or same-color merging before using it as object evidence.')
    return result

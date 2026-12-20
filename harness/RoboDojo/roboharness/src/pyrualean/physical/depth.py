"""Calibrated RGB-only DA3 inference in an isolated optional model process."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from .da3_permit import da3_gpu_permit


class DA3Backend:
    def __init__(self, config=None):
        path = config or os.environ.get('ROBOHARNESS_DA3_CONFIG', str(Path(__file__).resolve().parents[3]/'configs/physical-da3.local.json'))
        self.config = json.loads(Path(path).read_text()) if Path(path).is_file() else None
        if self.config is not None and os.environ.get('ROBOHARNESS_DA3_CUDA_VISIBLE_DEVICES') is not None:
            self.config = dict(self.config, cuda_visible_devices=os.environ['ROBOHARNESS_DA3_CUDA_VISIBLE_DEVICES'], device='cuda:0')
        self._verified = False
        self._cache = None
        self.request_timings = []

    def availability(self):
        return dict(backend='DA3 1.1 joint calibrated RGB inference', configured=self.config is not None,
                    limitations='optional isolated worker; visible surfaces only; metric camera baseline required; no implicit download')

    def predict(self, images, intrinsics, isaac_c2w):
        if self.config is None:
            raise RuntimeError('DA3 unavailable: set ROBOHARNESS_DA3_CONFIG to a local configuration')
        rgb = np.asarray(images, dtype=np.uint8)
        k = np.asarray(intrinsics, dtype=np.float64)
        c2w = np.asarray(isaac_c2w, dtype=np.float64)
        if rgb.ndim != 4 or rgb.shape[-1] != 3 or len(rgb) < 3:
            raise ValueError('DA3 requires at least three synchronized RGB views')
        if k.shape != (len(rgb), 3, 3) or c2w.shape != (len(rgb), 4, 4) or not np.isfinite(k).all() or not np.isfinite(c2w).all():
            raise ValueError('invalid camera calibration')
        if np.any(k[:,0,0] <= 0) or np.any(k[:,1,1] <= 0) or np.any(np.abs(np.linalg.det(k)) < 1e-8):
            raise ValueError('invalid camera intrinsics')
        if not np.allclose(c2w[:,3,:], [0,0,0,1]) or not np.allclose(c2w[:,:3,:3] @ c2w[:,:3,:3].transpose(0,2,1), np.eye(3), atol=1e-4):
            raise ValueError('invalid rigid camera transform')
        centers = c2w[:, :3, 3]
        singular = np.linalg.svd(centers - centers.mean(0), compute_uv=False)
        if singular[1] < 1e-4:
            raise ValueError('degenerate camera triangle: metric scale alignment rejected')
        key = hashlib.sha256(rgb.tobytes() + k.tobytes() + c2w.tobytes() + json.dumps(self.config, sort_keys=True).encode()).hexdigest()
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        cfg = self.config
        if not self._verified:
            for path, expected in ((Path(cfg['checkpoint']), cfg['checkpoint_sha256']),
                                   (Path(cfg['source'])/'src/depth_anything_3/api.py', cfg['api_sha256'])):
                digest = hashlib.sha256()
                with path.open('rb') as handle:
                    for block in iter(lambda: handle.read(8*1024*1024), b''):
                        digest.update(block)
                if digest.hexdigest() != expected:
                    raise RuntimeError('DA3 asset SHA256 mismatch: ' + str(path))
            self._verified = True
        with tempfile.TemporaryDirectory(prefix='roboharness-da3-') as directory:
            inp, out = Path(directory)/'rgb-calibration.npz', Path(directory)/'prediction.npz'
            np.savez(inp, images=rgb, intrinsics=k, isaac_c2w=c2w)
            worker=Path(cfg.get('worker_script',Path(__file__).with_name('depth_worker.py')))
            if cfg.get('worker_script'):
                if hashlib.sha256(worker.read_bytes()).hexdigest()!=cfg.get('worker_sha256'):
                    raise RuntimeError('local DA3 worker source SHA256 mismatch')
            command = [cfg['python'], str(worker), '--config', json.dumps(cfg), '--input', str(inp), '--output', str(out)]
            environment = os.environ.copy()
            if cfg.get('cuda_visible_devices') is not None:
                environment['CUDA_VISIBLE_DEVICES'] = str(cfg['cuda_visible_devices'])
            if cfg.get('isolated_worker_imports'):
                environment['PYTHONPATH']=''
            with da3_gpu_permit(cfg) as permit:
                started=time.monotonic()
                result = subprocess.run(command, capture_output=True, text=True, env=environment,
                    cwd=str(worker.parent) if cfg.get('isolated_worker_imports') else None,
                    timeout=cfg.get('timeout_s', 300), pass_fds=permit.pass_fds)
                self.request_timings.append(dict(elapsed_s=time.monotonic()-started,returncode=result.returncode,
                    gpu_wait_s=permit.waited_s,gpu_uuid=permit.gpu_uuid,
                    worker=str(worker),isolated_imports=bool(cfg.get('isolated_worker_imports'))))
            if result.returncode:
                raise RuntimeError('DA3 inference failed: ' + result.stderr[-4000:])
            with np.load(out, allow_pickle=False) as data:
                depth = data['depth'].copy()
        if depth.shape != rgb.shape[:3]:
            raise RuntimeError('DA3 returned incompatible depth shape')
        self._cache = key, depth
        return depth


def surface_point(depth, rc, k, isaac_c2w):
    """Axis depth in meters → world point; Isaac -Z/+Y to OpenCV +Z/-Y."""
    row, col = map(int, rc)
    z = float(depth[row, col])
    if not np.isfinite(z) or z <= 0:
        return None
    ray = np.linalg.solve(np.asarray(k, float), [col, row, 1.])
    cv = np.asarray(isaac_c2w, float) @ np.diag([1., -1., -1., 1.])
    return (cv[:3, :3] @ (ray * z) + cv[:3, 3]).tolist()


def query_depth(tools, camera):
    """Expose calibrated current depth as data; do not segment, display or act."""
    cameras = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
    if camera not in cameras:
        raise ValueError('unsupported camera')
    step = tools.state().step
    answer = dict(valid=False, depth_m=None, valid_mask=None, camera=camera,
                  step=step, source='da3_1.1_calibrated_rgb', metric_scale_valid=False,
                  depth_type='optical_axis_metres', reason=None)
    images = [tools.image(c, step=step) for c in cameras]
    meta = [tools.camera_meta(c, step=step) for c in cameras]
    if tools.state().step != step:
        return dict(answer, reason='observation changed during capture')
    try:
        depths = tools._depth.predict(images, [m['intrinsic_matrix'] for m in meta],
                                      [m['extrinsic_matrix'] for m in meta])
    except (RuntimeError, ValueError, OSError, KeyError, subprocess.TimeoutExpired) as exc:
        return dict(answer, reason=str(exc))
    if tools.state().step != step:
        return dict(answer, reason='observation changed during measurement')
    index = cameras.index(camera)
    depth = np.asarray(depths[index], dtype=float).copy()
    if depth.shape != np.asarray(images[index]).shape[:2]:
        return dict(answer, reason='incompatible depth shape')
    valid_mask = np.isfinite(depth) & (depth > 0)
    depth[~valid_mask] = np.nan
    valid = bool(valid_mask.any())
    return dict(answer, valid=valid, depth_m=depth, valid_mask=valid_mask,
                valid_fraction=float(valid_mask.mean()), shape=list(depth.shape),
                intrinsic_matrix=meta[index]['intrinsic_matrix'],
                extrinsic_matrix=meta[index]['extrinsic_matrix'],
                metric_scale_valid=valid,
                reason=None if valid else 'no valid predicted depth')


def query_surface(tools, text_prompt, camera, min_score, pixel_rc, *, da):
    """Shared RGB segmentation gate; never accesses simulator depth or object state."""
    step = tools.state().step
    result = tools._robot._readonly('segment', dict(text_prompt=str(text_prompt), camera=camera,
                                                  min_score=float(min_score), include_mask=True))
    answer = dict(found=False, valid=False, xyz=None, depth_m=None, camera=camera, step=step,
                  point_type='visible_surface_pixel' if pixel_rc is not None else 'visible_surface_median',
                  source='da3_1.1_calibrated_rgb' if da else 'rgb_geometry_back_project',
                  metric_scale_valid=False, reason=None)
    if not result.get('found'):
        return dict(answer, reason='object not segmented')
    shape = tuple(result['mask_shape'])
    mask = np.zeros(int(np.prod(shape)), bool)
    for start, end in result['mask_runs']:
        mask[start:end] = True
    mask = mask.reshape(shape)
    answer.update(found=True, segmentation_score=result.get('score'))
    if pixel_rc is not None:
        rc = np.asarray(pixel_rc)
        if rc.shape != (2,) or not np.isfinite(rc).all() or not np.equal(rc, np.floor(rc)).all():
            raise ValueError('pixel_rc must contain integer [row, col]')
        row, col = map(int, rc)
        if not (0 <= row < shape[0] and 0 <= col < shape[1]) or not mask[row, col]:
            return dict(answer, reason='pixel outside segmented target')
    if da:
        cameras = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
        if camera not in cameras:
            raise ValueError('unsupported camera')
        images = [tools.image(c, step=step) for c in cameras]
        meta = [tools.camera_meta(c, step=step) for c in cameras]
        k = [m['intrinsic_matrix'] for m in meta]
        ext = [m['extrinsic_matrix'] for m in meta]
        if tools.state().step != step:
            return dict(answer, reason='observation changed during capture')
        try:
            depths = tools._depth.predict(images, k, ext)
        except (RuntimeError, ValueError, OSError, KeyError, subprocess.TimeoutExpired) as exc:
            return dict(answer, reason=str(exc))
        index = cameras.index(camera)
        depth = depths[index]
        valid = mask & np.isfinite(depth) & (depth > 0)
        answer['valid_fraction'] = float(valid.sum()/max(1,mask.sum()))
        if pixel_rc is None:
            rows, cols = np.nonzero(valid)
            if not len(rows):
                return dict(answer, reason='no valid depth in mask')
            # Median of visible world points, not a full-object bounding-box center.
            z = depth[rows, cols]
            rays = np.linalg.solve(np.asarray(k[index]), np.stack([cols,rows,np.ones(len(rows))]))
            cv = np.asarray(ext[index]) @ np.diag([1.,-1.,-1.,1.])
            points = (cv[:3,:3] @ (rays*z)).T + cv[:3,3]
            xyz, depth_m = np.median(points,axis=0).tolist(), None
        else:
            xyz = surface_point(depth, (row,col), k[index], ext[index])
            depth_m = float(depth[row,col]) if xyz is not None else None
    else:
        point = tools._robot.back_project(row,col,camera=camera)
        xyz, depth_m = point.xyz, point.depth_m
        answer['surface'] = point.surface
    if tools.state().step != step:
        return dict(answer, reason='observation changed during measurement')
    return dict(answer, valid=xyz is not None, xyz=xyz, depth_m=depth_m,
                metric_scale_valid=xyz is not None,
                scale_basis='known metric camera calibration; estimated depth remains uncertain' if da else 'calibrated RGB geometry/table model',
                reason=None if xyz is not None else 'invalid predicted depth')


def query_pixel(tools, row, col, camera):
    """Project an explicitly selected absolute RGB pixel; no segmentation or geometry."""
    cameras = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
    if camera not in cameras:
        raise ValueError('unsupported camera')
    rc = np.asarray([row, col])
    if not np.issubdtype(rc.dtype, np.number) or not np.isfinite(rc).all() or not np.equal(rc, np.floor(rc)).all():
        raise ValueError('row and col must be integer absolute image pixels')
    row, col = map(int, rc)
    step = tools.state().step
    answer = dict(valid=False, xyz=None, depth_m=None, pixel_rc=[row, col],
                  camera=camera, step=step, point_type='visible_surface_pixel',
                  source='da3_1.1_calibrated_rgb', segmentation_used=False,
                  metric_scale_valid=False, reason=None)
    images = [tools.image(c, step=step) for c in cameras]
    index = cameras.index(camera)
    h, w = np.asarray(images[index]).shape[:2]
    if not (0 <= row < h and 0 <= col < w):
        return dict(answer, reason=f'pixel outside image: rows 0..{h-1}, cols 0..{w-1}')
    meta = [tools.camera_meta(c, step=step) for c in cameras]
    k = [m['intrinsic_matrix'] for m in meta]
    ext = [m['extrinsic_matrix'] for m in meta]
    if tools.state().step != step:
        return dict(answer, reason='observation changed during capture')
    try:
        depths = tools._depth.predict(images, k, ext)
    except (RuntimeError, ValueError, OSError, KeyError, subprocess.TimeoutExpired) as exc:
        return dict(answer, reason=str(exc))
    if tools.state().step != step:
        return dict(answer, reason='observation changed during measurement')
    xyz = surface_point(depths[index], (row, col), k[index], ext[index])
    if xyz is None:
        return dict(answer, reason='invalid predicted depth')
    return dict(answer, valid=True, xyz=xyz, depth_m=float(depths[index, row, col]),
                metric_scale_valid=True,
                scale_basis='known metric camera calibration; estimated depth remains uncertain')

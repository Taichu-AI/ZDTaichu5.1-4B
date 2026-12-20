"""A directory RoboDojo's evaluation client can run from, with depth switched on.

What an observation holds is the client's configuration: ``env_cfg/<env_cfg_type>.yml`` sends
three colour images and the robot's state, and a depth image and each camera's matrices where
``observation.vision`` switches them on (with the ``distance_to_image_plane`` capture of the
camera file).  RoboDojo ships with them off.  The host of robot ``robodojo_xpl``
(:mod:`.xpolicylab_robodojo`), which reads depth, starts the client it launches from a root
of its own: RoboDojo's code and configuration copied (a few megabytes), those switches on in
the copy, ``Assets`` linked.  Nothing in the RoboDojo checkout is edited.

The XPolicyLab adapter (``integrations/xpolicylab/PyRUA_Lean``) does not use this module: under
RoboDojo's own entry point the client runs from the checkout, as it is configured.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

#: What the evaluation client imports and reads from RoboDojo's tree.
SOURCE_PARTS = ("env", "src", "task", "utils", "scripts", "env_cfg")
#: The cameras depth is rendered for, and the capture group they share.
DEPTH_CAPTURES = ("common", "cam_head", "cam_left_wrist", "cam_right_wrist")
_SKIP = shutil.ignore_patterns("__pycache__", "*.pyc")


def _copy_source_tree(source: Path, target: Path) -> None:
    """Copy small source trees concurrently on the shared filesystem; wait for every file.

    Asset directories are linked separately and never passed to this function.
    A failed copy propagates rather than booting from a partially prepared tree.
    """
    from concurrent.futures import ThreadPoolExecutor
    futures = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        def enqueue(src, dst):
            futures.append(pool.submit(shutil.copy2, src, dst))
            return dst
        shutil.copytree(source, target, ignore=_SKIP, copy_function=enqueue)
        for future in futures:
            future.result()


def copy_source_tree(source: Path, target: Path) -> None:
    from .source_cache import copy
    copy(source, target, _copy_source_tree)


def with_depth(env_cfg: Path, env_cfg_type: str) -> None:
    """Switch the depth image and the camera matrices on in a copy of ``env_cfg``."""

    import yaml

    top = env_cfg / f"{env_cfg_type}.yml"
    cfg = yaml.safe_load(top.read_text(encoding="utf-8"))
    vision = cfg.setdefault("observation", {}).setdefault("vision", {})
    vision.update(depth=True, intrinsic_matrix=True, extrinsic_matrix=True)
    top.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    camera_file = env_cfg / "camera" / f"{cfg['config']['camera']}.yml"
    camera = yaml.safe_load(camera_file.read_text(encoding="utf-8"))
    annotators = camera.setdefault("annotator", {})
    for name in DEPTH_CAPTURES:
        annotators.setdefault(name, {})["distance_to_image_plane_capture"] = {
            "type": "distance_to_image_plane",
            "device": "cpu",
        }
    camera_file.write_text(yaml.safe_dump(camera, sort_keys=False), encoding="utf-8")


def _assets(bench: Path) -> Path | None:
    """RoboDojo's ``Assets``: in the checkout, or where a packaged runtime is told to look."""

    for root in (bench, Path(os.environ.get("ROBODOJO_ASSETS_ROOT") or bench)):
        if (root / "Assets").is_dir():
            return (root / "Assets").resolve()
    return None


def _lay_out(
    root: Path,
    bench: Path,
    *,
    depth: bool = True,
    env_cfg_type: str = "arx_x5",
    xpolicylab: Path | None = None,
    policy_dir: Path | None = None,
    results: Path | None = None,
) -> Path:
    """Build ``root`` from the RoboDojo checkout ``bench`` and return it.

    ``xpolicylab`` is the XPolicyLab checkout (default ``bench/XPolicyLab``): its own code is
    copied, and of its policies only ``policy_dir`` (none when it is not given).  ``results``
    is where ``eval_result`` points (default: a directory of ``root``'s own).  Copies, not
    links: RoboDojo and XPolicyLab find ``env_cfg`` and ``Assets`` by ``..`` from their own
    files, which from behind a link is the checkout.
    """

    root, bench = Path(root), Path(bench).resolve()
    xpolicylab = Path(xpolicylab).resolve() if xpolicylab else bench / "XPolicyLab"
    policy_dir = Path(policy_dir).resolve() if policy_dir else None
    root.mkdir(parents=True, exist_ok=True)
    for part in SOURCE_PARTS:
        if not (root / part).exists():
            copy_source_tree(bench / part, root / part)
    if depth:
        with_depth(root / "env_cfg", env_cfg_type)
    assets = _assets(bench)
    if assets is not None and not (root / "Assets").exists():
        (root / "Assets").symlink_to(assets, target_is_directory=True)
    if results is not None and not (root / "eval_result").exists():
        Path(results).mkdir(parents=True, exist_ok=True)
        (root / "eval_result").symlink_to(Path(results).resolve(), target_is_directory=True)
    xpl = root / "XPolicyLab"
    xpl.mkdir(exist_ok=True)
    for entry in sorted(xpolicylab.iterdir()):
        if entry.name == "policy" or entry.name.startswith(".") or entry.name == "__pycache__":
            continue
        copy = xpl / entry.name
        if copy.exists():
            continue
        if entry.is_dir():
            copy_source_tree(entry, copy)
        else:
            shutil.copy2(entry, copy)
    policies = xpl / "policy"
    policies.mkdir(exist_ok=True)
    for entry in sorted((xpolicylab / "policy").iterdir()):
        if entry.is_file() and not (policies / entry.name).exists():  # __init__.py, lib.sh
            shutil.copy2(entry, policies / entry.name)
    if policy_dir is not None and not (policies / policy_dir.name).exists():
        copy_source_tree(policy_dir, policies / policy_dir.name)
    return root


def lay_out(root, bench, *, depth=True, env_cfg_type='arx_x5', xpolicylab=None,
            policy_dir=None, results=None):
    def builder(directory, output):
        return _lay_out(directory, bench, depth=depth, env_cfg_type=env_cfg_type,
                        xpolicylab=xpolicylab, policy_dir=policy_dir, results=output)
    if os.environ.get('ROBOHARNESS_NATIVE_LOCAL_ROOT'):
        from .local_bench import build
        return build(root, builder, results=results)
    return builder(root, results)


__all__ = ["DEPTH_CAPTURES", "SOURCE_PARTS", "lay_out", "with_depth"]

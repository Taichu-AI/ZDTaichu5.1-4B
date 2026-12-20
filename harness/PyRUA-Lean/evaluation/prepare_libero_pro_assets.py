"""Prepare a private LIBERO-PRO config directory with the four official repaired tasks."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def prepare(output: Path) -> Path:
    """Create a LIBERO_CONFIG_PATH directory combining installed liberopro assets and repairs."""

    spec = importlib.util.find_spec("liberopro")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("The LIBERO-PRO evaluation environment must contain liberopro.")
    installed = Path(spec.submodule_search_locations[0]).resolve() / "liberopro"
    replacements = Path(__file__).resolve().parent / "manifests" / "libero-pro-asset-repairs"
    config = {
        "benchmark_root": str(installed),
        "assets": str(installed / "assets"),
        "datasets": str(installed.parent / "datasets"),
        "bddl_files": str(output / "bddl_files"),
        "init_states": str(output / "init_files"),
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        staged = Path(staging)

        def link(source: Path, destination: Path) -> None:
            temporary = staged / "link"
            temporary.symlink_to(source)
            temporary.replace(destination)

        for kind in ("bddl_files", "init_files"):
            original = installed / kind
            overrides = replacements / kind
            updated = output / kind
            updated.mkdir(exist_ok=True)
            for suite in original.iterdir():
                if not suite.is_dir():
                    continue
                target = updated / suite.name
                patches = overrides / suite.name
                if not patches.is_dir():
                    link(suite, target)
                    continue
                target.mkdir(exist_ok=True)
                files = {path.name: path for path in suite.iterdir()}
                files.update((path.name, path) for path in patches.iterdir())
                for name, source in files.items():
                    link(source, target / name)
        config_file = staged / "config.yaml"
        config_file.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        config_file.replace(output / config_file.name)
    return output


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python prepare_libero_pro_assets.py <output_dir>")
    prepare(Path(sys.argv[1]).expanduser().resolve())

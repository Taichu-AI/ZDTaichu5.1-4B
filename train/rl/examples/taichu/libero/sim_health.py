"""Native camera and transport checks for persistent simulator workers."""

from pathlib import Path


class SimulatorHealth:
    def _start_health_checks(self, output_dir, camera):
        self._camera_dir = Path(output_dir) / camera
        self._next_frame = 0
        self._check_health()

    def _check_health(self, reply=None):
        # PyRUA can return a successful RPC even when a primitive caught a dead env_server.
        if self.env_daemon is not None:
            proc = getattr(self.env_daemon, "_proc", None)
            if proc is None or proc.poll() is not None:
                raise RuntimeError(f"{self._robot} env_server exited during episode")
        result = (reply or {}).get("result")
        if isinstance(result, dict):
            for call in result.get("primitive_calls") or ():
                if isinstance(call, dict) and call.get("ok") is False:
                    error = str(call.get("error"))
                    methods = (
                        "step",
                        "chunk_step",
                        "render_camera",
                        "raw_obs",
                        "reset",
                        "plan_arm_path",
                        "get_camera_meta",
                        "get_task_language",
                    )
                    if any(f"env.{op}: HTTP request failed" in error for op in methods):
                        raise RuntimeError(
                            f"{self._robot} simulator transport failure: {error[:300]}"
                        )

        # Only inspect native scene images, never model-generated plots or masks.
        from PIL import Image

        while True:
            frame = self._camera_dir / f"{self._next_frame:02d}.png"
            if not frame.is_file():
                return
            with Image.open(frame) as image:
                if image.convert("RGB").getbbox() is None:
                    raise RuntimeError(
                        f"{self._robot} black {self._camera_dir.stem} frame: {frame}"
                    )
            self._next_frame += 1

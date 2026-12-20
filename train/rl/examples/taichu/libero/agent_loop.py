"""Robot simulator admission and optional scoring after the native episode ends."""

import base64
import binascii
import json
import logging
import subprocess
from contextlib import suppress
from io import BufferedRWPair, BytesIO, RawIOBase

from PIL import Image
from pyrualean.integrations.verl import agent_loop as robot_agent_loop
from pyrualean.integrations.verl.agent_loop import RobotAgentLoop
from pyrualean.integrations.verl.session import EpisodeProcess, EpisodeUnavailable

from .simulator_admission import simulator_slots

logger = logging.getLogger(__name__)

# RADIO interpolates a square positional embedding before cropping to the actual grid.
# At 1280 channels this bounds the FP32 intermediate to 320 MiB per image.
_TAICHU_RADIO_MAX_PATCH_EDGE = 256
_MAX_TOOL_IMAGE_PIXELS = 4096**2


def _screen_tool_image_payloads(reply):
    """Reject unsafe tool images before PyRUA converts pixels to RGB."""
    images = reply["images"]
    kept, omitted = [], []
    for i, payload in enumerate(images):
        failure = {"index": i}
        try:
            with Image.open(BytesIO(base64.b64decode(payload, validate=True))) as image:
                width, height = image.size
                if width * height <= _MAX_TOOL_IMAGE_PIXELS:
                    image.verify()
                    kept.append(i)
                    continue
                failure.update(size=[width, height], reason="pixel limit exceeded")
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            failure["reason"] = "pixel limit exceeded"
        except (binascii.Error, OSError, SyntaxError, ValueError):
            failure["reason"] = "invalid image payload"
        omitted.append(failure)
    if omitted:
        result = reply["result"]
        labels = result.get("images")
        if isinstance(labels, list) and len(labels) == len(images):
            result["images"] = [labels[i] for i in kept]
        reply["images"] = [images[i] for i in kept]
        reply["result"] = {"omitted_tool_image_payloads": omitted, **result}
    return omitted


class BufferedEpisodeProcess(EpisodeProcess):
    """Buffer large replies and preserve episode failures when a killed worker cannot be reaped."""

    def _receive(self):
        if isinstance(self.stream, RawIOBase):
            self.stream = BufferedRWPair(self.stream, self.stream, 64 * 1024)
        self.stream.flush()
        return super()._receive()

    def call(self, operation, **parameters):
        terminal = getattr(self, "_memory_terminal_reply", None)
        if terminal is not None and operation == "result":
            return terminal["episode"]
        return super().call(operation, **parameters)

    def execute(self, name, arguments):
        from examples.taichu.libero.memory_guard import guarded_execute

        reply = guarded_execute(
            self,
            name,
            arguments,
            lambda: self.call("execute", name=name, arguments=arguments),
        )
        omitted = _screen_tool_image_payloads(reply)
        if omitted:
            logger.warning(
                "Robot tool image payloads omitted in %s: %s", self.output, omitted
            )
        return reply

    def _close(self, *, abort=False):
        abort = abort or getattr(self, "_memory_terminal_reply", None) is not None
        try:
            return super()._close(abort=abort)
        except subprocess.TimeoutExpired as error:
            # PyRUA has already signalled the process group and shut down the socket.
            # Its second wait can fail before it releases the local handles.
            logger.warning(
                "Simulator PID %s did not exit after SIGKILL; episode: %s",
                self.process.pid,
                self.output,
            )
            for handle in (self.stream, self.connection, self.log):
                if handle is not None:
                    with suppress(OSError):
                        handle.close()
            if self._directory is not None:
                with suppress(OSError):
                    self._directory.cleanup()
            with suppress(OSError):
                self._write_process_record()
            if not abort:
                raise EpisodeUnavailable(
                    f"Simulator did not exit after cleanup; inspect {self.output}"
                ) from error
            # The caller is already aborting. Leave the original episode error intact.


def _make_episode_process(config, *, output_root):
    if config.get("sim_pool_reuse"):
        from examples.taichu.libero.sim_pool import PooledEpisodeProcess

        return PooledEpisodeProcess(
            config,
            output_root=output_root,
            screen_images_fn=_screen_tool_image_payloads,
        )
    return BufferedEpisodeProcess(config, output_root=output_root)


class RobotTrainingAgentLoop(RobotAgentLoop):
    robot_name = "robot"
    sim_pool_worker_module = "examples.taichu.libero.simulator"

    def __init__(
        self,
        *args,
        max_active_episodes,
        sim_rpc_retries=0,
        sim_pool_reuse=False,
        sim_pool_max_episodes=32,
        **kwargs,
    ):
        super().__init__(*args, settle_tool_timeout=True, **kwargs)
        limit = int(max_active_episodes)
        if limit < 1:
            raise ValueError("max_active_episodes must be positive")
        self.slots = simulator_slots(limit)
        self.sim_pool_reuse = bool(sim_pool_reuse)
        if self.sim_pool_reuse:
            max_eps = int(sim_pool_max_episodes)
            if max_eps < 1:
                raise ValueError("sim_pool_max_episodes must be positive")
            self.episode_config["sim_pool_reuse"] = True
            self.episode_config["sim_pool_max_idle"] = limit
            self.episode_config["sim_pool_max_episodes"] = max_eps
            self.episode_config["sim_pool_worker_module"] = self.sim_pool_worker_module
            robot_agent_loop.EpisodeProcess = _make_episode_process
        self.sim_rpc_retries = int(sim_rpc_retries)
        if self.sim_rpc_retries < 0:
            raise ValueError("sim_rpc_retries must be nonnegative")

    async def run(self, sampling_params, **kwargs):
        validating = bool(
            getattr(self, "_validation_episode", kwargs.get("__validate__", False))
        )
        for attempt in range(self.sim_rpc_retries + 1):
            if (
                attempt
                and self.robot_name in ("libero", "RoboTwin")
                and self.sim_pool_reuse
            ):
                self.episode_config["sim_pool_force_fresh"] = True
            async with self.slots.slot(validation=validating):
                try:
                    output = await super().run(sampling_params.copy(), **kwargs)
                    break
                except EpisodeUnavailable as error:
                    if attempt == self.sim_rpc_retries:
                        raise
                    logger.warning(
                        "Retrying %s rollout after simulator transport failure: %s",
                        self.robot_name,
                        error,
                    )

        return output

    async def _call_tool(self, tool_call, tools_kwargs, agent_data):
        response, reward, metrics = await super()._call_tool(
            tool_call, tools_kwargs, agent_data
        )
        omitted = self._filter_tool_images(response, agent_data)
        if omitted:
            session = self._sessions[agent_data.request_id]
            logger.warning(
                "%s omitted unencodable tool images in %s: %s",
                self.robot_name,
                session.output,
                omitted,
            )
        return response, reward, metrics

    def _filter_tool_images(self, response, agent_data):
        processor = getattr(self, "processor", None)
        if not response.image or type(processor).__name__ != "ZDTaichu5_1_Processor":
            return []
        kwargs = agent_data.mm_processor_kwargs or {}
        image_kwargs = kwargs.get("images_kwargs") or {}
        bounds = {
            key: kwargs.get(key, image_kwargs.get(key))
            for key in ("min_num_patches", "max_num_patches")
        }
        images, kept, omitted = response.image, [], []
        for i, img in enumerate(images):
            try:
                grid = processor.image_processor.get_patch_grids([img.size], **bounds)[
                    0
                ]
            except ValueError as error:
                if str(error) != "Image aspect ratio cannot fit the patch budget":
                    raise
                omitted.append({"index": i, "size": list(img.size)})
            else:
                if max(grid) > _TAICHU_RADIO_MAX_PATCH_EDGE:
                    omitted.append(
                        {"index": i, "size": list(img.size), "patch_grid": list(grid)}
                    )
                else:
                    kept.append(i)
        if omitted:
            try:
                result = json.loads(response.text or "{}")
            except ValueError:
                result = response.text
            if not isinstance(result, dict):
                result = {"text": result}
            labels = result.get("images")
            if isinstance(labels, list) and len(labels) == len(images):
                result["images"] = [labels[i] for i in kept]
            response.image = [images[i] for i in kept]
            response.text = json.dumps(
                {"omitted_unencodable_images": omitted, **result}
            )
        return omitted

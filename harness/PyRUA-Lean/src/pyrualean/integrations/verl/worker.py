"""One persistent ArmToolkit and native environment, with no verl imports."""

from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import socket
import time
import traceback
from pathlib import Path


class RobotEpisode:
    def __init__(self, config, output):
        self.config, self.output = config, output
        self.toolkit, self.daemons = None, []
        self.final_result = None
        self.closed = False
        self.started = time.monotonic()

    def start(self):
        from pyrualean._backend import Ledger
        from pyrualean.arms import ArmToolkit
        from pyrualean.hosts.common import RpentBackend
        from pyrualean.play import build_prompt
        from pyrualean.robots import get_adapter

        adapter = get_adapter(self.config.get("robot", "libero"))
        host = adapter.host_module()
        cell = host.Cell(**self.config["cell"])
        self.toolkit, self.daemons = host.boot(
            cell,
            self.output,
            rpent_root=self.config.get("rpent_root"),
            **self.config.get("boot_options", {}),
        )
        factory = getattr(host, "make_backend", RpentBackend)
        self.backend = factory(self.toolkit)
        self.ledger = Ledger()
        primitives = self.config.get("primitives", "no-vla")
        self.robo = adapter.robot_cls(self.backend, ledger=self.ledger, primitives=primitives)
        card = host.dump_card(self.toolkit, cell, self.output)
        workspace = self.output / "workspace"
        workspace.mkdir()
        os.chdir(workspace)
        self.arm = ArmToolkit(
            self.robo,
            arm="cells",
            workspace=workspace,
            max_turns=int(self.config.get("max_turns", 40)),
            images=self.config.get("images", "on-demand"),
            feedback=self.config.get("feedback", "pure"),
        )
        prompt = build_prompt(
            "cells",
            card,
            budget_s=int(self.config.get("budget_s", 1200)),
            max_programs=None,
            images=self.arm.images,
            feedback=self.arm.feedback,
            budget_mode="calls",
            adapter=adapter,
            primitives=primitives,
        )
        (self.output / "prompt.txt").write_text(prompt)
        self.started = time.monotonic()
        return dict(
            pid=os.getpid(),
            env_pids=[d._proc.pid for d in self.daemons if getattr(d, "_proc", None) is not None],
            prompt=prompt,
            tools=self.arm.get_tools_spec(),
            images=[base64.b64encode(Path(p).read_bytes()).decode() for p in card.images.values()],
            output=str(self.output),
            episode=self.snapshot(bool(self.backend.solved())),
            robot=adapter.name,
            task_language=card.task_language,
        )

    def snapshot(self, solved):
        return dict(
            environment_success=solved,
            reward=1.0 if solved else 0.0,
            finish=self.arm.finish,
            calls=len(self.arm.turns),
            env_steps=self.backend.env_steps(),
            wall_s=time.monotonic() - self.started,
            terminal=False,
        )

    def finalize(self, reason="finished"):
        if self.final_result is None:
            conclude = getattr(self.backend, "conclude", None)
            if callable(conclude):
                conclude()
            solved = bool(self.backend.solved())
            self.final_result = dict(self.snapshot(solved), reason=reason, terminal=True)
            (self.output / "episode-result.json").write_text(
                json.dumps(self.final_result, indent=2, default=str) + "\n"
            )
        return self.final_result

    def execute(self, name, arguments):
        if self.final_result is not None:
            raise ValueError("Episode has already ended")
        if time.monotonic() - self.started >= float(self.config.get("budget_s", 1200)):
            return dict(
                result={"error": "episode timeout"}, images=[], episode=self.finalize("timeout")
            )
        if name not in {tool["name"] for tool in self.arm.get_tools_spec()}:
            raise ValueError(f"Unknown robot tool: {name}")
        result = self.arm.execute_tool(name, arguments)
        solved = bool(self.backend.solved())
        terminal = self.arm.finish is not None or self.arm.turn_budget_exhausted or solved
        episode = (
            self.finalize("finish" if self.arm.finish else "budget_or_success")
            if terminal
            else self.snapshot(solved)
        )
        response = dict(
            result=result.result,
            images=[base64.b64encode(data).decode() for data in result.images],
            episode=episode,
        )
        with (self.output / "tool-calls.jsonl").open("a") as stream:
            stream.write(
                json.dumps(dict(name=name, arguments=arguments, **response), default=str) + "\n"
            )
        return response

    def close(self):
        from pyrualean.hosts.common import stop_all

        if not self.closed:
            self.closed = True
            stop_all(self.toolkit, self.daemons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connect", required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    episode = RobotEpisode(config, args.config.parent)
    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(SystemExit(143)))
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.connect(args.connect)
        with connection.makefile("rwb", buffering=0) as stream:

            def send(data):
                stream.write(json.dumps(data, default=str).encode() + b"\n")

            try:
                send(dict(ok=True, data=episode.start()))
                for raw in stream:
                    request = json.loads(raw)
                    if request["op"] == "execute":
                        result = episode.execute(request["name"], request["arguments"])
                    elif request["op"] == "status":
                        result = episode.final_result or dict(
                            environment_success=bool(episode.backend.solved()),
                            terminal=False,
                            env_steps=episode.backend.env_steps(),
                        )
                    elif request["op"] in ("result", "close"):
                        result = episode.finalize(request.get("reason", request["op"]))
                    else:
                        raise ValueError("Unknown episode operation")
                    if request["op"] == "close":
                        episode.close()
                    send(dict(ok=True, data=result))
                    if request["op"] == "close":
                        break
            except Exception as error:
                traceback.print_exc()
                send(dict(ok=False, error=f"{type(error).__name__}: {error}"))
            finally:
                episode.close()


if __name__ == "__main__":
    main()

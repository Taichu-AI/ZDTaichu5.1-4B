"""Export scored base-mode episodes to recovery297-style SFT JSONL (native_success / native_failure).

Each output row has: messages (images rewritten to images/NNN/NNNNNN.png relative paths and
copied), tools (as sent to the model), message_loss_weights, source. Only accepted assistant
turns (an executed python cell or the completion call) are weighted; rejected-format replies
stay in context with weight 0. Infrastructure / unscored episodes are never exported.

Usage:
  python modes/base/export_dataset.py --out /path/new-export-dir RUN_DIR [RUN_DIR ...]
RUN_DIR is a campaign root (runs/<campaign>); every node*/campaign*/ status.json in it is read.
Rows are grouped by the episode manifest's evaluation_condition.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def scored_episodes(run):
    for status in sorted(Path(run).glob("node*/campaign*/status.json")):
        base = status.parent
        for case, state in json.loads(status.read_text())["cases"].items():
            if state.get("state") not in ("success", "failed"):
                continue
            out = Path(state["out"])
            local = (
                base / "episodes" / out.name
            )  # campaign dirs may have been renamed after the run
            yield case, state["state"], (local if local.exists() else out)


def load_episode(directory):
    result = json.loads((directory / "result.json").read_text())
    if not (
        result.get("score_eligible") is True
        and result.get("native_verified") is True
        and type(result.get("native_success")) is bool
    ):
        return None
    trajectory = json.loads((directory / "actor/trajectory.json").read_text())
    manifest = json.loads((directory / "manifest.json").read_text())
    requests = sorted((directory / "model/actor").glob("*.request.json"))
    tools = json.loads(requests[0].read_text()).get("tools") if requests else None
    return result, trajectory, manifest, tools


class Images:
    def __init__(self, root):
        self.root, self.count, self.seen = Path(root), 0, {}

    def rewrite(self, url, episode=None):
        if not url.startswith("artifact:"):
            return url
        source = Path(url[len("artifact:") :])
        if not source.exists() and episode is not None and "/episodes/" in str(source):
            # Campaign directories renamed after the run (e.g. campaign-aborted-startupN).
            source = Path(episode).parent / str(source).split("/episodes/", 1)[1]
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest not in self.seen:
            relative = f"images/{self.count // 1000:03d}/{self.count:06d}.png"
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            self.seen[digest] = relative
            self.count += 1
        return self.seen[digest]


def build_row(case, outcome, episode, images, directory=None):
    result, trajectory, manifest, tools = episode
    messages = json.loads(json.dumps(trajectory["messages"]))
    for message in messages:
        if isinstance(message.get("content"), list):
            for part in message["content"]:
                if part.get("type") == "image_url":
                    part["image_url"]["url"] = images.rewrite(
                        part["image_url"]["url"], directory
                    )
    start = trajectory.get("training_start_message", 0)
    accepted = {s["assistant_message"] for s in trajectory["steps"]}
    if "completion_message" in trajectory:
        accepted.add(trajectory["completion_message"])
    weights = [
        int(m.get("role") == "assistant" and i >= start and i in accepted)
        for i, m in enumerate(messages)
    ]
    return dict(
        messages=messages,
        tools=tools,
        message_loss_weights=weights,
        source=dict(
            identity=case,
            outcome="success" if outcome == "success" else "failure",
            route="actor",
            input_domain=f"gpt6astra_{manifest.get('evaluation_condition', 'base')}_v1",
            evaluation_condition=manifest.get("evaluation_condition"),
            actor_template=manifest.get("actor_template"),
            model=manifest.get("model"),
            api_protocol=manifest.get("api_protocol"),
            native_steps=(result.get("original") or {}).get("native_steps"),
            model_calls=result.get("model_calls"),
            termination=trajectory.get("termination"),
            supervision="accepted_assistant_turns",
            actor_prompt_sha256=manifest.get("actor_prompt_sha256"),
            sha256=hashlib.sha256(
                json.dumps(trajectory, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest(),
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--outcome",
        choices=("all", "success", "failure"),
        default="all",
        help="Export only successful or only failed episodes",
    )
    parser.add_argument(
        "--videos",
        action="store_true",
        help="Also copy each episode's native videos to videos/<identity>/",
    )
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("output exists; choose a new directory")
    args.out.mkdir(parents=True)
    images, streams, counts, seen, skipped, index = (
        Images(args.out),
        {},
        {},
        set(),
        0,
        [],
    )
    for run in args.runs:
        for case, outcome, directory in scored_episodes(run):
            if (
                args.outcome == "success"
                and outcome != "success"
                or args.outcome == "failure"
                and outcome != "failed"
            ):
                continue
            if (
                case in seen
            ):  # first scored rollout of an identity wins (runs are given oldest first)
                continue
            episode = load_episode(directory)
            if episode is None:
                skipped += 1
                continue
            seen.add(case)
            row = build_row(case, outcome, episode, images, directory)
            condition = row["source"]["evaluation_condition"] or "unknown"
            name = f"{condition}/native_{row['source']['outcome']}.jsonl"
            if name not in streams:
                (args.out / condition).mkdir(exist_ok=True)
                streams[name] = (args.out / name).open("x")
            streams[name].write(json.dumps(row, ensure_ascii=False) + "\n")
            if args.videos:
                for video in sorted(
                    directory.glob("actor/native/bench/eval_result/**/*.mp4")
                ):
                    target = args.out / "videos" / case / video.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(video, target)
                row["source"]["episode_dir"] = str(directory.resolve())
                index.append(dict(row["source"]))
            counts[name] = counts.get(name, 0) + 1
    for stream in streams.values():
        stream.close()
    if index:
        (args.out / "episodes-index.json").write_text(
            json.dumps(index, indent=1, ensure_ascii=False) + "\n"
        )
    summary = dict(
        rows=counts,
        images=images.count,
        skipped_unscored=skipped,
        outcome=args.outcome,
        runs=[str(r.resolve()) for r in args.runs],
        note="Image paths are relative to this directory. Only accepted assistant turns carry loss weight.",
    )
    (args.out / "MANIFEST.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

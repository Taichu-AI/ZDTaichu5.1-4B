import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "export_dataset", Path(__file__).parents[1] / "export_dataset.py"
)
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)


def episode(root, name, success, img, eligible=True):
    d = root / "node33/campaign/episodes" / name
    (d / "actor").mkdir(parents=True)
    (d / "model/actor").mkdir(parents=True)
    msgs = [
        dict(role="system", content="S"),
        dict(
            role="user",
            content=[
                dict(type="text", text="T"),
                dict(type="image_url", image_url=dict(url="artifact:" + str(img))),
            ],
        ),
        dict(role="assistant", content="", tool_calls=[]),  # rejected format
        dict(role="user", content="Use Observation / Reasoning"),
        dict(
            role="assistant",
            content="Observation: o\nReasoning: r",
            tool_calls=[dict(id="a")],
        ),
        dict(role="tool", tool_call_id="a", content="{}"),
        dict(
            role="assistant",
            content="Observation: o\nReasoning: r",
            tool_calls=[dict(id="b")],
        ),
    ]
    (d / "actor/trajectory.json").write_text(
        json.dumps(
            dict(
                messages=msgs,
                training_start_message=2,
                steps=[dict(assistant_message=4)],
                completion_message=6,
                termination="model_complete",
            )
        )
    )
    (d / "result.json").write_text(
        json.dumps(
            dict(
                score_eligible=eligible,
                native_verified=eligible,
                native_success=success if eligible else None,
                model_calls=3,
                original=dict(native_steps=10),
            )
        )
    )
    (d / "manifest.json").write_text(
        json.dumps(
            dict(evaluation_condition="base-original-persist-v1", model="GPT-6-astra")
        )
    )
    (d / "model/actor/001.request.json").write_text(
        json.dumps(dict(tools=[dict(type="function", function=dict(name="python"))]))
    )
    return d


def test_export_weights_images_and_skips(tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(b"png")
    run = tmp_path / "run"
    episode(run, "t-seed0-layout0", True, img)
    episode(run, "t-seed0-layout1", False, img)
    episode(run, "t-seed0-layout2", False, img, eligible=False)
    states = {
        "t-seed0-layout0": "success",
        "t-seed0-layout1": "failed",
        "t-seed0-layout2": "failed",
    }
    (run / "node33/campaign/status.json").write_text(
        json.dumps(
            dict(
                cases={
                    k: dict(state=v, out=str(run / "node33/campaign/episodes" / k))
                    for k, v in states.items()
                }
            )
        )
    )
    out = tmp_path / "export"
    export.main(["--out", str(out), str(run), str(run)])
    ok = [
        json.loads(l)
        for l in (out / "base-original-persist-v1/native_success.jsonl")
        .read_text()
        .splitlines()
    ]
    bad = [
        json.loads(l)
        for l in (out / "base-original-persist-v1/native_failure.jsonl")
        .read_text()
        .splitlines()
    ]
    assert (
        len(ok) == 1 and len(bad) == 1
    )  # unscored skipped; duplicate run not exported twice
    assert ok[0]["message_loss_weights"] == [
        0,
        0,
        0,
        0,
        1,
        0,
        1,
    ]  # rejected reply has weight 0
    assert (
        ok[0]["messages"][1]["content"][1]["image_url"]["url"]
        == "images/000/000000.png"
    )
    assert (out / "images/000/000000.png").read_bytes() == b"png"
    assert (
        bad[0]["source"]["outcome"] == "failure"
        and ok[0]["tools"][0]["function"]["name"] == "python"
    )
    assert json.loads((out / "MANIFEST.json").read_text())["skipped_unscored"] == 2

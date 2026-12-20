"""Recorded-native B evidence. Standard library only; no simulator/model imports.

This combines already measured native predicate leaves at their original times.
It never recreates a scene, executes saved Python, or guesses missing geometry.
"""

import collections
import copy
import hashlib
import json
import os
from pathlib import Path
import socket
import time
import uuid

DOMAIN = "native_recorded"
VERSION = "recorded-native-subtask-v1"
PURE = frozenset(
    "is_functional_point_lower_than_root_point is_all_gripper_open is_A_not_covered_by_any_of_B is_A_in_B is_A_xy_distance_close_to_pos is_garment_line_intersection_angle_less_than_threshold is_N_A_in_B is_garment_pointA_close_to_pointB_by_x_range is_A_covered_by_any_of_B is_A_point_above_B_point_by_z_range is_in_line is_qpos_close is_A_up_B is_A_functional_point_close_to_B_functional_point is_pointA_close_to_pointB is_not_lift is_axis_up is_A_on_B_bottom is_axis_aligned is_A_on_B_left all_robot_back_to_origin is_joint_position_below_ratio is_all_pointA_in_B_functional_bbox is_A_bbox_cover_rect_region is_all_A_z_lower_than_B_bbox_zmax is_all_A_in_B is_robot_not_back_to_origin is_labels_axis_difference_in_range is_joint_position_above_ratio is_garment_pointA_close_to_pointB_by_y_range is_AB_xy_distance_within_threshold is_pointA_in_B_functional_bbox is_lift is_A_bbox_in_B_bbox is_A_depth_in_B is_all_A_in_B_support_circle is_stacked is_A_functional_point_in_B_bbox is_not_any_A_in_B".split()
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def cleanup_ok(root):
    """Keep existing independent process-adjudication semantics; never erase errors."""
    root = Path(root)
    path = root / "cleanup.json"
    if not path.is_file():
        return False
    raw = json.loads(path.read_text())
    if raw.get("errors") == []:
        return True
    try:
        a = json.loads((root / "cleanup-adjudication.json").read_text())
        if not (
            a["schema"] == "independent-cleanup-process-adjudication-v1"
            and a["session_root"] == str(root)
            and a["original_cleanup_sha256"] == sha(path)
            and a["original_cleanup_errors"] == raw["errors"]
            and a["worker_and_native_exited"] is True
            and a["scoped_process_matches"] == []
            and a["does_not_override_native_result"] is True
        ):
            return False
        for key in ("worker_exit", "process_proof"):
            if sha(a[key]["path"]) != a[key]["sha256"]:
                return False
        if json.loads(Path(a["worker_exit"]["path"]).read_text())["returncode"] != 0:
            return False
        rows = [
            r
            for h in json.loads(Path(a["process_proof"]["path"]).read_text())
            if h["host"] == a["checked_host"]
            for r in h["rows"]
            if r["identity"] == a["identity"]
        ]
        return (
            len(rows) == 1
            and rows[0]["scoped_matches"] == []
            and all(x["exists"] is False for x in rows[0]["checks"])
            and any(x["pid"] == a["native_pid"] for x in rows[0]["checks"])
        )
    except (KeyError, ValueError, TypeError, OSError):
        return False


def ack_prefix(path):
    """Return the proved contiguous prefix, retaining any unknown terminal tail."""
    path = Path(path)
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    if (
        not rows
        or rows[0].get("kind") != "initial"
        or rows[0].get("native_step") != 0
        or rows[0].get("valid") is not True
    ):
        raise ValueError("no original valid native-zero ACK journal")
    count = 0
    pending = False
    tail = None
    prefix_hash = hashlib.sha256()
    hashes = [prefix_hash.hexdigest()]
    for row in rows[1:]:
        if (
            row.get("kind") == "intent"
            and not pending
            and row.get("valid") is True
            and row.get("before") == count
        ):
            pending = row
        elif (
            row.get("kind") == "ack"
            and pending
            and row.get("valid") is True
            and row.get("before") == count
            and row.get("after") == count + 1
        ):
            prefix_hash.update(
                json.dumps(
                    [pending, row], sort_keys=True, separators=(",", ":")
                ).encode()
            )
            count += 1
            hashes.append(prefix_hash.hexdigest())
            pending = False
        else:
            tail = "noncontiguous_or_unacknowledged_tail"
            break
    if pending:
        tail = tail or "unacknowledged_terminal_intent"
    return dict(
        path=str(path),
        sha256=sha(path),
        acknowledged_native_steps=count,
        prefix_sha256=hashes,
        tail_unknown=tail,
    )


def leaves(node):
    if "predicate" in node:
        yield node
    for child in node.get("children", []):
        yield from leaves(child)


def references(node, label):
    def contains(value):
        if isinstance(value, (list, tuple)):
            return any(contains(x) for x in value)
        return value == label

    return any(
        any(contains(v) for v in leaf.get("identity", {}).values())
        for leaf in leaves(node)
    )


def native_specs(task, diagnostics):
    """Subsets of the ORIGINAL registered graph, preserving each selected subtree.

    Language follows existing B specifications. Missing custom-lift measurements
    stay unknown; no alternative native success rules are invented.
    """
    checks = [g for g in diagnostics.get("groups", []) if g.get("kind") == "check"]
    first = checks[0]["requirements"] if checks else {"operator": "and", "children": []}
    children = first.get("children", [])

    def subset(label=None, predicate=None):
        selected = [
            copy.deepcopy(n)
            for n in children
            if (references(n, label) if label else True)
            and (
                any(x.get("predicate") == predicate for x in leaves(n))
                if predicate
                else True
            )
            and n.get("predicate") != "all_robot_back_to_origin"
        ]
        return {"operator": "and", "children": selected}

    goals = []

    def add(key, text, label=None, predicate=None, unknown=None):
        goals.append(
            dict(
                goal=key,
                instruction=text,
                requirements=subset(label, predicate),
                provenance="original_registered_native_partial_conjunction",
                unknown_reason=unknown,
            )
        )

    if task == "deposit_coin":
        add("deposit_coin", "Insert the coin into the coin bank.")
    elif task == "insert_tubes":
        for i in range(3):
            add(
                "tube_" + str(i),
                "Insert a tube upright into the rack.",
                "tube" + str(i),
            )
    elif task == "fill_egg_holder":
        for i in range(4):
            add("egg_" + str(i), "Place an egg into the egg holder.", "target" + str(i))
        add(
            "close_lid",
            "Close the egg holder lid.",
            predicate="is_joint_position_above_ratio",
        )
    elif task == "put_bottles_into_dustbin":
        for i in range(4):
            add(
                "bottle_" + str(i),
                "Place a bottle into the dustbin.",
                "bottle" + str(i),
            )
    elif task == "fill_pen_holder":
        for i in range(4):
            add(
                "pen_" + str(i),
                "Put a pen into the pen holder with its tip pointing downward.",
                "target" + str(i),
            )
    elif task == "make_toast":
        for i in [1, 2]:
            add(
                "toast_slot" + str(i),
                "Place a slice of bread into a toaster slot.",
                "toast_slot" + str(i),
            )
    elif task == "organize_table":
        for label, text in [
            ("mouse", "Place the mouse on the mouse pad in the required orientation."),
            (
                "keyboard",
                "Push the keyboard into its frame in the required orientation.",
            ),
            ("garage", "Place the figurine upright on its stand."),
            ("alarm", "Place the alarm clock upright on the drawer."),
        ]:
            add("place_" + label, text, label)
    elif task == "pack_objects_into_box":
        for label, name in [
            ("car", "toy car"),
            ("electric_toothbrush", "electric toothbrush"),
            ("hammer", "hammer"),
            ("shoe", "shoe"),
        ]:
            add(
                "pack_" + label,
                "Place the " + name + " into the box with its front facing left.",
                label,
            )
    elif task == "store_laptop_and_headphones":
        add("hang_headphones", "Hang the headphones on the headphone stand.", "headset")
        add(
            "store_laptop",
            "Close the laptop and put it into the vertical laptop stand.",
            "laptop",
        )
    elif task in ("classify_objects", "classify_objects_by_language"):
        for i, position in enumerate(("left", "middle", "right")):
            text = (
                "Place all objects assigned to the "
                + position
                + " basket into that basket."
                if task == "classify_objects_by_language"
                else "Place all objects of a category into the " + position + " basket."
            )
            add("basket_" + str(i), text, "basket" + str(i))
    elif task in ("cover_blocks", "make_kong"):
        add(
            "unrecorded_custom_lift",
            "Lift an object more than 5 cm above its initial height.",
            unknown="custom lift thresholds/initial references were not recorded as native goal results",
        )
    elif task == "swap_blocks":
        add(
            "swap_history",
            "Swap the two blocks using the empty mat and press the button after each move.",
            unknown="historical button/rising-edge progression not certified by static endpoint leaves",
        )
    else:
        texts = {
            "stack_bowls": "Stack the three bowls together with their openings facing upward.",
            "sort_nesting_dolls_by_size": "Arrange the five nesting dolls upright from smallest to largest in a row from left to right.",
            "general_pickup": "Lift the target object more than 10 cm above its initial height.",
            "push_T": "Align the T-shaped block precisely with the gray T-shaped pad.",
            "sweep_blocks": "Collect the blocks in the dustpan while keeping the dustpan flat.",
            "stack_blocks_by_language": "Stack the blocks in the color order specified by the task, keeping the stack upright.",
        }
        if task in texts:
            add(task, texts[task])
        else:
            add(
                "unsupported_recorded_goal",
                "Complete the original task object relation.",
                unknown="no admitted observable goal specification for this task",
            )
    if task in (
        "deposit_coin",
        "make_toast",
        "pack_objects_into_box",
        "store_laptop_and_headphones",
        "general_pickup",
        "sweep_blocks",
    ):
        add(
            "unrecorded_custom_lift",
            "Lift the object more than 5 cm above its initial height.",
            unknown="custom 5 cm native predicate/semantic-body initial reference was not captured; no geometry is guessed",
        )
    return goals


def evaluate(node):
    if "predicate" in node:
        if (
            node.get("predicate") not in PURE
            or node.get("role", "success") != "success"
        ):
            return None
        return {"pass": True, "fail": False}.get(node.get("status"))
    values = [evaluate(x) for x in node.get("children", [])]
    if not values:
        return None
    if node.get("operator") == "and":
        return False if False in values else None if None in values else True
    if node.get("operator") == "or":
        return True if True in values else None if None in values else False
    return None


def definition(node):
    return {
        k: copy.deepcopy(v)
        for k, v in node.items()
        if k not in ("status", "reason", "children")
    } | (
        {"children": [definition(x) for x in node["children"]]}
        if "children" in node
        else {}
    )


def source_admission(source, cohort=None, expected_sha256=None):
    source = Path(source).resolve()
    trajectory_path = source / "trajectory.json"
    raw = trajectory_path.read_bytes()
    source_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 and source_sha != expected_sha256:
        raise ValueError("selected source raw SHA mismatch")
    tr = json.loads(raw)
    manifest = json.loads((source.parent / "manifest.json").read_text())
    identity = (
        manifest["task"]
        + "-seed"
        + str(manifest["eval_seed"])
        + "-layout"
        + str(manifest["layout"])
    )
    terminal = json.loads((source.parent / "result.json").read_text())
    if terminal.get("status") in ("running", "interrupted"):
        raise ValueError("campaign is not terminal")
    if not cleanup_ok(source):
        raise ValueError("source cleanup unresolved")
    result = tr["result"]
    native = json.loads((source / "native/native-outcome.json").read_text())
    if not (
        result.get("native_verified") is True
        and result.get("native_success") is False
        and result.get("native_outcome") == native
        and native.get("success") is False
    ):
        raise ValueError("source is not a verified failed native trajectory")
    if (
        result.get("infrastructure_error")
        or tr.get("infrastructure_issues")
        or native.get("environment_error")
        or native.get("abandoned")
    ):
        raise ValueError("source infrastructure quarantined")
    if any(
        native.get(k) != manifest[v]
        for k, v in [
            ("task_name", "task"),
            ("layout", "layout"),
            ("eval_seed", "eval_seed"),
        ]
    ):
        raise ValueError("native source identity mismatch")
    route = tr.get("route")
    origin = source
    restore = None
    task_sha = None
    selected_metadata = {}
    if route != "actor":
        if not isinstance(route, str) or route.split("-", 1)[0] not in (
            "repair",
            "recovery",
        ):
            raise ValueError("unsupported source route")
        restore = json.loads((source / "restore.json").read_text())
        if (
            restore.get("verified") is not True
            or result.get("restore_verified") is not True
        ):
            raise ValueError("branch original restore not verified")
        archive = json.loads((source.parent / "actor/trajectory.json").read_text())
        origin = Path(archive["source_actor"]).resolve()
    if cohort is not None:
        cohort = Path(cohort).resolve()
        plan = json.loads((cohort / "plan.json").read_text())
        cases = plan.get("new_cases", plan.get("cases", []))
        case = next((x for x in cases if x["identity"] == identity), None)
        if case is None or any(
            case[k] != manifest[k] for k in ("task", "layout", "eval_seed")
        ):
            raise ValueError("source outside frozen identity plan")
        task_sha = plan.get("task_source_sha256", {}).get(manifest["task"])
        config = json.loads((cohort / "dispatch-config.json").read_text())
        authority = config.get("scheduler_status_authority", {})
        if authority.get("host") == socket.gethostname():
            state = json.loads(Path(authority["path"]).read_text())
        else:
            status = cohort / "status.json"
            proof = json.loads((cohort / "status-snapshot-proof.json").read_text())
            if sha(status) != proof["sha256"]:
                raise ValueError("shared status is not a committed authority mirror")
            state = json.loads(status.read_text())
        actor = Path(state["actors"][identity]["out"]) / "actor"
        if origin != actor.resolve():
            raise ValueError("source origin is not selected Actor")
        if route != "actor":
            campaign = Path(state["repairs"][identity]["out"])
            if source not in {
                p.resolve()
                for pattern in ("repair-*", "recovery-*")
                for p in campaign.glob(pattern)
                if p.is_dir()
            }:
                raise ValueError("branch source not selected campaign")
        selected = [
            x
            for x in state.get("b_audits", {}).values()
            if x.get("source")
            and Path(x["source"]).resolve() == source
            and x.get("source_sha256") == source_sha
        ]
        if selected:
            selected_metadata = {
                "source_type": selected[0]["source_type"],
                "source_origin": copy.deepcopy(selected[0].get("origin", {})),
            }
            if any(
                x.get("source_type") != selected_metadata["source_type"]
                or x.get("origin", {}) != selected_metadata["source_origin"]
                for x in selected
            ):
                raise ValueError("conflicting selected-source lineage metadata")
    return (
        tr,
        manifest,
        dict(
            identity=identity,
            source=str(source),
            source_sha256=source_sha,
            source_type=selected_metadata.get(
                "source_type", "actor" if route == "actor" else "failed_debugger"
            ),
            source_origin=selected_metadata.get("source_origin", {}),
            origin_actor=str(origin),
            origin_actor_sha256=sha(origin / "trajectory.json"),
            original_restore=restore,
            task_source_sha256=task_sha,
        ),
    )


def endpoint(source, cp_path, cp, task, journal, task_sha=None):
    proof = dict(
        index=cp["index"],
        native_step=cp["native_step"],
        checkpoint_path=str(cp_path),
        checkpoint_sha256=sha(cp_path),
        available=False,
        status="unknown",
    )
    try:
        count = cp["native_step"]
        if (
            type(count) is not int
            or count < 0
            or count > journal["acknowledged_native_steps"]
            or cp.get("replay_count") != count
        ):
            raise ValueError(
                "checkpoint has no matching contiguous original ACK prefix"
            )
        scene = cp.get("private_scene_snapshot", {})
        diag = cp.get("private_native_diagnostics", {})
        if (
            scene.get("available") is not True
            or not scene.get("path")
            or not diag.get("path")
        ):
            raise ValueError("original full snapshot/condition sidecar absent")
        sp = Path(scene["path"])
        dp = Path(diag["path"])
        if dp != sp.with_suffix(".criteria.private.json"):
            raise ValueError("snapshot/criteria RPC path binding mismatch")
        if sha(sp) != scene["sha256"] or sha(dp) != diag["sha256"]:
            raise ValueError("recorded snapshot/criteria SHA mismatch")
        snapshot = json.loads(sp.read_text())
        conditions = json.loads(dp.read_text())
        if (
            snapshot.get("task") != task
            or snapshot.get("schema") != "physical-scene-branch-v2"
            or not snapshot.get("robots")
            or not all(
                k in snapshot
                for k in ("bodies", "articulations", "cloth", "prev_control")
            )
        ):
            raise ValueError("full physical snapshot identity/schema incomplete")
        if not (
            conditions.get("schema") == "private-native-condition-diagnostics-v1"
            and conditions.get("available") is True
            and conditions.get("task") == task
            and conditions.get("native_step") == count
            and conditions.get("private") is True
            and conditions.get("model_visible") is False
            and conditions.get("official_success_override") is False
        ):
            raise ValueError("recorded criteria identity/native-step/privacy mismatch")
        if (
            diag.get("native_step", count) != count
            or diag.get("checkpoint_index", cp["index"]) != cp["index"]
        ):
            raise ValueError("host criteria binding changed")
        if task_sha and not any(
            x.get("sha256") == task_sha
            and x.get("function", "").endswith(".run_reward")
            for x in conditions.get("source_files", [])
        ):
            raise ValueError("native task definition SHA does not match frozen plan")
        images = []
        if set(cp.get("images", {})) != {
            "cam_head",
            "cam_left_wrist",
            "cam_right_wrist",
        } or not cp.get("state"):
            raise ValueError("original RGB/proprio evidence incomplete")
        for camera, path in cp["images"].items():
            images.append(
                dict(camera=camera, path=path, sha256=sha(path), checkpoint=cp["index"])
            )
        goals = []
        for spec in native_specs(task, conditions):
            value = None if spec["unknown_reason"] else evaluate(spec["requirements"])
            goals.append(
                dict(
                    **spec,
                    passed=value,
                    status="unknown" if value is None else "pass" if value else "fail",
                    definition_sha256=digest(definition(spec["requirements"])),
                )
            )
        proof.update(
            available=True,
            status="recorded",
            snapshot=dict(path=str(sp), sha256=scene["sha256"]),
            criteria=dict(path=str(dp), sha256=diag["sha256"]),
            original_ack=dict(
                path=journal["path"],
                sha256=journal["sha256"],
                native_step=count,
                prefix_sha256=journal["prefix_sha256"][count],
            ),
            images=images,
            goals=goals,
            provenance="original same-snapshot RPC sidecar and saved host checkpoint; no recreated scene",
        )
    except (KeyError, ValueError, TypeError, OSError) as exc:
        proof["unknown_reason"] = str(exc)
    return proof


def extract_source(source, out, *, cohort=None, expected_sha256=None):
    source = Path(source).resolve()
    out = Path(out)
    tr, manifest, record = source_admission(source, cohort, expected_sha256)
    journal = ack_prefix(source / "native/physical-replay-private/commands.jsonl")
    paths = sorted((source / "checkpoints").glob("*/checkpoint.json"))
    if len(paths) != len(tr["steps"]) + 1:
        raise ValueError("noncomplete checkpoint sequence")
    endpoints = []
    for i, path in enumerate(paths):
        cp = json.loads(path.read_text())
        if cp.get("index") != i:
            raise ValueError("noncontiguous source checkpoints")
        endpoints.append(
            endpoint(
                source,
                path,
                cp,
                manifest["task"],
                journal,
                record["task_source_sha256"],
            )
        )
    out.mkdir(parents=True, exist_ok=False)
    for ep in endpoints:
        atomic_json(out / f"checkpoint-{ep['index']:04d}.json", ep)
    candidates = []
    seen = {}
    for i, step in enumerate(tr["steps"], 1):
        if (
            step.get("index") != i
            or step.get("before") != i - 1
            or step.get("after") != i
        ):
            raise ValueError("step/checkpoint alignment invalid")
        before, after = endpoints[i - 1 : i + 1]
        if not (before["available"] and after["available"]):
            continue
        ai = step["assistant_message"]
        if (
            type(ai) is not int
            or not 0 <= ai < len(tr["messages"])
            or tr["messages"][ai]["role"] != "assistant"
        ):
            raise ValueError("source assistant mapping invalid")
        if (
            step["result"].get("exception")
            or step["result"].get("execution_issue")
            or step["native_step"] != after["native_step"]
        ):
            continue
        previous = {g["goal"]: g for g in before["goals"]}
        for goal in after["goals"]:
            prior = previous.get(goal["goal"])
            if not (
                prior
                and prior["definition_sha256"] == goal["definition_sha256"]
                and prior["passed"] is False
                and goal["passed"] is True
            ):
                continue
            instruction = goal["instruction"]
            key = (ai, instruction)
            if key in seen:
                seen[key]["equivalent_goals"].append(goal["goal"])
                continue
            target = tr["messages"][ai]
            context = copy.deepcopy(tr["messages"][:ai]) + [
                dict(
                    role="user",
                    content="For this local demonstration, complete only this subtask from the current observed state: "
                    + instruction,
                )
            ]
            proof_paths = [out / f"checkpoint-{j:04d}.json" for j in (i - 1, i)]
            images = before["images"] + after["images"]
            evidence = [str(p) for p in proof_paths] + [p["path"] for p in images]
            sample = dict(
                schema="recorded-native-subtask-review-candidate-v1",
                messages=context + [copy.deepcopy(target)],
                hindsight_relabelled=True,
                training_start_message=len(context),
                message_loss_weights=[0] * (len(context) + 1),
                training_ready=False,
                whole_task_success=False,
            )
            candidate = dict(
                candidate_id=digest([DOMAIN, record["source_sha256"], ai, instruction]),
                cohort="extension297",
                cohort_identity=record["identity"],
                source_type=record["source_type"],
                origin=dict(
                    actor=record["origin_actor"],
                    actor_sha256=record["origin_actor_sha256"],
                    route=tr["route"],
                ),
                origin_actor=record["origin_actor"],
                evidence_domain=DOMAIN,
                source_trajectory_path=str(source / "trajectory.json"),
                source_sha256=record["source_sha256"],
                source_sha256_kind="sha256_raw_file_bytes",
                review_context_source_path=str(source / "trajectory.json"),
                review_context_source_sha256=record["source_sha256"],
                review_context_ready=True,
                campaign_terminal=True,
                goal=goal["goal"],
                equivalent_goals=[goal["goal"]],
                hindsight_goal=instruction,
                goal_provenance=goal["provenance"],
                start_step=i,
                end_step=i,
                target_original_message_index=ai,
                target_sample_message_index=len(context),
                code=step.get("code", ""),
                native_verified_subtask=True,
                native_recorded_subtask=True,
                native_verification_scope="original recorded pure native predicate conjunction false_to_true; no replay/new simulation; not whole-task success or whole-cell semantic approval",
                recorded_native_proof=dict(
                    before=dict(
                        checkpoint=i - 1,
                        native_step=before["native_step"],
                        snapshot=before["snapshot"],
                        criteria=before["criteria"],
                        ack=before["original_ack"],
                    ),
                    after=dict(
                        checkpoint=i,
                        native_step=after["native_step"],
                        snapshot=after["snapshot"],
                        criteria=after["criteria"],
                        ack=after["original_ack"],
                    ),
                    definition_sha256=goal["definition_sha256"],
                    original_condition_ids=[
                        x["condition_id"] for x in leaves(goal["requirements"])
                    ],
                    no_new_simulation=True,
                ),
                endpoint_proofs=[dict(path=str(p), sha256=sha(p)) for p in proof_paths],
                image_evidence=images,
                evidence_paths=evidence,
                sample=sample,
                training_ready=False,
                whole_task_success=False,
            )
            candidate["origin"].update(record["source_origin"])
            candidates.append(candidate)
            seen[key] = candidate
    if (
        sha(source / "trajectory.json") != record["source_sha256"]
        or sha(journal["path"]) != journal["sha256"]
    ):
        raise ValueError("source changed during offline extraction")
    for ep in endpoints:
        bound = [{"path": ep["checkpoint_path"], "sha256": ep["checkpoint_sha256"]}]
        if ep["available"]:
            bound += [ep["snapshot"], ep["criteria"]] + ep["images"]
        if any(sha(x["path"]) != x["sha256"] for x in bound):
            raise ValueError("endpoint evidence changed during offline extraction")
    report = dict(
        schema=VERSION,
        status="completed",
        evidence_domain=DOMAIN,
        **record,
        task=manifest["task"],
        campaign_terminal=True,
        review_context_ready=True,
        source_unchanged=True,
        source_checkpoints=len(endpoints),
        recorded_endpoints=sum(e["available"] for e in endpoints),
        unknown_endpoints=sum(not e["available"] for e in endpoints),
        goal_status_counts=dict(
            collections.Counter(
                g["status"] for e in endpoints for g in e.get("goals", [])
            )
        ),
        candidate_count=len(candidates),
        checkpoint_reports=[
            dict(
                path=str(out / f"checkpoint-{e['index']:04d}.json"),
                sha256=sha(out / f"checkpoint-{e['index']:04d}.json"),
            )
            for e in endpoints
        ],
        ack_journal={k: v for k, v in journal.items() if k != "prefix_sha256"},
        model_calls=0,
        new_native_processes=0,
        new_physics_actions=0,
        whole_task_success=False,
        training_ready=False,
        limitations=[
            "Only captured native conditions are combined; absent custom geometry/calibration and temporal history remain unknown.",
            "Original condition truth does not certify whole assistant-cell correctness or necessity; automatic source semantic review is separate.",
            "GT/proofs stay offline metadata; source Actor/Debugger messages are never modified.",
        ],
    )
    atomic_json(out / "report.json", report)
    for c in candidates:
        c["report"] = dict(
            path=str(out / "report.json"), sha256=sha(out / "report.json")
        )
    atomic_json(
        out / "reviewer-candidates.json",
        dict(
            schema="native-recorded-review-candidates-v1",
            evidence_domain=DOMAIN,
            candidate_count=len(candidates),
            source_count=1,
            completed_audit_sources=1,
            producer_terminal=True,
            candidates=candidates,
        ),
    )
    return report, candidates


def publish_inventory(source_out, inventory):
    """One CPU writer; caller/scheduler owns serialization of aggregate updates."""
    inventory = Path(inventory)
    source_out = Path(source_out)
    data = json.loads((source_out / "reviewer-candidates.json").read_text())
    report = json.loads((source_out / "report.json").read_text())
    parts = inventory.parent / "source-inventories"
    parts.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (inventory.parent / "publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        part_path = parts / (report["source_sha256"] + ".json")
        part = data | {
            "source_sha256": report["source_sha256"],
            "report": str(source_out / "report.json"),
        }
        if part_path.exists() and json.loads(part_path.read_text()) != part:
            raise ValueError(
                "source SHA already published with another immutable proof; retain first inventory"
            )
        if not part_path.exists():
            atomic_json(part_path, part)
        rows = []
        sources = []
        for p in sorted(parts.glob("*.json")):
            part = json.loads(p.read_text())
            rows.extend(part["candidates"])
            sources.append(part["source_sha256"])
        atomic_json(
            inventory,
            dict(
                schema="native-recorded-review-candidates-v1",
                at=time.time(),
                evidence_domain=DOMAIN,
                candidate_count=len(rows),
                source_count=len(sources),
                completed_audit_sources=len(sources),
                producer_terminal=False,
                candidates=rows,
            ),
        )

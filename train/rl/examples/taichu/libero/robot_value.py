"""Validate event-level state-value reviews before they enter request GAE.

  * the reviewer first writes a milestone ledger (2-6 binary sub-goals),
  * then labels every turn with a physical event and the milestones still held,
  * and derives its value from that bookkeeping.

The contract rejects value drift on idle turns and unexplained milestone loss.
The critic retries malformed reports or falls back to zero state values.
"""

import json
import math

EVENTS = frozenset(
    {
        "observe",
        "approach",
        "grasp",
        "grasp_failed",
        "lift",
        "transport",
        "place",
        "drop",
        "regress",
        "waste",
    }
)

# Events on which a milestone may legitimately leave the retained set.
#   drop / regress / grasp_failed  - progress was lost
#   place                          - a held object was released at the destination,
#                                    which ends "object is held" as a SUCCESS
LOSS_EVENTS = frozenset({"drop", "regress", "grasp_failed", "place"})

MIN_MILESTONES = 2
MAX_MILESTONES = 6
IDLE_HOLD_TOLERANCE = 1e-9
FEASIBILITY_DRIFT = 0.05


def _is_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate(result, episode_id, n_turns, viewed_frames):
    """Validate one event-level review.

    Returns dict(values, events, retained, milestones) on success and raises
    ValueError on the first contract violation, so the caller can retry or fall
    back rather than train on a malformed value curve.
    """
    if not isinstance(result, dict):
        raise ValueError("value review is not a JSON object")
    if result.get("episode_id") != episode_id:
        raise ValueError("value review names the wrong episode")

    milestones = result.get("milestones")
    if (
        not isinstance(milestones, list)
        or not MIN_MILESTONES <= len(milestones) <= MAX_MILESTONES
    ):
        raise ValueError(
            f"milestones must be a list of {MIN_MILESTONES}..{MAX_MILESTONES} entries"
        )
    ids = []
    for entry in milestones:
        if not isinstance(entry, dict):
            raise ValueError("milestone entry is not an object")
        ident = entry.get("id")
        if not isinstance(ident, str) or not ident.strip():
            raise ValueError("milestone id must be a non-empty string")
        if (
            not isinstance(entry.get("description"), str)
            or not entry["description"].strip()
        ):
            raise ValueError(f"milestone {ident} needs a description")
        ids.append(ident)
    if len(set(ids)) != len(ids):
        raise ValueError("milestone ids must be unique")
    known = set(ids)

    rows = result.get("turns")
    if not isinstance(rows, list):
        raise ValueError("value review has no turns list")

    values, events, retained_sets = [], [], []
    previous_value = None
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("turn entry is not an object")
        turn = row.get("turn")
        if type(turn) is not int:
            raise ValueError("turn index is not an integer")
        value = row.get("value")
        if not _is_number(value) or not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"turn {turn} needs a finite value in [0, 1]")
        event = row.get("event")
        if event not in EVENTS:
            raise ValueError(f"turn {turn} has unknown event {event!r}")
        kept = row.get("retained")
        if not isinstance(kept, list) or any(not isinstance(k, str) for k in kept):
            raise ValueError(f"turn {turn} retained must be a list of milestone ids")
        unknown = [k for k in kept if k not in known]
        if unknown:
            raise ValueError(f"turn {turn} retained unknown milestones {unknown}")
        if len(set(kept)) != len(kept):
            raise ValueError(f"turn {turn} retained has duplicates")
        if not isinstance(row.get("evidence"), str) or not row["evidence"].strip():
            raise ValueError(f"turn {turn} needs an evidence clause")

        current = float(value)
        # An idle turn may never claim progress.
        if event == "observe" and previous_value is not None:
            if current > previous_value + IDLE_HOLD_TOLERANCE:
                raise ValueError(
                    f"turn {turn} observed but raised the value "
                    f"{previous_value}->{current}"
                )
            if abs(current - previous_value) > FEASIBILITY_DRIFT and not row.get(
                "budget_pressure"
            ):
                raise ValueError(
                    f"turn {turn} observed and dropped the value "
                    f"{previous_value}->{current} without budget_pressure"
                )
        if event == "waste" and previous_value is not None:
            if current > previous_value + IDLE_HOLD_TOLERANCE:
                raise ValueError(
                    f"turn {turn} wasted a call but raised the value "
                    f"{previous_value}->{current}"
                )
        if retained_sets:
            lost = set(retained_sets[-1]) - set(kept)
            if lost and event not in LOSS_EVENTS:
                raise ValueError(
                    f"turn {turn} lost {sorted(lost)} without a losing event"
                )
        values.append(current)
        events.append(event)
        retained_sets.append(kept)
        previous_value = current

    if [row.get("turn") for row in rows] != list(range(1, n_turns + 1)):
        raise ValueError(f"turns must be 1..{n_turns} exactly once, in order")

    cited = result.get("frames") or []
    if not isinstance(cited, list):
        raise ValueError("frames must be a list")
    unread = [frame for frame in cited if frame not in viewed_frames]
    if unread:
        raise ValueError(f"cited frames that were never opened: {unread[:3]}")

    return dict(
        values=values,
        events=events,
        retained=retained_sets,
        milestones=[dict(id=m["id"], description=m["description"]) for m in milestones],
    )


def curve_diagnostics(values):
    """Cheap shape statistics recorded next to the values for monitoring.

    `step_like` is the warning that matters: a curve that stays flat and then
    jumps on the final turn concentrates all advantage on one turn and gives the
    policy no gradient on earlier decisions.
    """
    n = len(values)
    if n < 3:
        return dict(n=n)
    body = values[:-1]
    span = max(body) - min(body)
    jump = abs(values[-1] - body[-1])
    steps = [b - a for a, b in zip(values, values[1:])]
    return dict(
        n=n,
        v_first=values[0],
        v_last=values[-1],
        v_range=max(values) - min(values),
        final_jump=jump,
        body_span=span,
        step_like=bool(span <= 1e-6 and jump > 0.5),
        max_step=max((abs(s) for s in steps), default=0.0),
    )


if __name__ == "__main__":
    # The DSH submission tool calls the same validator as the final reviewer.
    # This module uses only the standard library, so no training imports load.
    import sys

    try:
        request = json.load(sys.stdin)
        validate(
            request["result"],
            request["episode_id"],
            request["n_turns"],
            set(request["viewed_frames"]),
        )
    except (ValueError, TypeError, KeyError) as error:
        print(json.dumps(dict(ok=False, error=str(error))))
    else:
        print(json.dumps(dict(ok=True)))

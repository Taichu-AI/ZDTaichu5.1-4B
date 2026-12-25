# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""SAM3 HTTP client for live tasks; reuses the official Segmented result type.

The model service is deployed separately. No model weights are loaded here.
"""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from typing import Any

import numpy as np

#: The default endpoint, on this machine.
DEFAULT_ENDPOINT = "http://0.0.0.0:8790"
#: One request waits at most this long: the model serialises requests, eight workers may queue.
TIMEOUT_S = 60.0


def _segmented_cls() -> Any:
    from pyrualean.hosts.sam3_local import Segmented
    return Segmented




def _unpack_mask(packed: dict[str, Any]) -> np.ndarray:
    shape = tuple(int(v) for v in packed["shape"])
    bits = np.frombuffer(base64.b64decode(packed["bits"]), dtype=np.uint8)
    return np.unpackbits(bits)[: shape[0] * shape[1]].reshape(shape).astype(bool)


class Sam3Http:
    """A client of the server below, answering like ``LocalSam3.segment``."""

    def __init__(self, endpoint: str | None = None, timeout_s: float = TIMEOUT_S) -> None:
        endpoint = endpoint or DEFAULT_ENDPOINT
        if "://" not in endpoint:
            endpoint = "http://" + endpoint
        self.endpoint = endpoint.rstrip("/")
        self.timeout_s = float(timeout_s)

    def alive(self) -> bool:
        try:
            with urllib.request.urlopen(self.endpoint + "/health", timeout=5) as resp:
                return json.loads(resp.read()).get("ok") is True
        except (OSError, ValueError):
            return False

    def segment(
        self,
        image: Any,
        *,
        text_prompt: str | None = None,
        point: list[int] | None = None,
        min_score: float = 0.2,
        top_k: int = 1,
    ) -> Any:
        """``LocalSam3.segment``'s answer: the best mask.  With ``top_k`` > 1 and a text
        prompt, ``self.last_candidates`` also holds up to that many instances above
        ``min_score``, best first — one name can match several objects (measured: "orange
        juice bottle in the shopping basket" scores the bottle on the SHELF highest; the
        words that place it are not what SAM3 ranks by)."""

        segmented = _segmented_cls()
        pixels = np.ascontiguousarray(np.asarray(image)[..., :3].astype(np.uint8))
        self.last_candidates = []
        body = json.dumps(
            {
                "top_k": int(top_k),
                "shape": list(pixels.shape),
                "pixels": base64.b64encode(pixels.tobytes()).decode(),
                "text_prompt": text_prompt,
                "point": None if point is None else [int(point[0]), int(point[1])],
                "min_score": float(min_score),
            }
        ).encode()
        request = urllib.request.Request(
            self.endpoint + "/segment", data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as resp:
                answer = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            if exc.code == 400:
                raise ValueError(detail) from exc
            return segmented(False, reason=f"SAM3 server error {exc.code}: {detail}")
        except (OSError, ValueError) as exc:
            return segmented(False, reason=f"SAM3 server unreachable at {self.endpoint}: {exc}")
        mask = _unpack_mask(answer["mask"]) if answer.get("mask") else None
        self.last_candidates = [
            {"score": c["score"], "box": c.get("box"), "mask": _unpack_mask(c["mask"])}
            for c in answer.get("candidates") or []
        ]
        return segmented(
            bool(answer.get("found")),
            score=answer.get("score"),
            box=answer.get("box"),
            mask=mask,
            reason=answer.get("reason"),
        )





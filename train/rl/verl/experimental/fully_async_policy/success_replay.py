"""Persistent latest native-success carriers, replayed only into all-failed groups.

The stored carrier is the original pre-training DataProto, including multimodal
inputs, exact request spans, behaviour log probabilities and policy versions.
Only its group UID changes on replay. This is explicitly off-policy data.
"""

import copy
import fcntl
import hashlib
import json
import logging
import os
import pickle
import threading
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import ray.cloudpickle as cloudpickle

from .robot_identity import case_key, episode_identity

logger = logging.getLogger(__name__)
SCHEMA = "robot-success-replay/v1"


def _atomic_write(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


class SuccessReplay:
    def __init__(self, directory, fingerprint, starts, max_replays=0):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "latest-index.json"
        self.fingerprint = fingerprint
        self.starts = set(starts)
        self.max_replays = int(max_replays)
        if self.max_replays < 0:
            raise ValueError("Success replay max uses must be nonnegative")
        self.lock = threading.Lock()
        self._builder = None
        self.index = {}
        self._read_index()

    def _read_index(self):
        if self.path.exists():
            saved = json.loads(self.path.read_text())
            if saved["schema"] != SCHEMA:
                raise ValueError("Success replay schema mismatch")
            self.index = saved["entries"]

    @contextmanager
    def exclusive(self):
        # Also coordinate with the offline historical importer. Reloading under
        # this lock makes a newly imported index visible to an existing owner.
        with self.lock, (self.directory / ".index.lock").open("a+b") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                self._read_index()
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def import_descriptors(self, records):
        """Merge audited historical successes without overwriting newer live data."""
        count = 0
        with self.exclusive():
            for digest, record, descriptor in records:
                if record["created_ns"] <= self.index.get(digest, {}).get("created_ns", -1):
                    continue
                _atomic_write(self.directory / record["file"], cloudpickle.dumps(dict(
                    schema=SCHEMA, fingerprint=self.fingerprint, case=record["case"], historical=descriptor)))
                self.index[digest] = record
                count += 1
            self._flush()
        return count

    @classmethod
    def from_config(cls, config):
        if not config.async_training.get("success_replay_enable", False):
            return None
        if config.algorithm.adv_estimator != "robot_llm_gae" or config.actor_rollout_ref.rollout.n != 4:
            raise ValueError("Success replay requires Robot groups of exactly four trajectories")
        import pyarrow.parquet as pq
        from omegaconf import OmegaConf

        paths = config.data.train_files
        paths = [paths] if isinstance(paths, str) else list(paths)
        starts, digests = [], []
        for path in paths:
            digests.append(hashlib.sha256(Path(path).read_bytes()).hexdigest())
            for row in pq.read_table(path, columns=["extra_info"]).to_pylist():
                robot = row["extra_info"]["robot_episode"]
                cell = robot["cell"]
                starts.append(case_key(robot["robot"], cell))
        agents = OmegaConf.load(config.actor_rollout_ref.rollout.agent.agent_loop_config_path)
        # Record configuration provenance without restricting cache reuse.
        semantics = []
        for agent in agents:
            ep = agent.get("episode_config", {})
            semantics.append({k: OmegaConf.to_container(ep[k], resolve=True)
                              if OmegaConf.is_config(ep.get(k)) else ep.get(k)
                              for k in ("robot", "cell", "boot_options", "primitives", "max_turns", "budget_s",
                                        "guides", "feedback")})
            critic = agent.get("value_critic")
            semantics[-1]["critic_version"] = critic.get("version", "legacy") if critic else None
        identity = dict(schema=SCHEMA, model=config.actor_rollout_ref.model.path, starts=digests,
                        episodes=semantics, critic=config.algorithm.get("robot_value_critic_enable", True))
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        directory = config.async_training.get("success_replay_dir") or str(
            Path(config.trainer.default_local_dir).parent / "success-replay"
        )
        return cls(directory, fingerprint, starts, config.async_training.get("success_replay_max_uses", 8))

    def _case(self, group, i):
        root = Path(str(group.non_tensor_batch["robot_output"][i]))
        try:
            key, bank_hash, created = episode_identity(root)
        except ValueError as error:
            raise ValueError("Success replay received a non-training start") from error
        # Held-out/PRO validation states and unknown starts never enter this store.
        if key not in self.starts:
            raise ValueError("Success replay received a non-training start")
        case = dict(robot=key[0], suite=key[1], task=key[2], seed=key[3], bank_sha256=bank_hash)
        digest = hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()
        return digest, case, created

    def _flush(self):
        _atomic_write(self.path, json.dumps(dict(schema=SCHEMA, fingerprint=self.fingerprint,
                                                entries=self.index), sort_keys=True).encode())

    def process(self, group):
        """Called after scoring, before queue publication, by one rollouter owner."""
        with self.exclusive():
            meta = group.non_tensor_batch
            if len(group) != 4 or len(set(meta["uid"])) != 1:
                raise ValueError("Success replay needs one complete four-trajectory group")
            cases = [self._case(group, i) for i in range(4)]
            if len({x[0] for x in cases}) != 1:
                raise ValueError("Success replay group mixes different training starts")
            digest, case, _ = cases[0]
            native = np.array([bool(e.get("environment_success")) for e in meta["robot_episode"]])
            returns = np.array(meta["robot_return"], dtype=float)
            # Always populate the same fields, including on cache misses.
            if "robot_progress" in meta:
                meta["robot_fresh_progress"] = copy.deepcopy(meta["robot_progress"])
            meta["robot_fresh_return"] = returns.copy()
            meta["robot_fresh_success"] = native.copy()
            if "robot_outcome" in meta:
                meta["robot_fresh_outcome"] = np.asarray(meta["robot_outcome"], dtype=object).copy()
            meta["robot_fresh_generated_tokens"] = np.array([
                sum(len(q["token_ids"]) for q in qs) for qs in meta["robot_requests"]
            ])
            meta["robot_replay"] = np.zeros(4, dtype=bool)
            meta["robot_replay_source"] = np.full(4, "", dtype=object)
            meta["robot_replay_replaced_episode"] = np.full(4, "", dtype=object)
            meta["robot_replay_all_failed"] = np.full(4, not native.any(), dtype=bool)
            meta["robot_replay_hit"] = np.zeros(4, dtype=bool)
            meta["robot_replay_limited"] = np.zeros(4, dtype=bool)
            if native.any():
                i = max(np.flatnonzero(native), key=lambda i: cases[i][2])
                if returns[i] != 1.0:
                    raise ValueError("Native success must have return +1 before replay caching")
                created = cases[i][2]
                if created >= self.index.get(digest, {}).get("created_ns", -1):
                    row = copy.deepcopy(group[i:i + 1]).to("cpu")
                    # DataProto slicing shares meta_info, which is group-sized.
                    row.meta_info = copy.deepcopy(group.meta_info)
                    if "metrics" in row.meta_info:
                        row.meta_info["metrics"] = [row.meta_info["metrics"][i]]
                    record = dict(case=case, created_ns=created, episode=str(meta["robot_output"][i]),
                                  file=digest + ".pkl", replays=0)
                    _atomic_write(self.directory / record["file"], cloudpickle.dumps(
                        dict(schema=SCHEMA, fingerprint=self.fingerprint, case=case, row=row)))
                    self.index[digest] = record
                    self._flush()
                return group
            record = self.index.get(digest)
            if record is None:
                return group
            if self.max_replays and record["replays"] >= self.max_replays:
                meta["robot_replay_limited"][:] = True
                return group
            try:
                with (self.directory / record["file"]).open("rb") as handle:
                    cached = pickle.load(handle)
                if cached.get("schema") != SCHEMA or cached.get("case") != case:
                    raise ValueError("Invalid replay artifact identity")
                if "row" not in cached and "historical" in cached:
                    from verl.experimental.fully_async_policy.success_rebuild import HistoricalCarrierBuilder

                    descriptor = cached["historical"]
                    if self._builder is None:
                        self._builder = HistoricalCarrierBuilder(descriptor["model_path"],
                                                                 descriptor.get("mm_processor_kwargs"))
                    cached["row"] = self._builder.build(descriptor)
                    _atomic_write(self.directory / record["file"], cloudpickle.dumps(cached))
                row = cached["row"]
                if (cached["schema"] != SCHEMA or cached["case"] != case or len(row) != 1
                        or not row.non_tensor_batch["robot_episode"][0].get("environment_success")
                        or float(row.non_tensor_batch["robot_return"][0]) != 1.0):
                    raise ValueError("Invalid native-success carrier")
                if set(row.batch.keys()) != set(group.batch.keys()) or any(
                    row.batch[k].shape[1:] != group.batch[k].shape[1:] for k in group.batch.keys()
                ):
                    raise ValueError("Replay tensor schema/length differs from current rollout")
            except (OSError, ValueError, KeyError, EOFError, RuntimeError, pickle.UnpicklingError) as error:
                logger.warning("Skipping unusable success replay %s: %s", digest, error)
                return group
            # Replace exactly the last failed trajectory. Preserve the current UID
            # and fresh-sampling diagnostics; all request/token data stays original.
            i = 3
            original = str(meta["robot_output"][i])
            for key in group.batch.keys():
                group.batch[key][i] = row.batch[key][0]
            protected = {"uid"} | {k for k in set(meta) | set(row.non_tensor_batch)
                                    if k.startswith(("robot_fresh_", "robot_replay", "difficulty_"))}
            # Current scoring costs belong to the four newly sampled episodes,
            # even though one is discarded from the training objective.
            protected |= {"robot_value_queue_s", "robot_value_review_s",
                          "robot_value_join_wait_s", "robot_value_early_submitted"}
            for key in (set(meta) | set(row.non_tensor_batch)) - protected:
                # Historical records may predate optional diagnostic fields.
                # Preserve fresh diagnostics rather than introducing None into
                # numeric metric arrays. All training-critical fields are stored.
                if key not in row.non_tensor_batch:
                    continue
                if key not in meta:
                    meta[key] = np.full(4, None, dtype=object)
                elif not meta[key].flags.writeable:
                    # Ray's zero-copy NumPy buffers are read-only. Own the
                    # destination before replacing a row; keep shared inputs intact.
                    meta[key] = meta[key].copy()
                meta[key][i] = copy.deepcopy(row.non_tensor_batch[key][0])
            meta["robot_replay"][i] = True
            meta["robot_replay_source"][i] = str(self.directory / record["file"])
            meta["robot_replay_replaced_episode"][i] = original
            meta["robot_replay_hit"][:] = True
            record["replays"] += 1
            self._flush()
            logger.info("Success replay: %s replaces %s in %s", record["episode"], original, meta["uid"][0])
            return group

"""Native-outcome curriculum for fixed start banks; independent of policy loss.

Quotas apply to dispatch windows, not completion order. Only fresh, confirmed
training outcomes update difficulty. Replaying a success never updates statistics.
"""

import copy
import hashlib
import json
import logging
import math
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .robot_progress import task_key, task_success_metrics
from .robot_identity import case_key, episode_identity

logger = logging.getLogger(__name__)
SCHEMA = "robot-difficulty/v1"
CATEGORIES = ("easy", "middle", "hard_recovery", "hard_unseen", "explore")


def semantics(ep):
    # Endpoint hosts, output paths, and RSS protection do not change task identity.
    boot = ep.get("boot_options", {})
    return dict(robot=ep.get("robot", "libero"), primitives=ep.get("primitives", "no-vla"),
                no_vla=boot.get("no_vla", True), sam3=bool(boot.get("sam3_endpoint")),
                max_turns=ep.get("max_turns", 40), budget_s=ep.get("budget_s", 1200),
                max_episode_steps=ep.get("cell", {}).get("max_episode_steps"),
                guides=ep.get("guides"), feedback=ep.get("feedback"))


def empty_stats():
    return dict(success=0.0, trials=0.0, count=0, ever=False, fast=None, slow=None)


def add_outcome(st, success, half_life):
    decay = 0.5 ** (1.0 / half_life)
    st["success"] = decay * st["success"] + int(success)
    st["trials"] = decay * st["trials"] + 1
    st["count"] += 1
    st["ever"] |= success
    for name, alpha in (("fast", 0.2), ("slow", 0.04)):
        st[name] = float(success) if st[name] is None else (1 - alpha) * st[name] + alpha * success


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


class DifficultyStarts:
    def __init__(self, keys, *, seed=17, window=64, ratios=(0.125, 0.625, 0.0625, 0.0625, 0.125),
                 low=0.2, high=0.8, prior_strength=8.0, fingerprint=None):
        self.keys = [tuple(key) for key in keys]
        if not self.keys or len(set(self.keys)) != len(self.keys):
            raise ValueError("Difficulty sampling needs unique, nonempty start keys")
        if (window < 1 or len(ratios) != 5 or any(not math.isfinite(x) or x < 0 for x in ratios)
                or not math.isclose(sum(ratios), 1.0) or not 0 <= low < high <= 1
                or not math.isfinite(prior_strength) or prior_strength <= 0):
            raise ValueError("Invalid difficulty window, ratios, thresholds or prior")
        self.window, self.ratios = int(window), tuple(ratios)
        self.low, self.high, self.prior_strength = low, high, prior_strength
        identity = dict(keys=self.keys, window=window, ratios=ratios, low=low, high=high,
                        prior_strength=prior_strength, context=fingerprint)
        self.fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.rng = random.Random(seed)
        self.index = {key: i for i, key in enumerate(self.keys)}
        self.stats = [empty_stats() for _ in keys]
        self.tasks = {key[:3]: empty_stats() for key in self.keys}
        self.global_prior = 0.5
        self.seen = set()
        self.last_sampled = [-1] * len(keys)
        self.draws = 0
        self.slots = []
        self.used = set()
        self.last_draw = None
        self.dispatched = Counter()
        self.completed = Counter()
        self.fallbacks = 0
        self.initial_report = {}
        self.progress_recent = []

    def estimate(self, i):
        st, task = self.stats[i], self.tasks[self.keys[i][:3]]
        prior = (task["success"] + 4 * self.global_prior) / (task["trials"] + 4)
        return (st["success"] + self.prior_strength * prior) / (st["trials"] + self.prior_strength)

    def category(self, i):
        p = self.estimate(i)
        if p >= self.high:
            return "easy"
        if p < self.low:
            return "hard_recovery" if self.stats[i]["ever"] else "hard_unseen"
        return "middle"

    def _new_window(self):
        sizes = [int(self.window * p) for p in self.ratios]
        order = sorted(range(5), key=lambda i: self.window * self.ratios[i] - sizes[i], reverse=True)
        for i in order[:self.window - sum(sizes)]:
            sizes[i] += 1
        self.slots = [category for category, n in zip(CATEGORIES, sizes, strict=True) for _ in range(n)]
        self.rng.shuffle(self.slots)
        self.used.clear()

    def next_index(self):
        if not self.slots:
            self._new_window()
        requested = self.slots.pop()
        available = [i for i in range(len(self.keys)) if i not in self.used]
        if not available:  # Small banks: no repeat until every start was drawn.
            self.used.clear()
            available = list(range(len(self.keys)))
        if requested == "explore":
            # Oldest sampled first, random tie-breaking. Unknown starts get coverage.
            oldest = min(self.last_sampled[i] for i in available)
            candidates = [i for i in available if self.last_sampled[i] == oldest]
        else:
            candidates = [i for i in available if self.category(i) == requested]
        fallback = not candidates
        if fallback:
            candidates = available
            self.fallbacks += 1
        # Balance task coverage within a bucket, then favour learning progress/age.
        buckets = defaultdict(list)
        for i in candidates:
            buckets[self.keys[i][:3]].append(i)
        task = self.rng.choice(sorted(buckets))
        candidates = buckets[task]
        weights = []
        for i in candidates:
            st = self.stats[i]
            progress = abs((st["fast"] or 0) - (st["slow"] or 0))
            age = min(4, (self.draws - self.last_sampled[i]) / self.window)
            weights.append(1 + 2 * progress + age)
        i = self.rng.choices(candidates, weights=weights, k=1)[0]
        actual = "explore" if requested == "explore" else self.category(i)
        self.last_draw = dict(index=i, bucket=actual, requested=requested,
                              p=self.estimate(i), fallback=fallback)
        self.used.add(i)
        self.last_sampled[i] = self.draws
        self.draws += 1
        self.dispatched[actual] += 1
        return i

    def observe(self, key, success, episode_id):
        if type(success) is not bool or key not in self.index or episode_id in self.seen:
            return False
        self.seen.add(episode_id)
        i = self.index[key]
        add_outcome(self.stats[i], success, 32)
        add_outcome(self.tasks[key[:3]], success, 512)
        self.progress_recent.append((key[:3], success))
        self.progress_recent = self.progress_recent[-4096:]
        return True

    def update_from_batch(self, batch, tag):
        meta = batch.non_tensor_batch
        for root, episode in zip(meta["robot_output"], meta["robot_episode"], strict=True):
            if episode.get("environment_state_confirmed") is False:
                continue
            path = Path(str(root))
            try:
                key, _, _ = episode_identity(path)
            except ValueError:
                continue
            self.observe(key, episode.get("environment_success"), path.name)
        self.completed[tag["bucket"]] += 1

    def bootstrap(self, history_dirs, signatures, *, workers=8, task_prior=False):
        """Read native episode receipts, never training/replay batch rewards."""
        roots = set()
        for directory in history_dirs:
            directory = Path(directory)
            if (directory / "episodes").is_dir():
                roots.add(directory.resolve())
            roots.update(p.parent.resolve() for p in directory.glob("*/episodes") if p.is_dir())
        paths = sorted({p.resolve() for run in roots for p in (run / "episodes").glob("episode-*")})
        # Historical evaluation seeds must never initialize training difficulty.
        historical_starts = {}
        if task_prior:
            import pyarrow.parquet as pq

            for run in roots:
                starts = set()
                for file in (run / "data").glob("train.parquet"):
                    for row in pq.read_table(file, columns=["extra_info"]).to_pylist():
                        robot = row["extra_info"]["robot_episode"]
                        starts.add(case_key(robot["robot"], robot["cell"]))
                historical_starts[run] = starts
        rejected = Counter()

        def read(path):
            try:
                outcome = json.loads((path / "episode-result.json").read_text())
                ep = json.loads((path / "episode-config.json").read_text())
                if (type(outcome.get("environment_success")) is not bool
                        or outcome.get("environment_state_confirmed") is False):
                    return "unconfirmed_or_validation", None
                try:
                    key, _, _ = episode_identity(path, ep)
                except ValueError:
                    return "unconfirmed_or_validation", None
                if task_prior:
                    # Pool historical seeds/suites by task name. Budgets may differ.
                    known_task = any(k[0] == key[0] and k[2] == key[2] for k in self.tasks)
                    if not known_task or key not in historical_starts.get(path.parent.parent, set()):
                        return "unconfirmed_or_validation", None
                elif key not in self.index or semantics(ep) not in signatures:
                    return "different_start_or_environment", None
                return "accepted", (key, outcome["environment_success"], path.name,
                                     (path / "episode-result.json").stat().st_mtime_ns)
            except (OSError, ValueError, KeyError, TypeError):
                return "missing_or_invalid_receipt", None

        records = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for reason, record in executor.map(read, paths):
                if record is None:
                    rejected[reason] += 1
                else:
                    records.append(record)
        # File completion order cannot change bootstrap decay.
        records.sort(key=lambda r: (r[3], r[2]))
        self.global_prior = (sum(r[1] for r in records) + 1) / (len(records) + 2)
        if task_prior:
            pooled = defaultdict(lambda: [0, 0])
            for key, success, episode_id, _ in records:
                pooled[(key[0], key[2])][0] += int(success)
                pooled[(key[0], key[2])][1] += 1
                self.seen.add(episode_id)
            for key, st in self.tasks.items():
                successes, trials = pooled[(key[0], key[2])]
                st.update(success=float(successes), trials=float(trials), count=trials, ever=successes > 0)
        else:
            for key, success, episode_id, _ in records:
                self.observe(key, success, episode_id)
        self.initial_report = dict(history_dirs=[str(p) for p in history_dirs],
                                   accepted=len(self.seen), rejected=dict(rejected),
                                   starts_with_history=sum(st["count"] > 0 for st in self.stats),
                                   total_starts=len(self.keys), global_prior=self.global_prior,
                                   task_prior=task_prior, tasks_with_history=sum(st["count"] > 0 for st in self.tasks.values()))
        return self.initial_report

    def write_initial_rates(self, path):
        atomic_json(Path(path), dict(schema=SCHEMA, fingerprint=self.fingerprint,
                    report=self.initial_report, starts=[dict(
                        robot=key[0], suite=key[1], task=key[2], seed=key[3],
                        initial_success_rate=self.estimate(i), observations=self.stats[i]["count"],
                        ever_success=self.stats[i]["ever"], bucket=self.category(i),
                        source="start+task" if self.stats[i]["count"] else
                        ("task" if self.tasks[key[:3]]["count"] else "global"))
                        for i, key in enumerate(self.keys)]))

    def get_metrics(self):
        counts = Counter(self.category(i) for i in range(len(self.keys)))
        metrics = {f"difficulty/pool/{k}": counts[k] for k in CATEGORIES if k != "explore"}
        for k in CATEGORIES:
            metrics[f"difficulty/dispatched/{k}"] = self.dispatched[k]
            metrics[f"difficulty/completed/{k}"] = self.completed[k]
        metrics.update({"difficulty/quota_fallbacks": self.fallbacks,
                        "difficulty/observations": len(self.seen),
                        "difficulty/unseen_starts": sum(st["count"] == 0 for st in self.stats)})
        metrics.update({
            "progress/tasks/total": len(self.tasks),
            "progress/tasks/ever_succeeded": sum(st["ever"] for st in self.tasks.values()),
            "progress/tasks/never_succeeded": sum(not st["ever"] for st in self.tasks.values()),
            "progress/tasks/untried": sum(st["count"] == 0 for st in self.tasks.values()),
            "progress/tasks/tried_never_succeeded": sum(st["count"] > 0 and not st["ever"]
                                                        for st in self.tasks.values()),
            "progress/starts/total": len(self.stats),
            "progress/starts/ever_succeeded": sum(st["ever"] for st in self.stats),
            "progress/starts/never_succeeded": sum(not st["ever"] for st in self.stats),
            "progress/starts/untried": sum(st["count"] == 0 for st in self.stats),
            "progress/recent/episodes": len(self.progress_recent),
            "progress/recent/window_capacity": 4096,
        })
        def name(key):
            return task_key(dict(robot=key[0], cell=dict(suite=key[1], task=key[2])))
        metrics.update(task_success_metrics([name(k) for k, _ in self.progress_recent],
                                           [s for _, s in self.progress_recent], prefix="progress/recent"))
        return metrics

    def state_dict(self):
        return dict(schema=SCHEMA, fingerprint=self.fingerprint,
                    state=copy.deepcopy({k: getattr(self, k) for k in (
                        "stats", "tasks", "seen", "last_sampled", "draws", "slots", "used",
                        "last_draw", "dispatched", "completed", "fallbacks", "global_prior", "initial_report",
                        "progress_recent")}),
                    rng=self.rng.getstate())

    def load_state_dict(self, saved):
        if saved.get("schema") != SCHEMA:
            # Old uniform sampler has no native difficulty observations. Bootstrap
            # supplied the new state; retain it while the model resumes normally.
            if saved.get("schema") == "robot-pyrua/v1":
                logger.warning("Uniform sampler checkpoint migrated to historical difficulty initialization")
                return
            raise ValueError("Unknown difficulty sampler checkpoint schema")
        # Fingerprints are provenance only; configuration changes may resume this state.
        for key, value in copy.deepcopy(saved["state"]).items():
            setattr(self, key, value)
        self.rng.setstate(saved["rng"])

    @classmethod
    def from_config(cls, config, dataset):
        from omegaconf import OmegaConf

        cfg = config.async_training.get("difficulty", {})
        rows = dataset.dataframe["extra_info"]
        keys = [case_key(row["robot_episode"]["robot"], row["robot_episode"]["cell"]) for row in rows]
        if any(key[0] not in ("libero", "robotwin") for key in keys):
            raise ValueError("Difficulty sampling supports LIBERO and RoboTwin")
        agents = OmegaConf.load(config.actor_rollout_ref.rollout.agent.agent_loop_config_path)
        signatures = [semantics(OmegaConf.to_container(a.episode_config, resolve=True)) for a in agents]
        window = int(cfg.get("window_groups", config.data.train_batch_size or
                                config.actor_rollout_ref.actor.ppo_mini_batch_size * config.async_training.require_batches))
        sampler = cls(keys, seed=int(config.data.get("seed", 17)), window=window,
                      ratios=tuple(cfg.get("ratios", (0.125, 0.625, 0.0625, 0.0625, 0.125))),
                      low=float(cfg.get("low", 0.2)), high=float(cfg.get("high", 0.8)),
                      prior_strength=float(cfg.get("prior_strength", 8)),
                      fingerprint=dict(model=config.actor_rollout_ref.model.path, environment=signatures))
        run_dir = Path(config.trainer.default_local_dir).parent
        history = cfg.get("history_dirs") or [str(run_dir)]
        if isinstance(history, str):
            history = [history]
        for directory in history:
            if not Path(directory).is_dir():
                raise FileNotFoundError(f"Difficulty history directory does not exist: {directory}")
        report = sampler.bootstrap(history, signatures, task_prior=cfg.get("history_task_prior", False))
        sampler.write_initial_rates(run_dir / "difficulty-initial-rates.json")
        logger.warning("Difficulty historical initialization: %s", report)
        return sampler

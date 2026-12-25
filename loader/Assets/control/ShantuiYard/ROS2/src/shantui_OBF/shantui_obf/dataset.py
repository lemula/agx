"""Simulation log extraction and fixed-rate OBF trajectory storage."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import OBFConfig
from .signals import ObservationEncoder


ACTIVE_STAGES = frozenset(("Approach", "Probe", "Cut", "Fill", "Breakout"))


@dataclass
class Trajectory:
    observations: np.ndarray
    actions: np.ndarray
    final_mass_kg: float
    source: str = ""

    def __post_init__(self):
        if self.observations.ndim != 2 or self.observations.shape[1] != 6:
            raise ValueError("observations must have shape [time, 6]")
        if self.actions.shape != (self.observations.shape[0], 3):
            raise ValueError("actions must have shape [time, 3]")


def _float(row: dict[str, str], key: str, default: float = 0.) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def _raw_observation(row: dict[str, str]) -> np.ndarray:
    curl_force = _float(row, "curl_n", _float(row, "left_n"))
    lift_force = .5 * (_float(row, "left_n") + _float(row, "right_n"))
    speed = _float(row, "speed")
    wheel = _float(row, "wheel_speed", np.nan)
    if not np.isfinite(wheel):
        slip = np.clip(_float(row, "slip"), 0., .95)
        wheel = speed / max(.05, 1. - slip)
    return np.asarray((_float(row, "curl"), _float(row, "lift"), curl_force,
                       lift_force, speed, wheel), dtype=np.float32)


def _split_rows(rows: list[dict[str, str]]) -> list[tuple[list[dict[str, str]], float]]:
    """Extract one loading segment and its measured final bucket mass per cycle."""
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row.get("cycle", "0"), []).append(row)
    segments = []
    for cycle, cycle_rows in sorted(grouped.items(), key=lambda item: int(item[0])):
        active = [r for r in cycle_rows if r.get("stage") in ACTIVE_STAGES]
        if len(active) < 4:
            continue
        # The mass in the Weigh stage is the physical bucket mass before it is
        # emptied.  Fall back to the largest logged bucket mass for old logs.
        weigh = [r for r in cycle_rows if r.get("stage") == "Weigh"]
        mass_rows = weigh or cycle_rows
        mass = max((_float(r, "bucket_kg") for r in mass_rows), default=0.)
        segments.append((active, mass))
    return segments


def _resample(rows: list[dict[str, str]], config: OBFConfig) -> tuple[np.ndarray, np.ndarray]:
    time = np.asarray([_float(r, "tick") * .01 for r in rows], dtype=np.float64)
    time -= time[0]
    keep = np.concatenate(([True], np.diff(time) > 1e-9))
    time, rows = time[keep], [r for r, k in zip(rows, keep) if k]
    raw = np.asarray([_raw_observation(r) for r in rows], dtype=np.float32)
    if len(rows) < 2 or time[-1] <= 0.:
        return raw, np.zeros((len(raw), 3), dtype=np.float32)
    target = np.arange(0., time[-1] + config.dt * .5, config.dt)
    values = np.vstack([np.interp(target, time, raw[:, i]) for i in range(6)]).T.astype(np.float32)
    # Existing Unity logs contain the speed command.  Electric-cylinder
    # actions are reconstructed from measured stroke rates, then normalized.
    speed = np.asarray([_float(r, "cmd", _float(r, "speed")) for r in rows], dtype=np.float32)
    command_speed = np.interp(target, time, speed)
    lift_rate = np.gradient(values[:, 1], config.dt)
    curl_rate = np.gradient(values[:, 0], config.dt)
    actions = np.column_stack((curl_rate / config.curl_rate_mps,
                               lift_rate / config.lift_rate_mps,
                               command_speed / config.command_speed_limit_mps))
    # World-model features use the same bounded encoding as the runtime
    # controller.  Actions remain in the paper's normalized convention.
    encoder = ObservationEncoder(config)
    encoded = np.asarray([encoder.encode(row) for row in values], dtype=np.float32)
    return encoded, np.clip(actions, -1., 1.).astype(np.float32)


def load_csv(path: str | Path, config: OBFConfig | None = None) -> list[Trajectory]:
    config = config or OBFConfig()
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    return [Trajectory(*_resample(active, config), final_mass_kg=mass,
                       source=str(path)) for active, mass in _split_rows(rows)]


def load_paths(paths: list[str | Path], config: OBFConfig | None = None) -> list[Trajectory]:
    trajectories = []
    for path in paths:
        trajectories.extend(load_csv(path, config))
    if not trajectories:
        raise ValueError("No usable OBF loading trajectories found")
    return trajectories


def save_dataset(trajectories: list[Trajectory], path: str | Path,
                 config: OBFConfig | None = None) -> Path:
    config = config or OBFConfig()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"count": np.asarray([len(t.observations) for t in trajectories], dtype=np.int32),
              "masses": np.asarray([t.final_mass_kg for t in trajectories], dtype=np.float32)}
    for i, trajectory in enumerate(trajectories):
        arrays[f"obs_{i}"] = trajectory.observations.astype(np.float32)
        arrays[f"act_{i}"] = trajectory.actions.astype(np.float32)
    np.savez_compressed(output, **arrays)
    metadata = {"dt": config.dt, "target_mass_kg": config.target_mass_kg,
                "episodes": len(trajectories), "sources": [t.source for t in trajectories]}
    output.with_suffix(output.suffix + ".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return output


def load_dataset(path: str | Path) -> list[Trajectory]:
    with np.load(path, allow_pickle=False) as data:
        count = int(len(data["masses"]))
        return [Trajectory(data[f"obs_{i}"], data[f"act_{i}"], float(data["masses"][i]))
                for i in range(count)]

"""Sensor-only trajectories and independent direct input switches for DeepBlind."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "go2-deepblind-command-20261205"
sys.path.insert(0, str(PREVIOUS))
import envrun
from bank import Bank, FLAGS, motion_maps, predictor
from data import baseline
from geometry import pose_maps

ARMS = {
    "rgb": (False, False, False),
    "path": (True, False, False),
    "path_commands": (True, True, False),
    "path_sensors": (True, False, True),
    "full": (True, True, True),
}
IDENTITY = np.tile(np.eye(3, dtype=np.float32), (9, 1, 1))

def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

class Inputs:
    def __init__(self, split):
        if split not in ("train", "validation"):
            raise ValueError(f"unregistered study split: {split}")
        self.bank = Bank(split)
        self.routes = self.bank.routes
        self.hard = self.bank.hard
        self.keys = self.bank.keys
        self.paths = []
        self.sensors = []
        self.commands = []
        sm, sd, cm, cd = self.bank.stats
        for route in self.routes:
            self.paths.append(route.guides("feature", FLAGS["off"]))
            self.sensors.append(np.clip((route.s-sm)/sd, -8, 8).astype("f4"))
            self.commands.append(np.clip((route.c-cm)/cd, -8, 8).astype("f4"))

    def sample(self, rng, size, side):
        picks = []
        for _ in range(size):
            keys = self.hard if rng.random() < .65 else self.keys
            i, j = keys[rng.integers(len(keys))]
            h, w = self.routes[i].x.shape[1:3]
            x = 2 * rng.integers((w-side)//2 + 1)
            y = 2 * rng.integers((h-side)//2 + 1)
            picks.append((i, j, x, y))
        return picks

    def batch(self, picks, arm, side=None, device="cuda", dropout=None):
        use_p, use_c, use_s = ARMS[arm]
        frames, refs, paths, sensors, cmds, offsets = [], [], [], [], [], []
        for index, (i, j, x, y) in enumerate(picks):
            route = self.routes[i]
            ys = slice(y, y+side if side else None)
            xs = slice(x, x+side if side else None)
            frames.append(route.x[j, ys, xs])
            refs.append(route.y[j, ys, xs])
            keep = (True, True, True) if dropout is None else dropout[index]
            paths.append(self.paths[i][j] if use_p and keep[0] else IDENTITY)
            sensors.append(self.sensors[i][j] if use_s and keep[2] else np.zeros((10,50), "f4"))
            cmds.append(self.commands[i][j] if use_c and keep[1] else np.zeros((10,21), "f4"))
            offsets.append((x, y))
        def tensor(items):
            return torch.as_tensor(np.asarray(items), device=device, dtype=torch.float32)
        def rgb(items):
            return tensor(items).permute(0,3,1,2).div_(255)
        return (rgb(frames), tensor(offsets), tensor(paths), tensor(sensors), tensor(cmds)), rgb(refs)

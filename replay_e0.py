"""Replay the frozen SFYG S1 estimator on a captured Isaac Lab reference archive."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
import torch
from torch import nn


STUDENT_SHA = "39857ddb60e5d266a6d0491c80c9f439679aa6ebabd76acd6ce757ebd38050fc"
SCALE = np.array([40, 40, 10], dtype=np.float64)


def load_estimator(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != STUDENT_SHA:
        raise ValueError("Unexpected frozen Student checkpoint")
    policy = torch.load(path, map_location="cpu", weights_only=True)["policy"]
    model = nn.Sequential(nn.Linear(144, 128), nn.ELU(), nn.Linear(128, 128),
                          nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 3))
    prefix = "estimator.network."
    model.load_state_dict({k[len(prefix):]: v for k, v in policy.items() if k.startswith(prefix)})
    return model.eval()


def vector(row, name, size):
    value = np.asarray(row[name], dtype=np.float32)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"Invalid {name} at tick {row['tick']}")
    return value


def replay(archive, checkpoint):
    model = load_estimator(checkpoint)
    histories, counts = {}, Counter()
    inputs, estimates, labels, forces = [], [], [], []
    input_max = target_max = 0.
    with tarfile.open(archive) as bundle:
        meta = json.load(bundle.extractfile("provenance.json"))
        if meta["weights"]["student_checkpoint"]["sha256"] != STUDENT_SHA:
            raise ValueError("Reference archive specifies a different checkpoint")
        args = json.load(bundle.extractfile("capture/run.json"))["arguments"]
        expected = {(f, e, i) for f in args["forces"] for e in range(args["episodes"])
                    for i in range(args["num_envs"])}
        for line in bundle.extractfile("capture/steps.jsonl"):
            row = json.loads(line)
            key = row["force_n"], row["episode"], row["environment"]
            tick = counts[key]
            if row["tick"] != tick or row["reset_frame"] != (tick == 0):
                raise ValueError(f"Non-contiguous trajectory {key} at {tick}")
            nominal = vector(row, "nominal_arm_rad", 6)
            target = vector(row, "pre_drive_target_rad", 6) - nominal
            q = vector(row, "pre_arm_position_rad", 6) - nominal
            dq = vector(row, "pre_arm_velocity_rad_s", 6)
            if tick == 0:
                histories[key] = np.zeros((8, 18), dtype=np.float32)
            else:
                target_max = max(target_max, float(np.abs(target).max()))
                history = histories[key]
                history[:-1] = history[1:]
                history[-1] = np.concatenate((q, dq, target))
            flat = histories[key].flatten()
            input_max = max(input_max, float(np.abs(flat - vector(row, "pre_estimator_input", 144)).max()))
            inputs.append(flat)
            estimates.append(vector(row, "pre_action_estimate", 3))
            labels.append(vector(row, "pre_action_reference", 3))
            forces.append(key[0])
            counts[key] += 1
    if not expected or set(counts) != expected:
        raise ValueError("Missing or unexpected trajectories")
    with torch.inference_mode():
        prediction = model(torch.from_numpy(np.stack(inputs))).numpy()
    delta = np.abs(prediction.astype(np.float64) - estimates)
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite estimator output")
    print("trajectory lengths:", sorted(counts.items()))
    print("frames:", len(inputs), "input max abs:", input_max, "non-reset target offset max:", target_max)
    for f in sorted(set(forces)):
        mask = np.asarray(forces) == f
        rmse = np.sqrt(np.mean(((prediction[mask] - np.asarray(labels)[mask]) * SCALE) ** 2, axis=0))
        print(f"{f:g} N: normalized max {delta[mask].max(axis=0)}, "
              f"physical max {delta[mask].max(axis=0) * SCALE}, pooled label RMSE {rmse}")
    if input_max != 0 or delta.max() > 1e-6:
        raise SystemExit("Replay exceeds input/output tolerances (0 / 1e-6 normalized)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    replay(args.archive, args.checkpoint)

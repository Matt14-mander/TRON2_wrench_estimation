"""Run on the Isaac Lab host in the limx environment after the fixed-arm capture."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"Unexpected reference source near {old!r}")
    return text.replace(old, new)


def instrument(src):
    scripts = src / "scripts/rsl_rl"
    env = scripts / "sfyg_teacher_env.py"
    code = env.read_text()
    code = replace_once(code, "self.raw = torch.zeros", "self.interval_target = self.nominal.clone()\n        self.raw = torch.zeros")
    # Compute once per control interval. PhysX receives the same setpoint on every substep.
    code = replace_once(code, "self.previous.copy_(self.raw)", """self.interval_target.copy_(self.nominal)
        t = self.time()
        phase = (t - 1.).clamp(0., 4.) * (math.pi / 2.)
        self.interval_target[:, 0] += 0.04 * (1. - torch.cos(phase))
        self.previous.copy_(self.raw)""")
    code = replace_once(code, "set_joint_position_target(self.nominal,", "set_joint_position_target(self.interval_target,")
    code = replace_once(code, "for history in (self.low_history", "self.interval_target[ids] = self.nominal[ids]\n        for history in (self.low_history")
    code = replace_once(code, "torch.zeros_like(self.nominal[:,:6])),-1)", "self.interval_target[:,:6]-self.nominal[:,:6]),-1)")
    compile(code, str(env), "exec")
    env.write_text(code)
    entry = scripts / "train_sfyg_student.py"
    code = replace_once(entry.read_text(), "cfg = TeacherEnvCfg()", """cfg = TeacherEnvCfg()
    from isaaclab.sim import ArticulationRootPropertiesCfg
    if cfg.scene.robot.spawn.articulation_props is None:
        cfg.scene.robot.spawn.articulation_props = ArticulationRootPropertiesCfg()
    cfg.scene.robot.spawn.articulation_props.fix_root_link = True""")
    code = replace_once(code, "low_hash = fingerprint(term.low)", """if not term._asset.is_fixed_base:
            raise RuntimeError("PhysX articulation root is not fixed")
        low_hash = fingerprint(term.low)""")
    compile(code, str(entry), "exec")
    entry.write_text(code)


def validate(out):
    tracks = {}
    with (out / "steps.jsonl").open() as stream:
        for line in stream:
            r = json.loads(line)
            key = r["force_n"], r["episode"], r["environment"]
            samples = tracks.setdefault(key, [])
            tick = len(samples)
            if tick != r["tick"] or r["reset_frame"] != (tick == 0):
                raise ValueError(f"Discontinuous trace at {key}, {tick}")
            for name, width in (("pre_estimator_input", 144), ("pre_action_estimate", 3),
                                ("pre_action_reference", 3), ("pre_arm_position_rad", 6),
                                ("pre_arm_velocity_rad_s", 6), ("nominal_arm_rad", 6),
                                ("pre_drive_target_rad", 6)):
                if len(r[name]) != width or not all(map(math.isfinite, r[name])):
                    raise ValueError(f"Invalid {name} at {key}, {tick}")
            target = r["pre_drive_target_rad"][0] - r["nominal_arm_rad"][0]
            if tick:
                # Independent analytical value for the preceding interval, including both holds.
                prev_time = samples[-1][0]
                phase = max(0., min(4., prev_time - 1.)) * math.pi / 2
                expected = .04 * (1 - math.cos(phase))
                if abs(target - expected) > 2e-6:
                    raise ValueError(f"Previous setpoint mismatch at {key}, {tick}: {target} / {expected}")
            samples.append((r["action_time_s"], target, r["pre_arm_position_rad"][0],
                            40 * r["pre_action_reference"][0]))
    expected_keys = {(f, e, i) for f in (0, 4) for e in range(2) for i in range(4)}
    reports = json.loads((out / "evaluation.json").read_text())["reports"]
    if set(tracks) != expected_keys or len(reports) != 16 or not all(r["completed"] for r in reports):
        raise ValueError("Incomplete capture")
    for key, samples in tracks.items():
        times, targets, positions, fx = zip(*samples[1:])
        if (times[-1] < 5.1 or max(targets) < .079 or abs(targets[-1]) > 2e-6
                or max(positions) - min(positions) < .005 or abs(max(fx) - key[0]) > .001):
            raise ValueError(f"Missing motion, reversal, final hold or requested force at {key}")
    return sum(map(len, tracks.values()))


def main():
    home = Path.home()
    original = home / "e0_reference_Jz1K8ntP"
    repo = home / "workspace/isaaclab_tron2/TRON2_WholeBody_LAB"
    meta = json.loads((original / "provenance.json").read_text())
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    student_sha = "39857ddb60e5d266a6d0491c80c9f439679aa6ebabd76acd6ce757ebd38050fc"
    if meta["weights"]["student_checkpoint"]["sha256"] != student_sha:
        raise ValueError("Unexpected frozen checkpoint")
    for weight in meta["weights"].values():
        if digest(Path(weight["path"])) != weight["sha256"]:
            raise ValueError(f"Checkpoint mismatch: {weight['path']}")
    work = Path(tempfile.mkdtemp(prefix="e0_reversal_", dir=home))
    print(f"Working directory: {work}", flush=True)
    src = work / "source"
    shutil.copytree(original / "source", src, symlinks=True)
    scripts = src / "scripts/rsl_rl"
    entry = scripts / "train_sfyg_student.py"
    envfile = scripts / "sfyg_teacher_env.py"
    oldrun = json.loads((Path(meta["original_run"]) / "eval/run.json").read_text())
    if (digest(entry) != meta["capture_entry_sha256"] or
            digest(envfile) != oldrun["sources"]["scripts/rsl_rl/sfyg_teacher_env.py"]):
        raise ValueError("Starting source differs from the fixed-arm reference")
    if not (src / "robot_description/tron2/SFYG_TRON2A/usd/robot.usd").is_file():
        raise FileNotFoundError("Missing robot description in reference source")
    instrument(src)
    meta.update(parent_capture_entry_sha256=meta["capture_entry_sha256"],
                capture_entry_sha256=digest(entry), capture_env_sha256=digest(envfile),
                condition="fixed articulation root; joint 1 smooth 0 to +0.08 rad and back, t=1..5 s",
                target_semantics="commanded drive setpoint before any internal actuator delay")
    (work / "provenance.json").write_text(json.dumps(meta, indent=2))
    git_dir = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--absolute-git-dir"], text=True).strip()
    out = work / "capture"
    cmd = [sys.executable, "-u", str(entry), "--mode", "eval", "--headless", "--device", "cuda:0",
           "--kit_args=--/renderer/multiGpu/enabled=false", "--controllers", "student",
           "--forces", "0", "4", "--episodes", "2", "--num_envs", "4", "--seed", "42",
           "--output_dir", str(out)]
    for key, value in meta["weights"].items():
        cmd.extend(["--" + key, value["path"]])
    with (work / "capture.log").open("w") as log:
        with subprocess.Popen(cmd, cwd=src, env=dict(os.environ, GIT_DIR=git_dir, GIT_WORK_TREE=str(src)),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace") as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
            if proc.wait():
                raise SystemExit(f"Capture failed; see {log.name}")
    frames = validate(out)
    archive = work.with_suffix(".tar.gz")
    with tarfile.open(archive, "w:gz") as bundle:
        for name in ("provenance.json", "capture.log", "capture/steps.jsonl", "capture/evaluation.json",
                     "capture/run.json", "capture/contract.json", "capture/sources/scripts/rsl_rl/train_sfyg_student.py",
                     "capture/sources/scripts/rsl_rl/sfyg_teacher_env.py"):
            bundle.add(work / name, arcname=name)
    print(f"PASS: 16 trajectories, {frames} frames\nArchive: {archive}")


if __name__ == "__main__":
    main()

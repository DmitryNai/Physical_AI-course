"""Verify and package the UR5e cup_plate project after the final measurements."""

import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


TARGET = Path("ur5e/cup_plate")
DATA = Path("data") / TARGET
RUNS = Path("runs") / TARGET
MODELS = {
    "rl": Path("runs/ppo_normal_resets/experts") / TARGET / "last.zip",
    "bc_baseline": RUNS / "bc_image/best.ts",
    "bc_proprio": RUNS / "bc_multimodal/best.ts",
    "bc_robust": RUNS / "bc_multimodal_augmented/best.ts",
}
BASE_EVALUATIONS = {
    "rl": "rl_eval_60000",
    "bc_baseline": "bc_image_60000",
    "bc_proprio": "bc_multimodal_60000",
    "bc_robust": "bc_multimodal_augmented_60000",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as artifact:
        return hashlib.file_digest(artifact, "sha256").hexdigest()


def verify_evaluation(name, first_seed, checkpoint_hash=None, parameters=None):
    path = RUNS / f"{name}.json"
    result = read_json(path)
    if result["robot"] != "ur5e" or result["task"] != "cup_plate":
        raise ValueError(f"{path}: wrong robot or task")
    rows = result["episodes"]
    if result["n"] != 50 or [row["seed"] for row in rows] != list(
        range(first_seed, first_seed + 50)
    ):
        raise ValueError(f"{path}: expected 50 paired evaluation seeds")
    if result["successes"] != sum(bool(row["success"]) for row in rows):
        raise ValueError(f"{path}: inconsistent success count")
    if result["max_steps"] != 1000 or not all(1 <= row["steps"] <= 1000 for row in rows):
        raise ValueError(f"{path}: invalid rollout horizon")
    if checkpoint_hash and result["checkpoint_sha256"] != checkpoint_hash:
        raise ValueError(f"{path}: evaluation checkpoint hash mismatch")
    if result["parameters"] != (parameters or {}):
        raise ValueError(f"{path}: wrong scene parameters")
    with path.with_suffix(".csv").open(newline="", encoding="utf-8") as file:
        csv_rows = list(csv.DictReader(file))
    if csv_rows != [{key: str(value) for key, value in row.items()} for row in rows]:
        raise ValueError(f"{path}: CSV and JSON episodes differ")
    return result


def verify_data(name, count, expert_hash):
    root = DATA / name
    info = read_json(root / "meta/info.json")
    manifest = read_json(root / "manifest.json")
    records = [
        json.loads(line)
        for line in (root / "meta/provenance.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if info["codebase_version"] != "v3.0" or not (
        info["total_episodes"] == manifest["accepted"] == len(records) == count
    ):
        raise ValueError(f"{root}: incomplete LeRobot v3 split")
    if info["total_frames"] != sum(row["length"] for row in records):
        raise ValueError(f"{root}: frame counts differ")
    if not all(row["success"] and row["expert_sha256"] == expert_hash for row in records):
        raise ValueError(f"{root}: unexpected expert or unsuccessful demonstration")
    return [row["seed"] for row in records]


def source_files():
    for folder in ("assets", "configs", "scenes", "physical_ai", "scripts", "tests"):
        yield from (
            path for path in Path(folder).rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
        )
    yield from sorted(Path(".").glob("*.md"))
    yield from (
        Path(name) for name in (
            "LICENSE", "Dockerfile", "pyproject.toml",
            "requirements.txt", "requirements-lock.txt",
        )
    )


def main():
    checkpoint_hashes = {}
    for key, path in MODELS.items():
        sidecar = read_json(path.with_suffix(".json"))
        checkpoint_hashes[key] = digest(path)
        if sidecar["sha256"] != checkpoint_hashes[key]:
            raise ValueError(f"{path}: sidecar hash mismatch")
        result = verify_evaluation(BASE_EVALUATIONS[key], 60000, checkpoint_hashes[key])
        if key == "rl" and result["successes"] < 40:
            raise ValueError("The chosen PPO expert failed the 40/50 evaluation gate.")

    expert = checkpoint_hashes["rl"]
    training = verify_data("train", 100, expert)
    validation = verify_data("val", 20, expert)
    augmented = verify_data("train_robustness", 100, expert)
    if set(training) & set(validation) or training != augmented:
        raise ValueError("Train, validation or augmentation reset seeds differ from the design.")

    for name in ("ppo_calibrated_50000", "ppo_lower_lr_50000"):
        verify_evaluation(name, 50000)
    for key, name in (("rl", "ppo_normal_resets"), ("bc_baseline", "bc_image"),
                      ("bc_proprio", "bc_multimodal"), ("bc_robust", "bc_multimodal_augmented")):
        verify_evaluation(f"{name}_50000", 50000, checkpoint_hashes[key])
    small = RUNS / "bc_multimodal_25/best.ts"
    small_hash = digest(small)
    if read_json(small.with_suffix(".json"))["sha256"] != small_hash:
        raise ValueError("The 25-episode checkpoint and sidecar hashes differ.")
    verify_evaluation("bc_multimodal_25_50000", 50000, small_hash)
    verify_evaluation("bc_multimodal_25_60000", 60000, small_hash)
    for split, seed in (("selection", 50000), ("test", 60000)):
        for parameter in ("camera", "light", "friction"):
            changes = read_json(Path(f"configs/robustness_{split}_{parameter}.json"))
            for label, key in (("base", "bc_proprio"), ("augmented", "bc_robust")):
                verify_evaluation(
                    f"robustness_{split}_{parameter}_{label}", seed, checkpoint_hashes[key], changes
                )

    videos = sorted((RUNS / "videos").rglob("*.mp4"))
    if len(videos) < 2 or any(not path.stat().st_size for path in videos):
        raise ValueError("Include several playable model rollout videos.")
    manifest = Path("submission.json")
    manifest.write_text(json.dumps({
        "schema": 1,
        "report": "REPORT.md",
        "models": [{
            "robot": "ur5e", "task": "cup_plate",
            **{name: path.as_posix() for name, path in MODELS.items()},
        }],
    }, indent=2) + "\n", encoding="utf-8")

    contents = {*source_files(), manifest, *videos, Path("runs/scene.png")}
    contents.update(Path("runs").glob("*.log"))
    for checkpoint in (*MODELS.values(), small):
        contents.update((checkpoint, checkpoint.with_suffix(".json")))
    contents.update(path for path in DATA.rglob("*") if path.is_file())
    for folder in (RUNS, Path("runs/ppo"), Path("runs/ppo_lower_lr"),
                   Path("runs/ppo_normal_resets")):
        contents.update(
            path for path in folder.rglob("*")
            if path.is_file() and (
                path.suffix in {".json", ".csv", ".log", ".png"} or "tfevents" in path.name
            )
        )
    archive = Path("dist/ur5e_cup_plate.zip")
    archive.parent.mkdir(parents=True, exist_ok=True)
    pending = archive.with_suffix(".zip.part")
    with ZipFile(pending, "w", compression=ZIP_DEFLATED) as bundle:
        for path in sorted(contents):
            bundle.write(path, path.as_posix())
    with ZipFile(pending) as bundle:
        if bundle.testzip() is not None:
            raise RuntimeError("The submission archive failed its integrity check.")
    pending.replace(archive)
    print(f"{archive} ({archive.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

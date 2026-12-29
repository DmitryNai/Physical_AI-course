"""Extend the calibrated cup_plate curriculum to ordinary scene resets."""

import copy
import json
from pathlib import Path
import shutil

from physical_ai.train_curriculum import dependency_order, run_recipe
from scripts.compare_ppo import (
    FINAL_SEED,
    GATE_SEED,
    MIN_SUCCESSES,
    RECIPE,
    TARGET,
    collect_split,
    compare_observations,
    score,
)


def main():
    baseline = Path("runs/ppo")
    destination = Path("runs/ppo_normal_resets")
    results = Path("runs") / TARGET
    data = Path("data") / TARGET
    recipe = json.loads(RECIPE.read_text(encoding="utf-8"))
    stages = dependency_order(recipe, TARGET)
    if stages[-1]["train"]["curriculum_phase"] != 30:
        raise ValueError("The calibrated curriculum must end in phase 30.")

    parent = stages[-1]
    new_stages = []
    for phase in (25, 20, 15, 10, 5, 0):
        stage = copy.deepcopy(parent)
        stage["id"] = f"cup_plate_phase_{phase:02d}"
        stage["resume_from"] = parent["id"]
        stage.pop("reference_checkpoint_sha256", None)
        stage.pop("reference_code", None)
        stage["train"]["curriculum_phase"] = phase
        stage["train"]["normal_fraction"] = 1.0 if phase == 0 else 0.05
        new_stages.append(stage)
        parent = stage

    for stage in stages:
        source = baseline / stage["id"]
        target = destination / stage["id"]
        target.mkdir(parents=True, exist_ok=True)
        for name in ("last.json", "last.zip", "recipe_node.json"):
            path = target / name
            if not path.exists():
                pending = path.with_suffix(path.suffix + ".partial")
                shutil.copy2(source / name, pending)
                pending.replace(path)

    recipe["stages"] = stages + new_stages
    recipe["outputs"] = {TARGET: parent["id"]}
    recipe["unique_requested_transitions"] = sum(
        stage["train"]["total_steps"] for stage in recipe["stages"]
    )
    recipe_path = destination / "recipe.json"
    recipe_path.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    expert = run_recipe(recipe_path, TARGET, destination)
    gate = score(expert, GATE_SEED, results / "ppo_normal_resets_50000.json")
    if gate["successes"] < MIN_SUCCESSES:
        raise SystemExit("Extended expert did not pass the 40/50 collection gate.")

    score(expert, FINAL_SEED, results / "rl_eval_60000.json")
    (results / "selected_expert.json").write_text(
        json.dumps(
            {"checkpoint": expert.relative_to(Path.cwd()).as_posix(), "selection_seed": GATE_SEED},
            indent=2,
        ),
        encoding="utf-8",
    )
    collect_split(expert, data / "train", episodes=100, seed=1000, max_attempts=500)
    collect_split(expert, data / "val", episodes=20, seed=10_000, max_attempts=100)
    compare_observations(data, results)


if __name__ == "__main__":
    main()

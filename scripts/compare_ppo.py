"""Сравнить два темпа обучения PPO и собрать данные выбранным экспертом."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import subprocess
import sys
from pathlib import Path

from filelock import FileLock
from physical_ai.data import collect
from physical_ai.evaluate import checkpoint_policy, evaluate, save_result
from physical_ai.rl import sha256
from physical_ai.train_curriculum import dependency_order, run_recipe


ROBOT = "ur5e"
TASK = "cup_plate"
TARGET = f"{ROBOT}/{TASK}"
RECIPE = Path("configs/ppo_calibrated.json")
EXPERT_DIR = Path("experts") / TARGET
GATE_SEED = 50_000
FINAL_SEED = 60_000
EVAL_EPISODES = 50
MIN_SUCCESSES = 40
PRACTICAL_MARGIN = 5


def variant_recipe(baseline, variant):
    """Переиспользовать проверенные стадии до изменения learning rate."""
    spec = json.loads(RECIPE.read_text(encoding="utf-8"))
    stages = dependency_order(spec, TARGET)
    if stages[-1]["id"] != "stage_027":
        raise ValueError("Конечная стадия отличается от зафиксированной в отчёте.")
    for stage in stages[:-1]:
        source = baseline / stage["id"]
        destination = variant / stage["id"]
        destination.mkdir(parents=True, exist_ok=True)
        for name in ("last.json", "recipe_node.json", "last.zip"):
            target_file = destination / name
            if not target_file.exists():
                pending = target_file.with_name(f"{name}.partial")
                shutil.copy2(source / name, pending)
                pending.replace(target_file)

    stages[-1]["train"]["learning_rate"] = 0.0001
    recipe_path = variant / "recipe.json"
    recipe_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return recipe_path


def score(checkpoint, seed, destination, kind="rl"):
    policy, observation, metadata = checkpoint_policy(checkpoint, kind, ROBOT, TASK)
    result = evaluate(ROBOT, TASK, policy, observation, range(seed, seed + EVAL_EPISODES))
    result.update(checkpoint=str(checkpoint), kind=kind, checkpoint_sha256=metadata["sha256"])
    save_result(result, destination)
    print(f"{checkpoint}: {result['successes']}/{EVAL_EPISODES}, seed {seed}", flush=True)
    return result


def evaluate_bc_jobs(jobs):
    """Run independent fixed-seed cases with one MuJoCo context per process."""
    workers = 4 if sys.platform == "win32" else 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(evaluate_bc_job, jobs):
            print(result, flush=True)


def evaluate_bc_job(job):
    checkpoint, seed, destination, parameters = job
    command = [
        sys.executable, "-u", "-m", "physical_ai.evaluate",
        "--robot", ROBOT, "--task", TASK, "--kind", "bc",
        "--checkpoint", str(checkpoint), "--seed", str(seed),
        "--episodes", str(EVAL_EPISODES), "--out", str(destination),
        "--progress-every", "5",
    ]
    if parameters is not None:
        command.extend(("--parameters", str(parameters)))
    changes = json.loads(parameters.read_text(encoding="utf-8")) if parameters else {}
    log = destination.with_suffix(".log")
    with FileLock(str(destination.with_suffix(".lock"))):
        if not (destination.is_file() and destination.with_suffix(".csv").is_file()):
            print(f"Starting {destination.stem}", flush=True)
            with log.open("w", encoding="utf-8") as output:
                subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True)
        result = json.loads(destination.read_text(encoding="utf-8"))
    if (
        result["checkpoint_sha256"] != sha256(checkpoint)
        or result["parameters"] != changes
        or result["max_steps"] != 1000
        or [row["seed"] for row in result["episodes"]] != list(range(seed, seed + EVAL_EPISODES))
    ):
        raise ValueError(f"{destination}: the recorded evaluation differs from the requested case.")
    return f"{destination.stem}: {result['successes']}/{result['n']}"


def collect_split(expert, path, episodes, seed, max_attempts):
    manifest_path = path / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        provenance = (path / "meta" / "provenance.jsonl").read_text(encoding="utf-8")
        rows = [json.loads(line) for line in provenance.splitlines()]
        expert_hash = sha256(expert)
        if manifest["accepted"] == episodes == len(rows) and all(
            row["expert_sha256"] == expert_hash and row["success"]
            and seed <= row["seed"] < seed + max_attempts
            for row in rows
        ):
            print(f"Данные уже собраны в {path}", flush=True)
            return
        raise ValueError(f"В {path} сохранён другой или неполный датасет.")
    collect(ROBOT, TASK, expert, path, episodes=episodes, seed=seed, max_attempts=max_attempts)


def compare_observations(data, results):
    """Сравнить BC на двух составах наблюдений с общей train/val выборкой."""
    from physical_ai.bc import train

    jobs = []
    for name, use_proprio in (("bc_image", False), ("bc_multimodal", True)):
        run = results / name
        checkpoint = run / "best.ts"
        history_file = run / "history.json"
        if not (checkpoint.is_file() and history_file.is_file()):
            train(
                data / "train", data / "val", run,
                epochs=30, batch_size=64, lr=3e-4, use_proprio=use_proprio, seed=0,
            )
        history = json.loads(history_file.read_text(encoding="utf-8"))
        if len(history) != 30:
            raise ValueError(f"{run}: требуется завершённое обучение на 30 эпохах.")
        for seed in (GATE_SEED, FINAL_SEED):
            jobs.append((checkpoint, seed, results / f"{name}_{seed}.json", None))
    evaluate_bc_jobs(jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("runs/ppo"))
    parser.add_argument("--variant", type=Path, default=Path("runs/ppo_lower_lr"))
    parser.add_argument("--results", type=Path, default=Path("runs") / TARGET)
    parser.add_argument("--data", type=Path, default=Path("data") / TARGET)
    args = parser.parse_args()

    baseline = args.baseline / EXPERT_DIR / "last.zip"
    manifest = args.baseline / "outputs.json"
    if not manifest.is_file() or not baseline.is_file():
        parser.error("Дождитесь сохранения эксперта исходного рецепта.")
    baseline_record = json.loads(manifest.read_text(encoding="utf-8")).get(TARGET)
    if not baseline_record or sha256(baseline) != baseline_record["sha256"]:
        parser.error("Контрольная сумма базового эксперта не совпала с outputs.json.")
    if args.baseline.resolve() == args.variant.resolve():
        parser.error("Для варианта нужен отдельный каталог.")

    recipe_path = variant_recipe(args.baseline, args.variant)
    variant = run_recipe(recipe_path, TARGET, args.variant)
    baseline_score = score(baseline, GATE_SEED, args.results / "ppo_calibrated_50000.json")
    variant_score = score(variant, GATE_SEED, args.results / "ppo_lower_lr_50000.json")
    baseline_successes = baseline_score["successes"]
    variant_successes = variant_score["successes"]
    if max(baseline_successes, variant_successes) < MIN_SUCCESSES:
        raise SystemExit("Оба эксперта показали меньше 40/50. Сбор данных остановлен.")

    use_variant = variant_successes >= MIN_SUCCESSES and (
        baseline_successes < MIN_SUCCESSES
        or variant_successes - baseline_successes >= PRACTICAL_MARGIN
    )
    expert = variant if use_variant else baseline
    score(expert, FINAL_SEED, args.results / "rl_eval_60000.json")
    (args.results / "selected_expert.json").write_text(
        json.dumps({"checkpoint": str(expert), "selection_seed": GATE_SEED}, indent=2),
        encoding="utf-8",
    )
    collect_split(expert, args.data / "train", episodes=100, seed=1000, max_attempts=500)
    collect_split(expert, args.data / "val", episodes=20, seed=10_000, max_attempts=100)
    compare_observations(args.data, args.results)


if __name__ == "__main__":
    main()

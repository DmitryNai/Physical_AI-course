"""Compare BC data volume and scene augmentation with matched seeds."""

import argparse
import json
from pathlib import Path

from filelock import FileLock
from physical_ai.bc import train
from physical_ai.data import collect
from physical_ai.evaluate import checkpoint_policy, evaluate, save_result
from physical_ai.rl import sha256
from scripts.compare_ppo import (
    EVAL_EPISODES,
    FINAL_SEED,
    GATE_SEED,
    MIN_SUCCESSES,
    ROBOT,
    TARGET,
    TASK,
    evaluate_bc_jobs,
)


PARAMETERS = ("camera", "light", "friction")
RESULTS = Path("runs") / TARGET
DATA = Path("data") / TARGET


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def assess(checkpoint, kind, seed, destination, parameters=None):
    policy, observation, metadata = checkpoint_policy(checkpoint, kind, ROBOT, TASK)
    result = evaluate(
        ROBOT, TASK, policy, observation,
        range(seed, seed + EVAL_EPISODES), parameters=parameters,
    )
    result.update(checkpoint=str(checkpoint), kind=kind, checkpoint_sha256=metadata["sha256"])
    save_result(result, destination)
    print(f"{destination.stem}: {result['successes']}/{result['n']}", flush=True)
    return result


def train_variant(name, training, episode_count=None, use_proprio=True):
    run = RESULTS / name
    checkpoint = run / "best.ts"
    history = run / "history.json"
    if not (checkpoint.is_file() and history.is_file()):
        train(
            training, DATA / "val", run,
            epochs=30, batch_size=64, lr=3e-4, use_proprio=use_proprio, seed=0,
            train_episode_count=episode_count,
            cache_episodes=True,
        )
    if len(read_json(history)) != 30:
        raise ValueError(f"{name} requires a completed 30-epoch run.")
    return checkpoint


def accepted_seeds(path):
    rows = (path / "meta/provenance.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(row)["seed"] for row in rows]


def prepare_augmented_train():
    selected = read_json(RESULTS / "selected_expert.json")
    expert = Path(selected["checkpoint"].removeprefix("/workspace/"))
    augmented_train = DATA / "train_robustness"
    ready = RESULTS / "train_robustness_ready.json"
    with FileLock(str(ready.with_suffix(".lock"))):
        expert_hash = sha256(expert)
        if ready.is_file():
            record = read_json(ready)
            if (
                record["expert_sha256"] != expert_hash
                or record["accepted_seeds"] != accepted_seeds(augmented_train)
                or len(record["accepted_seeds"]) != 100
            ):
                raise ValueError("The augmented dataset differs from its completion record.")
            return augmented_train

        bank = read_json(Path("configs/robustness_training.json"))
        for name, changes in zip(PARAMETERS, bank, strict=True):
            gate = assess(expert, "rl", GATE_SEED, RESULTS / f"expert_bank_{name}.json", changes)
            if gate["successes"] < MIN_SUCCESSES:
                raise SystemExit(f"The expert failed the 40/50 gate on {name}.")
        collect(
            ROBOT, TASK, expert, augmented_train,
            episodes=100, seed=1000, max_attempts=500, scene_bank=bank,
        )
        seeds = accepted_seeds(augmented_train)
        if len(seeds) != 100:
            raise RuntimeError("The augmented dataset does not contain 100 demonstrations.")
        pending = ready.with_suffix(".json.part")
        pending.write_text(
            json.dumps({"expert_sha256": expert_hash, "accepted_seeds": seeds}, indent=2),
            encoding="utf-8",
        )
        pending.replace(ready)
    return augmented_train


def train_models():
    train_variant("bc_image", DATA / "train", use_proprio=False)
    train_variant("bc_multimodal", DATA / "train")
    train_variant("bc_multimodal_25", DATA / "train", episode_count=25)
    augmented = prepare_augmented_train()
    if accepted_seeds(augmented) != accepted_seeds(DATA / "train"):
        raise ValueError("Scene augmentation and control need the same accepted reset seeds.")
    train_variant("bc_multimodal_augmented", augmented)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-augmentation-only", action="store_true")
    mode.add_argument("--train-models-only", action="store_true")
    args = parser.parse_args()
    if args.prepare_augmentation_only:
        prepare_augmented_train()
        return
    if args.train_models_only:
        train_models()
        return
    multimodal = RESULTS / "bc_multimodal" / "best.ts"
    if not (RESULTS / "bc_multimodal_60000.json").is_file() or not multimodal.is_file():
        raise ValueError("The original-scene BC comparison must finish first.")

    small = train_variant("bc_multimodal_25", DATA / "train", episode_count=25)
    augmented_train = prepare_augmented_train()
    if accepted_seeds(augmented_train) != accepted_seeds(DATA / "train"):
        raise ValueError("Scene augmentation and control need the same accepted reset seeds.")

    augmented = train_variant("bc_multimodal_augmented", augmented_train)
    jobs = [
        (small, seed, RESULTS / f"bc_multimodal_25_{seed}.json", None)
        for seed in (GATE_SEED, FINAL_SEED)
    ]
    for split, seed in (("selection", GATE_SEED), ("test", FINAL_SEED)):
        jobs.append((augmented, seed, RESULTS / f"bc_multimodal_augmented_{seed}.json", None))
        for name in PARAMETERS:
            changes = Path(f"configs/robustness_{split}_{name}.json")
            for label, checkpoint in (("base", multimodal), ("augmented", augmented)):
                destination = RESULTS / f"robustness_{split}_{name}_{label}.json"
                jobs.append((checkpoint, seed, destination, changes))
    jobs.sort(key=lambda job: job[2].with_suffix(".lock").is_file())
    evaluate_bc_jobs(jobs)


if __name__ == "__main__":
    main()

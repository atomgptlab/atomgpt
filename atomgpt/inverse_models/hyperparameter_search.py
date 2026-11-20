#!/usr/bin/env python
"""Search for good training settings (hyperparameters) with Optuna.

Each trial is one ordinary training run, the same code as
atomgpt_inverse_train, with a different set of hyperparameters. After
training, structures are generated for the validation records and scored with
ccRMSD from atombench. The search looks for the settings that give the lowest
ccRMSD. The test split is never used.

    python -m atomgpt.inverse_models.hyperparameter_search \\
        --config_name config.json --hp_config hp_search_config.json

config.json is the usual training config: its values are used for every
setting the search does not vary. hp_search_config.json says which settings to
vary and over what range (example: atomgpt/examples/inverse_model/).

Everything is written to the search's output_dir:

    study.db           the search so far; run the same command again to
                       continue a search that was stopped
    trials.csv         one row per trial: settings, ccRMSD, valid structures
    best_params.json   the best settings found so far
    trial_000/ ...     config, training log and validation predictions

Datasets given by id_prop_path need val_ratio above 0 in config.json, so that
there are validation records to score.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict

import optuna
import pandas as pd
from datasets import DatasetDict, load_from_disk
from optuna.trial import TrialState
from pydantic_settings import BaseSettings

try:
    from atombench.cli import compute_metrics
except ImportError as error:
    raise ImportError(
        "The search scores each trial with atombench "
        "(https://github.com/atomgptlab/atombench). Install it, or add its "
        "folder to PYTHONPATH."
    ) from error

# The command that runs one training job.
TRAIN_COMMAND = [sys.executable, "-m", "atomgpt.inverse_models.inverse_models"]
PREDICTIONS = "validation_predictions.csv"
MISSES = "validation_predictions.misses.csv"


class SearchConfig(BaseSettings):
    """Settings of the search itself (the hp_config file)."""

    # The training settings to vary, by name. Each one is described by
    #   {"type": "float", "low": 1e-5, "high": 1e-3, "log": true}
    #   {"type": "int", "low": 1, "high": 5}
    #   {"type": "categorical", "choices": [8, 16, 32]}
    # Add "include": false to keep a setting in the file but not vary it.
    parameters: Dict[str, Dict]
    n_trials: int = 20
    output_dir: str = "hp_search"
    # Share of the train split set aside as validation. Only used when the
    # dataset has no validation split of its own.
    validation_fraction: float = 0.1
    # ccRMSD only counts structures that could be read. A trial that
    # generates few readable structures could score well on those few, so a
    # trial with a smaller share of readable structures than this is failed.
    min_valid_fraction: float = 0.8
    # Length of the AMD vectors that ccRMSD compares (atombench's default).
    amd_k: int = 100


class TrialFailed(RuntimeError):
    """A trial that gave no usable score. The search carries on without it."""


def suggest(trial, name, spec):
    """Ask Optuna for the value of one setting in this trial."""
    if spec["type"] == "float":
        return trial.suggest_float(
            name, spec["low"], spec["high"], log=spec.get("log", False)
        )
    if spec["type"] == "int":
        return trial.suggest_int(name, spec["low"], spec["high"])
    if spec["type"] == "categorical":
        return trial.suggest_categorical(name, spec["choices"])
    raise ValueError(f"{name}: unknown type {spec['type']!r}")


def dataset_with_validation(dataset_path, search_dir, validation_fraction, seed):
    """Return the folder of a dataset that has a validation split.

    A dataset with its own validation split is used as it is. Otherwise part
    of its train split is set aside as validation and the result is saved in
    the search folder. The test split is left alone either way.
    """
    dataset = load_from_disk(dataset_path)
    if "validation" in dataset or "val" in dataset:
        return dataset_path

    new_path = search_dir / "dataset"
    if not new_path.exists():
        parts = dataset["train"].train_test_split(
            test_size=validation_fraction, seed=seed
        )
        DatasetDict(
            train=parts["train"], validation=parts["test"], test=dataset["test"]
        ).save_to_disk(str(new_path))
    return str(new_path)


def score_trial(trial_dir, search):
    """Return (ccRMSD, share of valid structures) for a finished trial."""
    predictions = pd.read_csv(trial_dir / PREDICTIONS)
    misses = pd.read_csv(trial_dir / MISSES)
    n_records = len(predictions) + len(misses)
    if n_records == 0:
        raise TrialFailed("there were no validation records to generate for")

    valid_fraction = len(predictions) / n_records
    if valid_fraction < search.min_valid_fraction:
        raise TrialFailed(
            f"only {len(predictions)} of {n_records} generated structures "
            "were valid"
        )

    # symprec and kmin belong to atombench's other metrics, not to ccRMSD.
    metrics = compute_metrics(
        predictions, trial_dir.name, amd_k=search.amd_k, symprec=0.1, kmin=10
    )
    return metrics["ccRMSD"]["value"], valid_fraction


def run_trial(trial, base_config, search, search_dir):
    """Train with one set of hyperparameters; return its validation ccRMSD."""
    params = {
        name: suggest(trial, name, spec)
        for name, spec in search.parameters.items()
        if spec.get("include", True)
    }

    # The trial's config: the usual training config, with this trial's
    # hyperparameters, writing into the trial's own folder.
    trial_dir = search_dir / f"trial_{trial.number:03d}"
    trial_dir.mkdir(parents=True, exist_ok=True)
    config = dict(base_config)
    config.update(params)
    config.update(
        eval_split="validation",
        csv_out=PREDICTIONS,
        output_dir=str(trial_dir / "run" / "outputs"),
        model_save_path=str(trial_dir / "run" / "lora_model"),
        save_strategy="no",
        resume_from_checkpoint=False,
    )
    config_file = trial_dir / "config.json"
    config_file.write_text(json.dumps(config, indent=4))

    # Training runs as a separate program, so that a crash or an
    # out-of-memory error ends this trial only, not the whole search.
    with open(trial_dir / "train.log", "w") as log:
        training = subprocess.run(
            TRAIN_COMMAND + ["--config_name", str(config_file)],
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=search_dir,
        )
    # Only the predictions are needed; the trained model is not kept.
    shutil.rmtree(trial_dir / "run", ignore_errors=True)
    if training.returncode != 0:
        raise TrialFailed(f"training failed, see {trial_dir / 'train.log'}")

    ccrmsd, valid_fraction = score_trial(trial_dir, search)
    trial.set_user_attr("valid_fraction", valid_fraction)
    return ccrmsd


def save_results(study, search_dir):
    """Write the table of trials and the best settings found so far."""
    study.trials_dataframe().to_csv(search_dir / "trials.csv", index=False)
    if study.get_trials(states=[TrialState.COMPLETE]):
        best = study.best_trial
        result = {
            "trial": best.number,
            "validation_ccRMSD": best.value,
            "params": best.params,
        }
        (search_dir / "best_params.json").write_text(json.dumps(result, indent=4))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config_name", required=True, help="training config")
    parser.add_argument(
        "--hp_config",
        help="search settings (default: hp_cfg_path in the training config)",
    )
    args = parser.parse_args()

    base_config = json.loads(Path(args.config_name).read_text())
    hp_config = args.hp_config or base_config.get(
        "hp_cfg_path", "hp_search_config.json"
    )
    search = SearchConfig(**json.loads(Path(hp_config).read_text()))
    search_dir = Path(search.output_dir).resolve()
    search_dir.mkdir(parents=True, exist_ok=True)

    if base_config.get("alpaca_dataset_path"):
        base_config["alpaca_dataset_path"] = dataset_with_validation(
            base_config["alpaca_dataset_path"],
            search_dir,
            search.validation_fraction,
            seed=base_config.get("seed_val", 3407),
        )
        # The record counts in the config are only a check on the dataset.
        # They no longer hold if part of the train split was set aside.
        base_config["num_train"] = None
        base_config["num_test"] = None

    # The study is kept in a file, so a search that was stopped (for example
    # by a job time limit) continues where it left off.
    study = optuna.create_study(
        study_name="hp_search",
        storage=f"sqlite:///{search_dir / 'study.db'}",
        direction="minimize",
        load_if_exists=True,
    )
    finished = study.get_trials(states=[TrialState.COMPLETE, TrialState.FAIL])
    study.optimize(
        lambda trial: run_trial(trial, base_config, search, search_dir),
        n_trials=max(0, search.n_trials - len(finished)),
        catch=(TrialFailed,),
        callbacks=[lambda study, trial: save_results(study, search_dir)],
    )

    save_results(study, search_dir)
    if study.get_trials(states=[TrialState.COMPLETE]):
        print("Best validation ccRMSD:", study.best_value)
        print("Best settings:", study.best_params)
    else:
        print("No trial finished with a score; see the train.log files.")


if __name__ == "__main__":
    main()

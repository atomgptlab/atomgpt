"""Early stopping: when checks run, how they are scored, and the saved state.

Generation and scoring are replaced by made-up results, so these tests need
no GPU, no model and no atombench.
"""
import json
import os
from types import SimpleNamespace

import pandas as pd

import atomgpt.inverse_models.callbacks as callbacks
from atomgpt.inverse_models.callbacks import CcrmsdEarlyStopping


def make_callback(output_dir, records=(), generate=None, **settings):
    """An early-stopping callback with a patience of 2 checks."""
    config = SimpleNamespace(
        output_dir=str(output_dir),
        seed_val=3407,
        resume_from_checkpoint=False,
        early_stopping_patience=2,
        early_stopping_min_delta=0.0,
        early_stopping_strategy="steps",
        early_stopping_steps=100,
        early_stopping_num_val=None,
        early_stopping_min_valid_fraction=0.8,
    )
    vars(config).update(settings)
    return CcrmsdEarlyStopping(
        config=config, records=records, tokenizer=None, generate=generate
    )


# ---- the bookkeeping: best score and patience count ----


def test_improvement_resets_the_count(tmp_path):
    callback = make_callback(tmp_path)
    assert callback.record_check(100, 1.5) == "improved"
    assert callback.record_check(200, 1.6) == "no improvement"
    assert callback.checks_without_improvement == 1
    assert callback.record_check(300, 1.4) == "improved"
    assert callback.checks_without_improvement == 0
    assert callback.best_ccrmsd == 1.4
    assert callback.best_step == 300


def test_stops_after_patience(tmp_path):
    callback = make_callback(tmp_path)
    callback.record_check(100, 1.5)
    callback.record_check(200, 1.6)
    assert not callback.out_of_patience()
    callback.record_check(300, 1.7)
    assert callback.out_of_patience()
    assert callback.best_step == 100


def test_min_delta(tmp_path):
    callback = make_callback(tmp_path, early_stopping_min_delta=0.01)
    callback.record_check(100, 1.200)
    # Lower, but by less than min_delta: not an improvement.
    assert callback.record_check(200, 1.199) == "no improvement"
    assert callback.best_ccrmsd == 1.200
    assert callback.record_check(300, 1.150) == "improved"


def test_skipped_check_does_not_count(tmp_path):
    callback = make_callback(tmp_path)
    # A check that could not be scored comes first: there is no best yet.
    assert callback.record_check(100, None) == "skipped"
    assert callback.best_ccrmsd is None
    callback.record_check(200, 1.5)
    callback.record_check(300, 1.6)
    assert callback.record_check(400, None) == "skipped"
    assert callback.checks_without_improvement == 1
    assert not callback.out_of_patience()


def test_state_survives_a_restart(tmp_path):
    callback = make_callback(tmp_path)
    callback.record_check(100, 1.5, valid_fraction=0.9)
    callback.record_check(200, 1.6, valid_fraction=0.95)
    callback.save_state()

    resumed = make_callback(tmp_path, resume_from_checkpoint=True)
    assert resumed.best_ccrmsd == 1.5
    assert resumed.best_step == 100
    assert resumed.checks_without_improvement == 1
    assert [check["step"] for check in resumed.checks] == [100, 200]

    # Without resume_from_checkpoint the old state is not used.
    fresh = make_callback(tmp_path)
    assert fresh.best_ccrmsd is None
    assert fresh.checks == []


def test_same_validation_records_every_time(tmp_path):
    records = [{"id": i} for i in range(20)]
    first = make_callback(tmp_path, records=records, early_stopping_num_val=5)
    second = make_callback(tmp_path, records=records, early_stopping_num_val=5)
    assert len(first.records) == 5
    assert first.records == second.records
    # None means every record.
    assert len(make_callback(tmp_path, records=records).records) == 20


# ---- whole checks, with made-up generation and scores ----


class FakeModel:
    """Stands in for the model: only counts how often it was saved."""

    active_adapter = "default"

    def __init__(self):
        self.times_saved = 0

    def save_pretrained(self, folder):
        self.times_saved += 1


class FakeRun:
    """A training run of 10 validation records with made-up results.

    scores: the ccRMSD of each scored check, in order.
    n_valid: how many of the 10 generated structures are valid at each
        check, in order (all 10 when not given).
    """

    def __init__(self, tmp_path, monkeypatch, scores, n_valid=None, **settings):
        scores = iter(scores)
        n_valid = iter(n_valid or [10] * 100)

        def generate(records, model, tokenizer, csv_out, config):
            rows = [[i, "target", "prediction"] for i in range(next(n_valid))]
            table = pd.DataFrame(rows, columns=["id", "target", "prediction"])
            table.to_csv(csv_out, index=False)

        def compute_ccrmsd(predictions, k):
            return next(scores), len(predictions)

        monkeypatch.setattr(
            callbacks, "load_ccrmsd_function", lambda: compute_ccrmsd
        )
        self.model = FakeModel()
        self.control = SimpleNamespace(should_training_stop=False)
        self.callback = make_callback(
            tmp_path,
            records=[{"id": i} for i in range(10)],
            generate=generate,
            **settings,
        )

    def step_end(self, step):
        state = SimpleNamespace(global_step=step)
        self.callback.on_step_end(None, state, self.control, model=self.model)

    def epoch_end(self, step):
        state = SimpleNamespace(global_step=step)
        self.callback.on_epoch_end(None, state, self.control, model=self.model)

    def train_end(self, step):
        state = SimpleNamespace(global_step=step)
        self.callback.on_train_end(None, state, self.control, model=self.model)

    def results(self):
        return [check["result"] for check in self.callback.checks]

    def checked_steps(self):
        return [check["step"] for check in self.callback.checks]


def test_checks_save_the_best_model_and_stop_training(tmp_path, monkeypatch):
    run = FakeRun(tmp_path, monkeypatch, scores=[1.5, 1.6, 1.7])
    run.step_end(100)
    run.step_end(200)
    assert not run.control.should_training_stop
    run.step_end(300)
    assert run.control.should_training_stop
    assert run.results() == ["improved", "no improvement", "no improvement"]
    # Only the best check saved the model.
    assert run.model.times_saved == 1

    folder = tmp_path / "early_stopping"
    assert (folder / "step_0000300.csv").exists()
    saved = json.loads((folder / "state.json").read_text())
    assert saved["best_step"] == 100
    assert saved["checks_without_improvement"] == 2
    assert len(saved["checks"]) == 3


def test_check_with_few_valid_structures_is_skipped(tmp_path, monkeypatch):
    # The second check generates only 5 valid structures out of 10.
    run = FakeRun(tmp_path, monkeypatch, scores=[1.5, 1.6], n_valid=[10, 5, 10])
    run.step_end(100)
    run.step_end(200)
    run.step_end(300)
    assert run.results() == ["improved", "skipped", "no improvement"]
    assert run.callback.checks[1]["valid_fraction"] == 0.5
    assert run.callback.checks_without_improvement == 1
    assert not run.control.should_training_stop


def test_check_without_a_score_is_skipped(tmp_path, monkeypatch):
    # atombench gives NaN when it could not score any structure.
    run = FakeRun(tmp_path, monkeypatch, scores=[float("nan")])
    run.step_end(100)
    assert run.results() == ["skipped"]
    assert run.callback.best_ccrmsd is None
    assert run.model.times_saved == 0


def test_steps_strategy_checks_every_n_steps_and_at_the_end(tmp_path, monkeypatch):
    run = FakeRun(tmp_path, monkeypatch, scores=[1.5, 1.4, 1.3])
    run.step_end(50)  # not a multiple of 100
    run.epoch_end(70)  # epochs do not matter for this strategy
    run.step_end(100)
    run.step_end(200)
    run.train_end(250)  # the final state is scored too
    assert run.checked_steps() == [100, 200, 250]


def test_epoch_strategy_checks_every_epoch(tmp_path, monkeypatch):
    run = FakeRun(
        tmp_path, monkeypatch, scores=[1.5, 1.4], early_stopping_strategy="epoch"
    )
    run.step_end(100)  # steps do not matter for this strategy
    run.epoch_end(130)
    run.epoch_end(260)
    run.train_end(260)  # this step was just checked: no second check
    assert run.checked_steps() == [130, 260]


def test_resumed_run_does_not_repeat_a_check(tmp_path, monkeypatch):
    first = FakeRun(tmp_path, monkeypatch, scores=[1.5, 1.6])
    first.step_end(100)
    first.step_end(200)

    # The run restarts from a checkpoint saved before step 200.
    resumed = FakeRun(
        tmp_path, monkeypatch, scores=[1.7], resume_from_checkpoint=True
    )
    resumed.step_end(200)
    assert resumed.checked_steps() == [100, 200]
    assert resumed.callback.checks_without_improvement == 1
    resumed.step_end(300)
    assert resumed.checked_steps() == [100, 200, 300]
    assert resumed.control.should_training_stop


# ---- going back to the best model after training ----


def test_load_best_model(tmp_path, monkeypatch):
    loaded_from = []
    monkeypatch.setattr(
        callbacks, "load_peft_weights", lambda folder: loaded_from.append(folder)
    )
    monkeypatch.setattr(
        callbacks, "set_peft_model_state_dict", lambda *args, **kwargs: None
    )
    best_model = os.path.join(str(tmp_path), "early_stopping", "best_model")

    # No check was ever scored: nothing to go back to.
    callback = make_callback(tmp_path)
    callback.record_check(100, None)
    callback.load_best_model(FakeModel())
    assert loaded_from == []

    # The last check is the best one: the model is already in that state.
    callback = make_callback(tmp_path)
    callback.record_check(100, 1.5)
    callback.record_check(200, 1.4)
    callback.load_best_model(FakeModel())
    assert loaded_from == []

    # The best check is an earlier one: its weights are loaded.
    callback = make_callback(tmp_path)
    callback.record_check(100, 1.4)
    callback.record_check(200, 1.5)
    callback.load_best_model(FakeModel())
    assert loaded_from == [best_model]

from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
import torch
from atomgpt.inverse_models.utils import (
    text2atoms,
)
import json
import math
import os
import random
import subprocess
import time
from datetime import datetime

import pandas as pd
from peft.utils import load_peft_weights, set_peft_model_state_dict

# Length of the AMD vectors that ccRMSD compares (atombench's default).
AMD_K = 100


class ExampleTrainerCallbackNew(TrainerCallback):
    def __init__(
        self,
        some_tokenized_dataset,
        tokenizer,
        max_length=2048,
        batch_size=4,
        # max_samples=10,
        run_every="step",
        callback_samples=2,
    ):
        """
        Args:
            run_every: "epoch" or "step"
        """
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.batch_size = batch_size
        self.run_every = run_every

        # Pre-select a smaller sample dataset for speed
        self.sample_dataset = some_tokenized_dataset.select(
            range(min(callback_samples, len(some_tokenized_dataset)))
        )

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        if self.run_every == "step":
            self._run_generation(**kwargs)

    def on_epoch_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        if self.run_every == "epoch":
            self._run_generation(**kwargs)

    def _run_generation(self, **kwargs):
        model = kwargs["model"]
        model.eval()

        B = self.batch_size
        with torch.no_grad():
            for i in range(0, len(self.sample_dataset), B):
                batch = self.sample_dataset[i : i + B]

                prompts = []
                targets = []
                print("batch", batch, type(batch))

                # Generate predictions in batch
                generated_ids = model.generate(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    max_new_tokens=self.max_length,
                    do_sample=False,
                )

                generated_texts = self.tokenizer.batch_decode(
                    generated_ids, skip_special_tokens=True
                )
                for j, k in zip(batch["output"], generated_texts):
                    print("Target", j)
                    print("Predicted", k)
                    print()
                # """
                for j, (prompt, gen_text, target) in enumerate(
                    zip(prompts, generated_texts, targets)
                ):
                    # Remove prompt from generated output
                    predicted_answer = (
                        gen_text[len(prompt) :].strip()
                        if gen_text.startswith(prompt)
                        else gen_text.strip()
                    )

                    # Optional: convert text to atom structure (if available)
                    target_atoms = text2atoms("\n" + target)
                    predicted_atoms = text2atoms(predicted_answer)

                    print(f"\n🔹 Sample {i + j}")
                    print(f"🔸 Prompt   :\n{prompt}")
                    print(f"🔸 Target   :\n{target_atoms}")
                    print(f"🔸 Predicted:\n{predicted_atoms}")
                # """


class PrintGPUUsageCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        try:
            gpu_info = subprocess.check_output(["nvidia-smi"]).decode("utf-8")
            print(gpu_info)
        except Exception as e:
            print("Error fetching GPU info:", e)


class ExampleTrainerCallback(TrainerCallback):
    def __init__(
        self,
        some_tokenized_dataset,
        tokenizer,
        max_length=2048,
        run_every="step",
        callback_samples=2,
    ):
        """
        Args:
            run_every: "epoch" or "step"
        """
        super().__init__()
        self.some_tokenized_dataset = some_tokenized_dataset
        self.tokenizer = tokenizer
        # self.max_new_tokens = max_new_tokens
        self.run_every = run_every
        self.max_length = max_length
        self.callback_samples = callback_samples

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        if self.run_every == "step":
            self._run_generation(args, state, control, **kwargs)

    def on_epoch_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        if self.run_every == "epoch":
            self._run_generation(args, state, control, **kwargs)

    def _run_generation(self, args, state, control, **kwargs):
        # print("🧠 Generating predictions...")

        model = kwargs["model"]
        model.eval()

        sample_dataset = (self.some_tokenized_dataset).select(
            range(min(self.callback_samples, len(self.some_tokenized_dataset)))
        )

        with torch.no_grad():
            for idx, item in enumerate(sample_dataset):
                try:
                    # Decode full input to string
                    full_input = self.tokenizer.decode(
                        item["input_ids"], skip_special_tokens=True
                    )

                    # Extract prompt up to '### Output:'
                    if "### Output:" in full_input:
                        prompt = (
                            full_input.split("### Output:")[0] + "### Output:"
                        )
                    else:
                        prompt = full_input

                    # Re-tokenize the trimmed prompt
                    encoded_prompt = self.tokenizer(
                        prompt, return_tensors="pt"
                    ).to(model.device)

                    # Generate continuation from the prompt
                    generated_ids = model.generate(
                        input_ids=encoded_prompt["input_ids"],
                        attention_mask=encoded_prompt.get(
                            "attention_mask", None
                        ),
                        max_new_tokens=self.max_length,
                        # max_new_tokens=self.max_new_tokens,
                        do_sample=False,  # deterministic output
                    )

                    # Decode full output
                    generated_text = self.tokenizer.decode(
                        generated_ids[0], skip_special_tokens=True
                    )
                    print(f"\n🔹 Sample {idx}")
                    print("generated_text", generated_text.replace("\n", " "))
                    # Optional: remove prompt from generated text to isolate prediction
                    if generated_text.startswith(prompt):
                        predicted_answer = generated_text[
                            len(prompt) :
                        ].strip()
                    else:
                        predicted_answer = generated_text.strip()
                    predicted_answer = "\n" + predicted_answer
                    # Get human-written target
                    target_text = "\n" + (item.get("output", "<no target>"))
                    # print("target_text", target_text)
                    # print("predicted_answer", predicted_answer)
                    target_text = text2atoms(target_text)
                    print(f"🔸 Target   :\n{target_text}")
                    # print('target_text2',target_text)
                    predicted_answer = text2atoms(predicted_answer)
                    # print(f"🔸 Prompt   :\n{prompt}")
                    print(f"🔸 Predicted:\n{predicted_answer}")
                except Exception:
                    pass


def date_time(seconds):
    """Turn a time.time() value into the local date and time with UTC offset.

    Example: 2026-12-02T10:31:07-05:00
    """
    local = datetime.fromtimestamp(seconds).astimezone()
    return local.isoformat(timespec="seconds")


def load_ccrmsd_function():
    """Return the function from atombench that computes ccRMSD."""
    try:
        from atombench.cli import _compute_ccrmse
    except ImportError as error:
        raise ImportError(
            "Early stopping scores the validation structures with atombench "
            "(https://github.com/atomgptlab/atombench). Install it, or add its "
            "folder to PYTHONPATH."
        ) from error
    return _compute_ccrmse


class CcrmsdEarlyStopping(TrainerCallback):
    """Stop training when the validation ccRMSD stops improving.

    At each check, structures are generated for the validation records and
    scored with ccRMSD from atombench (lower is better). The model of the
    best check is saved. Training stops when early_stopping_patience checks
    in a row have brought no improvement.

    A check runs at the end of every epoch, or every early_stopping_steps
    steps, and once more when training ends.

    Everything is written to output_dir/early_stopping:

        step_0000500.csv   the structures generated at that step
        best_model/        the model of the best check so far
        state.json         the best score, the patience count and every check
    """

    def __init__(self, config, records, tokenizer, generate):
        """
        Args:
            config: the training config (TrainingPropConfig).
            records: the validation records.
            generate: function(records, model, tokenizer, csv_out, config)
                that writes the structures generated for records to csv_out.
        """
        super().__init__()
        self.config = config
        self.tokenizer = tokenizer
        self.generate = generate

        # The same records are scored at every check, so that the scores of
        # different checks can be compared.
        records = list(records)
        num_val = config.early_stopping_num_val
        if num_val is not None and num_val < len(records):
            records = random.Random(config.seed_val).sample(records, num_val)
        self.records = records

        self.folder = os.path.join(config.output_dir, "early_stopping")
        self.best_model_dir = os.path.join(self.folder, "best_model")
        self.state_file = os.path.join(self.folder, "state.json")
        os.makedirs(self.folder, exist_ok=True)

        self.best_ccrmsd = None
        self.best_step = None
        self.checks_without_improvement = 0
        self.checks = []  # one entry per check, in order

        # A run that continues from a checkpoint also continues its count.
        if config.resume_from_checkpoint and os.path.exists(self.state_file):
            self.load_state()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        every = self.config.early_stopping_steps
        if (
            self.config.early_stopping_strategy == "steps"
            and state.global_step % every == 0
        ):
            self.check(model, state, control)

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        if self.config.early_stopping_strategy == "epoch":
            self.check(model, state, control)

    def on_train_end(self, args, state, control, model=None, **kwargs):
        # The final state is scored too, so that it can be the best one.
        self.check(model, state, control)

    def check(self, model, state, control):
        """Score the model as it is now; stop training if out of patience."""
        step = state.global_step
        # A step is checked only once. This matters when training ends on a
        # step that was just checked, and after continuing from a checkpoint.
        if self.checks and step <= self.checks[-1]["step"]:
            return

        t_check_start = time.time()
        csv_out = os.path.join(self.folder, f"step_{step:07d}.csv")
        self.generate(self.records, model, self.tokenizer, csv_out, self.config)
        predictions = pd.read_csv(csv_out)
        valid_fraction = len(predictions) / len(self.records)

        # ccRMSD only counts structures that could be read. A check with too
        # few of them could score well on those few, so it gets no score.
        ccrmsd = None
        if valid_fraction >= self.config.early_stopping_min_valid_fraction:
            compute_ccrmsd = load_ccrmsd_function()
            value, n_scored = compute_ccrmsd(predictions, AMD_K)
            if math.isfinite(value):
                ccrmsd = value

        t_check_end = time.time()
        result = self.record_check(
            step, ccrmsd, valid_fraction,
            check_start=t_check_start,
            check_stop=t_check_end,
        )
        if result == "improved":
            model.save_pretrained(self.best_model_dir)
        self.save_state()

        print(f"Early stopping check at step {step}:")
        print(f"  valid structures: {valid_fraction:.0%}")
        if result == "skipped":
            print("  too few valid structures to score; this check is skipped")
        else:
            print(f"  validation ccRMSD: {ccrmsd:.4f} ({result})")
            print(f"  best so far: {self.best_ccrmsd:.4f} at step {self.best_step}")
            print(
                f"  checks without improvement: {self.checks_without_improvement}"
                f" of {self.config.early_stopping_patience}"
            )

        if self.out_of_patience():
            print("Early stopping: out of patience, training stops here.")
            control.should_training_stop = True

    def record_check(self, step, ccrmsd, valid_fraction=None,
                     check_start=None, check_stop=None):
        """Update the best score and the patience count after one check.

        ccrmsd is None for a check that could not be scored. Such a check is
        skipped: it cannot be the best and does not use up any patience.

        check_start and check_stop are the time.time() values from when the
        check began and ended. They are stored with the check as date-times,
        together with the seconds between them.

        Returns "improved", "no improvement" or "skipped".
        """
        if ccrmsd is None:
            result = "skipped"
        elif (
            self.best_ccrmsd is None
            or ccrmsd < self.best_ccrmsd - self.config.early_stopping_min_delta
        ):
            result = "improved"
            self.best_ccrmsd = ccrmsd
            self.best_step = step
            self.checks_without_improvement = 0
        else:
            result = "no improvement"
            self.checks_without_improvement += 1

        entry = {
            "step": step,
            "valid_fraction": valid_fraction,
            "ccrmsd": ccrmsd,
            "result": result,
        }
        if check_start is not None and check_stop is not None:
            entry["check_start"] = date_time(check_start)
            entry["check_stop"] = date_time(check_stop)
            entry["check_seconds"] = round(check_stop - check_start, 2)
        self.checks.append(entry)
        return result

    def out_of_patience(self):
        patience = self.config.early_stopping_patience
        return self.checks_without_improvement >= patience

    def save_state(self):
        total_val_seconds = sum(
            c.get("check_seconds", 0) for c in self.checks
        )
        state = {
            "best_ccrmsd": self.best_ccrmsd,
            "best_step": self.best_step,
            "checks_without_improvement": self.checks_without_improvement,
            "total_validation_seconds": round(total_val_seconds, 2),
            "checks": self.checks,
        }
        with open(self.state_file, "w") as f:
            json.dump(state, f, indent=4)

    def load_state(self):
        with open(self.state_file) as f:
            state = json.load(f)
        self.best_ccrmsd = state["best_ccrmsd"]
        self.best_step = state["best_step"]
        self.checks_without_improvement = state["checks_without_improvement"]
        self.checks = state["checks"]
        print("Early stopping: continuing from", self.state_file)

    def load_best_model(self, model):
        """Put the weights of the best check back into the model."""
        if self.best_step is None:
            print(
                "Early stopping: no check could be scored, so the final "
                "model is the last state of training."
            )
            return
        print(
            f"Early stopping: the final model is the one from step "
            f"{self.best_step} (validation ccRMSD {self.best_ccrmsd:.4f})."
        )
        if self.best_step == self.checks[-1]["step"]:
            return  # the model already is in its best state
        weights = load_peft_weights(self.best_model_dir)
        set_peft_model_state_dict(
            model, weights, adapter_name=model.active_adapter
        )

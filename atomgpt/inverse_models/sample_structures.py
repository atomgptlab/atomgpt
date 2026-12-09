"""Sample many crystal structures per material from a trained text model.

Training (atomgpt_inverse_train) writes one structure per test material,
always picking the most likely next token. This script instead draws every
token at random from the probabilities the model assigns, so each material
gets many different structures. Those show how spread out the model's answers
are for one material.

For each material the script keeps sampling until --num_parsed sampled texts
could be read as a crystal structure, and stops at --max_outputs sampled
texts for that material no matter what.

    python -m atomgpt.inverse_models.sample_structures \\
        --config_name <config.json of the finished training run> \\
        --ids_file <text file, one test-set id per line> \\
        --output_dir <where to write>

Files written in --output_dir:

    materials.jsonl  one line per material: the true structure and the one
                     structure made by always picking the most likely token
    samples.jsonl    one line per sampled text, written as soon as it exists
    crashes.jsonl    one line per generation batch that failed with a
                     software error (such a batch gives no sampled texts and
                     is not counted toward --max_outputs)
    summary.json     written at the end: the counts for every material

The script can be started again with the same arguments after it was
interrupted: it reads samples.jsonl and carries on from there.
"""

import argparse
import json
import os
import random
import time

import torch
from jarvis.db.jsonutils import loadjson
from jarvis.io.vasp.inputs import Poscar
from peft import PeftModel

from atomgpt.inverse_models.inverse_models import (
    TrainingPropConfig,
    _validate_atoms,
    load_alpaca_dataset,
    longest_output_tokens,
)
from atomgpt.inverse_models.loader import FastLanguageModel
from atomgpt.inverse_models.utils import gen_atoms_batch, text2atoms


def read_lines(path):
    """Return the rows of a .jsonl file, or an empty list if there is no file."""
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def add_line(path, row):
    """Add one row to a .jsonl file and make sure it reaches the disk."""
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config_name", required=True)
    parser.add_argument("--ids_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_parsed", type=int, default=30)
    parser.add_argument("--max_outputs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=676767)
    parser.add_argument(
        "--max_crashes_in_a_row",
        type=int,
        default=20,
        help="Give up after this many failed generation batches in a row.",
    )
    args = parser.parse_args()

    config = TrainingPropConfig(**loadjson(args.config_name))
    os.makedirs(args.output_dir, exist_ok=True)
    materials_path = os.path.join(args.output_dir, "materials.jsonl")
    samples_path = os.path.join(args.output_dir, "samples.jsonl")
    crashes_path = os.path.join(args.output_dir, "crashes.jsonl")
    summary_path = os.path.join(args.output_dir, "summary.json")
    slurm_job_id = os.environ.get("SLURM_JOB_ID", "")

    # The materials: the test records with the requested ids.
    with open(args.ids_file) as f:
        ids = [line.strip() for line in f if line.strip()]
    m_train, m_val, m_test = load_alpaca_dataset(config.alpaca_dataset_path)
    test_by_id = {record["id"]: record for record in m_test}
    records = [test_by_id[i] for i in ids]
    print("Materials:", ids)

    # The model: the base model plus the weights saved at the end of training.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.model_name,
        max_seq_length=config.max_seq_length,
        dtype=config.dtype,
        load_in_4bit=config.load_in_4bit,
        trust_remote_code=config.trust_remote_code,
    )
    if hasattr(tokenizer, "tokenizer"):
        tokenizer = tokenizer.tokenizer
    model = PeftModel.from_pretrained(model, config.model_save_path)
    FastLanguageModel.for_inference(model)
    print("Trained weights loaded from", config.model_save_path)
    print("The model's own generation defaults (overridden when sampling):")
    print(model.generation_config)

    # Same limit on generated tokens as in training: the longest output of
    # any record plus a small margin.
    max_new_tokens = 25 + max(
        longest_output_tokens(split, tokenizer)
        for split in (m_train, m_val, m_test)
    )
    print("max_new_tokens", max_new_tokens)

    def generate(batch, sample):
        """Generate one text per record; return one row per record."""
        atoms_list, texts = gen_atoms_batch(
            prompts=[record["input"] for record in batch],
            instructions=[
                record.get("instruction", config.instruction)
                for record in batch
            ],
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            alpaca_prompt=config.alpaca_prompt,
            sample=sample,
            return_text=True,
        )
        rows = []
        for record, atoms, text in zip(batch, atoms_list, texts):
            # A structure with a lattice that is not a finite number counts
            # as not parsed, the same as in the test step of training.
            parsed, why_not = _validate_atoms(atoms)
            rows.append(
                {
                    "id": record["id"],
                    "parsed": parsed,
                    "why_not_parsed": why_not,
                    "text": text,
                    "poscar": Poscar(atoms).to_string() if parsed else "",
                }
            )
        return rows

    # Once per material: the true structure, and the structure made by always
    # picking the most likely token. The second one should repeat the test
    # prediction of the training run, which shows the right weights are loaded.
    if not os.path.exists(materials_path):
        try:
            greedy_rows = generate(records, sample=False)
        except Exception as error:
            print("Generation with the most likely tokens failed:", error)
            add_line(
                crashes_path,
                {
                    "step": "most likely tokens",
                    "error": f"{type(error).__name__}: {error}",
                    "ids": ids,
                    "slurm_job_id": slurm_job_id,
                    "time": now(),
                },
            )
            greedy_rows = [
                {"parsed": False, "why_not_parsed": "crash", "text": "", "poscar": ""}
                for record in records
            ]
        for record, greedy in zip(records, greedy_rows):
            target = text2atoms("\n" + record["output"])
            add_line(
                materials_path,
                {
                    "id": record["id"],
                    "target_text": record["output"],
                    "target_poscar": Poscar(target).to_string(),
                    "most_likely_parsed": greedy["parsed"],
                    "most_likely_why_not_parsed": greedy["why_not_parsed"],
                    "most_likely_text": greedy["text"],
                    "most_likely_poscar": greedy["poscar"],
                },
            )

    # What an earlier, interrupted run of this script already sampled.
    outputs_used = {i: 0 for i in ids}
    parsed_so_far = {i: 0 for i in ids}
    earlier_samples = read_lines(samples_path)
    for row in earlier_samples:
        outputs_used[row["id"]] += 1
        parsed_so_far[row["id"]] += int(row["parsed"])
    crashed_batches = len(
        [row for row in read_lines(crashes_path) if row.get("step") == "sampling"]
    )
    batch_number = max([row["batch"] for row in earlier_samples], default=0)

    # A run that carries on from earlier samples must not repeat their random
    # draws, so its seed is moved on by the number of texts already sampled.
    seed = args.seed + len(earlier_samples)
    torch.manual_seed(seed)
    shuffler = random.Random(seed)
    print("Seed for this run:", seed)

    crashes_in_a_row = 0
    while True:
        # One request per text still to be sampled. A material asks for as
        # many texts as it still lacks parsed structures, but never for more
        # than it has left before reaching --max_outputs.
        requests = []
        for record in records:
            i = record["id"]
            still_needed = args.num_parsed - parsed_so_far[i]
            still_allowed = args.max_outputs - outputs_used[i]
            requests += [record] * max(0, min(still_needed, still_allowed))
        if not requests:
            break
        # Shuffled, so that a batch which crashed is not tried again in
        # exactly the same form.
        shuffler.shuffle(requests)
        batch = requests[: config.gen_batch_size]
        batch_number += 1

        try:
            rows = generate(batch, sample=True)
        except Exception as error:
            # A software error loses the whole batch. Its texts were never
            # made, so nothing is counted; the crash itself is recorded.
            crashed_batches += 1
            crashes_in_a_row += 1
            print(f"Batch {batch_number} crashed:", error)
            add_line(
                crashes_path,
                {
                    "step": "sampling",
                    "batch": batch_number,
                    "error": f"{type(error).__name__}: {error}",
                    "ids": [record["id"] for record in batch],
                    "slurm_job_id": slurm_job_id,
                    "time": now(),
                },
            )
            if crashes_in_a_row >= args.max_crashes_in_a_row:
                raise
            continue
        crashes_in_a_row = 0

        for row in rows:
            i = row["id"]
            outputs_used[i] += 1
            parsed_so_far[i] += int(row["parsed"])
            row["output_number"] = outputs_used[i]
            row["batch"] = batch_number
            row["seed"] = seed
            row["slurm_job_id"] = slurm_job_id
            row["time"] = now()
            add_line(samples_path, row)
        print(
            f"Batch {batch_number}: {len(rows)} texts,",
            sum(row["parsed"] for row in rows),
            "parsed",
        )

    # Materials that used up all their texts without enough parsed structures.
    short = [i for i in ids if parsed_so_far[i] < args.num_parsed]
    summary = {
        "finished": now(),
        "config_name": args.config_name,
        "model_name": config.model_name,
        "trained_weights": config.model_save_path,
        "dataset": config.alpaca_dataset_path,
        "sampling": "do_sample=True, temperature=1.0, top_k=0, top_p=1.0",
        "seed": args.seed,
        "num_parsed_wanted": args.num_parsed,
        "max_outputs": args.max_outputs,
        "max_new_tokens": max_new_tokens,
        "gen_batch_size": config.gen_batch_size,
        "crashed_batches": crashed_batches,
        "materials_with_too_few_parsed": short,
        "materials": {
            i: {"outputs": outputs_used[i], "parsed": parsed_so_far[i]}
            for i in ids
        },
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4)
    print(json.dumps(summary, indent=4))
    if crashed_batches:
        print(f"WARNING: {crashed_batches} generation batches crashed; see {crashes_path}")
    if short:
        print(
            f"WARNING: {len(short)} materials reached {args.max_outputs} sampled "
            f"texts with fewer than {args.num_parsed} parsed structures: {short}"
        )


if __name__ == "__main__":
    main()

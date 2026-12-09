from typing import Optional
from atomgpt.inverse_models.loader import FastLanguageModel

# from unsloth import FastLanguageModel
from atomgpt.inverse_models.callbacks import (
    PrintGPUUsageCallback,
    ExampleTrainerCallback,
    CcrmsdEarlyStopping,
    date_time,
    load_ccrmsd_function,
)
from transformers import (
    TrainingArguments,
)
import torch
from atomgpt.inverse_models.utils import (
    gen_atoms_batch,
    text2atoms,
    get_crystal_string_t,
    get_figlet,
)
from trl import SFTTrainer, SFTConfig
from peft import PeftModel
from torch.nn.utils.rnn import pad_sequence
from transformers.trainer_utils import get_last_checkpoint
from datasets import load_dataset, load_from_disk
import datasets
import traceback

# datasets 3.6 imports torchvision.io.VideoReader when torchvision is installed,
# and newer torchvision no longer has it. The setting is only used for video
# data, which is not used here, so tell datasets to leave torchvision alone.
datasets.config.TORCHVISION_AVAILABLE = False
from functools import partial
from jarvis.core.atoms import Atoms
from jarvis.db.jsonutils import loadjson, dumpjson
from tqdm import tqdm
import pprint
from jarvis.io.vasp.inputs import Poscar
import csv
import os
import numpy as np
from pydantic_settings import BaseSettings
import sys
import json
import argparse
from typing import Literal
import time
from jarvis.core.composition import Composition

# from atomgpt.inverse_models.custom_trainer import CustomSFTTrainer

parser = argparse.ArgumentParser(
    description="Atomistic Generative Pre-trained Transformer."
)
parser.add_argument(
    "--config_name",
    default="alignn/examples/sample_data/config_example.json",
    help="Name of the config file",
)


def _detect_presharded_root(id_prop_path: str, config) -> Optional[str]:
    """
    Detect a presharded HF dataset saved by preshard_dataset.py in the directory
    containing id_prop.csv (or a subdirectory of it). We look for:
        <candidate>/alpaca/dataset_dict.json
    """
    base_dir = os.path.dirname(os.path.abspath(id_prop_path))
    candidates = []

    tok_cls = getattr(config, "tokenizer_class", None)
    if tok_cls:
        candidates.append(os.path.join(base_dir, str(tok_cls)))

    candidates.append(base_dir)

    try:
        for name in sorted(os.listdir(base_dir)):
            p = os.path.join(base_dir, name)
            if os.path.isdir(p):
                candidates.append(p)
    except Exception:
        pass

    seen = set()
    for root in candidates:
        if root in seen:
            continue
        seen.add(root)
        alpaca_dir = os.path.join(root, "alpaca")
        if os.path.isdir(alpaca_dir) and os.path.exists(
            os.path.join(alpaca_dir, "dataset_dict.json")
        ):
            return root

    return None


# Adapted from https://github.com/unslothai/unsloth
class TrainingPropConfig(BaseSettings):
    """Training config defaults and validation."""

    id_prop_path: Optional[str] = "atomgpt/examples/inverse_model/id_prop.csv"
    # Directory written by datasets.save_to_disk() that already holds alpaca
    # records (see load_alpaca_dataset). When set, the records are used as
    # they are and id_prop_path is ignored.
    alpaca_dataset_path: Optional[str] = None
    prefix: str = "atomgpt_run"
    model_name: str = "knc6/atomgpt_mistral_tc_supercon"
    batch_size: int = 2
    num_epochs: int = 2
    logging_steps: int = 1
    dataset_num_proc: int = 2
    seed_val: int = 3407
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    num_train: Optional[int] = None
    num_test: Optional[int] = None
    test_ratio: Optional[float] = 0.2
    val_ratio: Optional[float] = 0.0
    model_save_path: str = "atomgpt_lora_model"
    lora_rank: Optional[int] = 16
    lora_alpha: Optional[int] = 16
    loss_type: str = "default"
    optim: str = "adamw_8bit"
    id_tag: str = "id"
    separator: str = ","
    prop: str = "Tc_supercon"
    output_dir: str = "outputs"
    csv_out: str = "AI-AtomGen-prop-dft_3d-test-rmse.csv"
    chem_info: Literal["none", "formula", "element_list", "element_dict"] = (
        "formula"
    )
    file_format: Literal["poscar", "xyz", "pdb"] = "poscar"
    save_strategy: Literal["epoch", "steps", "no"] = "steps"
    save_steps: int = 2
    callback_samples: int = 2
    max_seq_length: int = (
        2048  # Choose any! We auto support RoPE Scaling internally!
    )
    dtype: Optional[str] = None
    # None for auto detection. Float16 for Tesla T4, V100, Bfloat16 for Ampere+
    load_in_4bit: bool = True
    # True  # Use 4bit quantization to reduce memory usage. Can be False.
    instruction: str = "Below is a description of a superconductor material."
    alpaca_prompt: str = (
        "### Instruction:\n{}\n### Input:\n{}\n### Output:\n{}"
    )
    output_prompt: str = (
        " Generate atomic structure description with lattice lengths, angles, coordinates and atom types."
    )
    num_val: Optional[int] = None
    hp_cfg_path: Optional[str] = "hp_search_config.json"
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    # Learning rate schedule. The rate climbs from 0 to learning_rate during
    # the warmup, then falls back to 0 over the rest of training: large steps
    # early on, fine steps towards the end.
    learning_rate: float = 2e-4
    # Shape of the fall after the warmup: "linear", "cosine", ...
    lr_scheduler_type: str = "linear"
    # The warmup lasts this fraction of all training steps ...
    warmup_ratio: float = 0.05
    # ... unless warmup_steps is above 0, which gives its length in steps.
    warmup_steps: int = 0
    logging_steps: int = 10
    per_device_eval_batch_size: int = 2
    evaluation_strategy: Literal["epoch", "steps", "no"] = "steps"
    eval_steps: int = 2
    report_to: str = "none"
    tokenizer_class: Optional[str] = "none"
    # Gradient checkpointing saves GPU memory but makes training about 25%
    # slower. Turn it on only if training runs out of memory.
    gradient_checkpointing: bool = False
    # Put records of similar length in the same batch, so less padding is needed.
    group_by_length: bool = True
    # Number of test records generated together.
    gen_batch_size: int = 8
    # The split whose structures are generated and written to csv_out after
    # training. The hyperparameter search uses "validation".
    eval_split: Literal["test", "validation"] = "test"
    # Continue from the last checkpoint in output_dir instead of starting over.
    # Off by default: a checkpoint left by an older config would be reused.
    resume_from_checkpoint: bool = False
    # Early stopping. During training, structures are generated for the
    # validation records and scored with ccRMSD (needs atombench). Training
    # stops when the score has stopped improving, and the model that is saved
    # is the one from the best check. The dataset needs validation records.
    early_stopping: bool = False
    # Training stops after this many checks in a row without improvement.
    early_stopping_patience: int = 3
    # A check is an improvement only if its ccRMSD is lower than the best so
    # far by more than this amount. 0.0 means any drop counts.
    early_stopping_min_delta: float = 0.0
    # When a check runs: at the end of every epoch, or every
    # early_stopping_steps training steps.
    early_stopping_strategy: Literal["epoch", "steps"] = "epoch"
    early_stopping_steps: int = 500
    # Number of validation records scored at each check. None means all of
    # them. A check generates a structure for each one, so fewer is faster.
    early_stopping_num_val: Optional[int] = None
    # ccRMSD only counts structures that could be read. A check with a
    # smaller share of readable structures than this is skipped: it cannot be
    # the best check and it does not count as a check without improvement.
    early_stopping_min_valid_fraction: float = 0.8
    trust_remote_code: bool = False


def get_input(config=None, chem="", val=10):
    if config.chem_info == "none":
        prefix = ""
    elif config.chem_info == "element_list":
        prefix = (
            "The chemical elements are "
            + chem  # atoms.composition.search_string
            + " . "
        )
    elif config.chem_info == "element_dict":
        prefix = (
            "The chemical contents are "
            + chem  # atoms.composition.search_string
            + " . "
        )
    elif config.chem_info == "formula":
        prefix = (
            "The chemical formula is "
            + chem  # atoms.composition.reduced_formula
            + " . "
        )

    inp = (
        prefix
        + "The  "
        + config.prop
        + " is "
        + str(val)
        + "."
        + config.output_prompt
    )
    return inp


def make_alpaca_json(
    dataset=[],
    jids=[],
    # prop="Tc_supercon",
    # instruction="",
    include_jid=False,
    # chem_info="",
    # output_prompt="",
    config=None,
):
    mem = []
    jids = set(jids)  # a set makes each "in jids" test below instant
    print("config.prop", config.prop)
    for i in dataset:
        if i[config.prop] != "na" and i[config.id_tag] in jids:
            atoms = Atoms.from_dict(i["atoms"])
            info = {}
            if include_jid:
                info["id"] = i[config.id_tag]
            info["instruction"] = config.instruction
            if config.chem_info == "none":
                chem = ""
            elif config.chem_info == "element_list":
                chem = atoms.composition.search_string
            elif config.chem_info == "element_dict":
                comp = Composition.from_string(
                    atoms.composition.reduced_formula
                )
                chem = comp.to_dict()
                chem = str(dict(sorted(chem.items())))
            elif config.chem_info == "formula":
                chem = atoms.composition.reduced_formula

            inp = get_input(config=config, val=i[config.prop], chem=chem)
            info["input"] = inp

            info["output"] = get_crystal_string_t(atoms)
            mem.append(info)
    return mem


def load_alpaca_dataset(path):
    """Read ready-made alpaca records from a datasets.save_to_disk() directory.

    The dataset needs 'train' and 'test' splits, optionally a 'validation'
    (or 'val') split, and 'instruction', 'input' and 'output' columns; an 'id'
    column, if present, labels the rows of the test csv.

    Returns (train, val, test) lists of records; val is empty when the dataset
    has no validation split.
    """
    ds = load_from_disk(path)
    if not hasattr(ds, "keys"):
        raise ValueError(f"{path} is a single split, not a DatasetDict.")
    missing = [s for s in ("train", "test") if s not in ds]
    if missing:
        raise ValueError(f"{path} has no {missing} split; found {list(ds.keys())}.")
    val_name = next((s for s in ("validation", "val") if s in ds), None)
    names = ["train", "test"] + ([val_name] if val_name else [])
    for name in names:
        absent = {"instruction", "input", "output"} - set(ds[name].column_names)
        if absent:
            raise ValueError(
                f"{path} split '{name}' is missing columns {sorted(absent)}."
            )
    return (
        ds["train"].to_list(),
        ds[val_name].to_list() if val_name else [],
        ds["test"].to_list(),
    )


def pad_batch(records, pad_token_id):
    """Stack tokenized records into one training batch.

    Records are padded on the right, only as far as the longest record in
    this batch. The padding gets label -100, which the loss ignores.
    """
    token_ids = [record["input_ids"] for record in records]
    input_ids = pad_sequence(
        token_ids, batch_first=True, padding_value=pad_token_id
    )
    labels = pad_sequence(token_ids, batch_first=True, padding_value=-100)
    attention_mask = (labels != -100).long()
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def formatting_prompts_func(examples, alpaca_prompt, eos_token="</s>"):
    instructions = examples["instruction"]
    inputs = examples["input"]
    outputs = examples["output"]
    texts = []
    EOS_TOKEN = eos_token
    for instruction, input, output in zip(instructions, inputs, outputs):
        # Must add EOS_TOKEN, otherwise your generation will go on forever!
        text = alpaca_prompt.format(instruction, input, output) + EOS_TOKEN
        texts.append(text)
    return {
        "text": texts,
    }


def load_model(path="", config=None):
    if config is None:
        config_file = os.path.join(path, "config.json")
        config = loadjson(config_file)
        config = TrainingPropConfig(**config)
        pprint.pprint(config.dict())
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=path,
        max_seq_length=config.max_seq_length,
        dtype=config.dtype,
        load_in_4bit=config.load_in_4bit,
        trust_remote_code=getattr(config, "trust_remote_code", False),
    )
    if hasattr(tokenizer, "tokenizer"):
        tokenizer = tokenizer.tokenizer
    FastLanguageModel.for_inference(model)
    return model, tokenizer, config


def _validate_atoms(atoms):
    if atoms is None:
        return False, "atoms_is_none"
    try:
        lat = np.asarray(getattr(atoms, "lattice_mat", None), dtype=float)
        if lat.shape != (3, 3):
            return False, f"bad_lattice_shape:{getattr(atoms,'lattice_mat',None)}"
        if not np.isfinite(lat).all():
            return False, "nonfinite_lattice"
        n = getattr(atoms, "num_atoms", None)
        if n is None or n <= 0:
            return False, f"num_atoms_invalid:{n}"
        _ = Poscar(atoms).to_string()
        return True, ""
    except Exception as e:
        return False, f"poscar_fail:{type(e).__name__}:{e}"


def _poscar_one_line(at):
    return Poscar(at).to_string().replace("\n", "\\n")


def _misses_path(csv_out, config):
    fname = getattr(config, "miss_csv", None)
    if fname is None or not str(fname).strip():
        root, ext = os.path.splitext(csv_out)
        fname = root + ".misses.csv"
    os.makedirs(os.path.dirname(os.path.abspath(fname)), exist_ok=True)
    return fname


def longest_output_tokens(records, tokenizer):
    """Return the number of tokens in the longest output among the records."""
    outputs = [i["output"] for i in records]
    if not outputs:
        return 0
    token_ids = tokenizer(outputs, add_special_tokens=False)["input_ids"]
    return max(len(ids) for ids in token_ids)


def evaluate(
    test_set=[],
    model="",
    tokenizer="",
    csv_out="out.csv",
    config="",
    max_new_tokens=1024,
    generate_batch=None,
):
    """Generate a structure for every record and write them to csv_out.

    generate_batch(records, model, tokenizer, max_new_tokens) returns one Atoms
    (or None) per record. None means the text models' gen_atoms_batch.
    """
    print("Testing\n", len(test_set))
    os.makedirs(os.path.dirname(os.path.abspath(csv_out)), exist_ok=True)
    miss_csv_out = _misses_path(csv_out, config)

    with open(csv_out, "w", newline="") as f_ok, open(
        miss_csv_out, "w", newline=""
    ) as f_miss:
        ok_writer = csv.writer(f_ok)
        miss_writer = csv.writer(f_miss)
        ok_writer.writerow(["id", "target", "prediction"])
        miss_writer.writerow(
            ["id", "stage", "error", "detail", "raw_text_preview"]
        )

        records = list(test_set)
        for start in tqdm(range(0, len(records), config.gen_batch_size)):
            batch = records[start : start + config.gen_batch_size]

            # Generate the structures for the whole batch in one go.
            batch_err = None
            try:
                if generate_batch is None:
                    generated = gen_atoms_batch(
                        prompts=[i["input"] for i in batch],
                        # Prompt with each record's own instruction, as in training.
                        instructions=[
                            i.get("instruction", config.instruction) for i in batch
                        ],
                        tokenizer=tokenizer,
                        model=model,
                        max_new_tokens=max_new_tokens,
                        alpaca_prompt=config.alpaca_prompt,
                    )
                else:
                    generated = generate_batch(batch, model, tokenizer, max_new_tokens)
            except Exception as e:
                generated = [None] * len(batch)
                batch_err = f"gen_atoms:{type(e).__name__}:{e}"
                # The whole batch is lost. Show where the error came from.
                print("Generation failed for a batch of", len(batch), "records:")
                traceback.print_exc()

            # Check and write the records of the batch one by one.
            for i, gen_mat in zip(batch, generated):
                sample_id = i.get("id", "")
                target_mat = None
                target_err = None
                try:
                    target_mat = text2atoms("\n" + i["output"])
                    ok, detail = _validate_atoms(target_mat)
                    if not ok:
                        target_err = detail
                except Exception as e:
                    target_err = f"text2atoms:{type(e).__name__}:{e}"

                if target_err:
                    miss_writer.writerow(
                        [
                            sample_id,
                            "target",
                            "invalid_target",
                            target_err,
                            (i.get("output", "")[:240]),
                        ]
                    )
                    continue

                ok, detail = _validate_atoms(gen_mat)
                if not ok:
                    miss_writer.writerow(
                        [
                            sample_id,
                            "prediction",
                            "invalid_prediction",
                            batch_err or detail,
                            "",
                        ]
                    )
                    continue

                try:
                    ok_writer.writerow(
                        [
                            sample_id,
                            _poscar_one_line(target_mat),
                            _poscar_one_line(gen_mat),
                        ]
                    )
                except Exception as e:
                    miss_writer.writerow(
                        [
                            sample_id,
                            "write",
                            "write_failed",
                            f"{type(e).__name__}:{e}",
                            "",
                        ]
                    )


def generate_during_training(
    records, model, tokenizer, csv_out, config, max_new_tokens=1024
):
    """Run evaluate() part-way through training, then carry on training."""
    FastLanguageModel.for_inference(model)
    evaluate(
        test_set=records,
        model=model,
        tokenizer=tokenizer,
        csv_out=csv_out,
        config=config,
        max_new_tokens=max_new_tokens,
    )
    FastLanguageModel.for_training(
        model, use_gradient_checkpointing=config.gradient_checkpointing
    )


def batch_evaluate(
    test_set=[],
    prompts=[],
    model="",
    tokenizer="",
    csv_out="out.csv",
    config="",
    batch_size=None,
):
    gen_atoms = []
    f = open(csv_out, "w")
    if not prompts:
        target_exists = True
        prompts = [i["input"] for i in test_set]
        ids = [i["id"] for i in test_set]
    else:
        target_exists = False
        ids = ["id-" + str(i) for i in range(len(prompts))]
    print("Testing\n", len(prompts))
    if batch_size is None:
        batch_size = len(prompts)
    outputs_decoded = []
    for batch_start in tqdm(range(0, len(prompts), batch_size)):
        batch_end = min(batch_start + batch_size, len(prompts))
        batch_prompts = prompts[batch_start:batch_end]
        # print("batch_prompts",batch_prompts)
        # Tokenize and prepare inputs
        inputs = tokenizer(
            [
                config.alpaca_prompt.format(config.instruction, msg, "")
                for msg in batch_prompts
            ],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config.max_seq_length,
        ).to("cuda")

        # Generate outputs using the model
        outputs = model.generate(
            **inputs,
            max_new_tokens=config.max_seq_length,
            use_cache=True,
        )

        # Decode outputs
        outputs_decoded_temp = tokenizer.batch_decode(outputs)
        # print('outputs_decoded_temp',outputs_decoded_temp)
        for output in outputs_decoded_temp:
            outputs_decoded.append(
                output.replace("<unk>", "")
                .split("### Output:")[1]
                .strip("</s>")
            )

    # print("outputs_decoded", outputs_decoded)
    f.write("id,target,prediction\n")

    for ii, i in tqdm(enumerate(outputs_decoded), total=len(outputs_decoded)):
        try:
            # print("outputs_decoded[ii]",i)
            atoms = text2atoms(i)
            gen_mat = Poscar(atoms).to_string().replace("\n", "\\n")
            gen_atoms.append(atoms.to_dict())
            if target_exists:
                target_mat = (
                    Poscar(text2atoms("\n" + i["output"]))
                    .to_string()
                    .replace("\n", "\\n")
                )
            else:
                target_mat = ""
            # print("target_mat", target_mat)
            # print("genmat", gen_mat)
            line = ids[ii] + "," + target_mat + "," + gen_mat + "\n"
            f.write(line)
            # print()
        except Exception as exp:
            print("Error", exp)
            pass
    f.close()
    return gen_atoms


def main(config_file=None):
    if config_file is None:

        args = parser.parse_args(sys.argv[1:])
        config_file = args.config_name
    if not torch.cuda.is_available():
        raise ValueError("Currently model training is possible with GPU only.")
    figlet = get_figlet()
    print(figlet)
    t1 = time.time()
    print("config_file", config_file)
    config = loadjson(config_file)
    config = TrainingPropConfig(**config)
    cfg_dir = os.path.dirname(os.path.abspath(config_file))
    def _bench_path(p: str) -> str:
        p = str(p)
        if not p.strip():
            return p
        if os.path.isabs(p):
            return os.path.join(cfg_dir, os.path.basename(p))
        return os.path.join(cfg_dir, p)
    config.csv_out = _bench_path(config.csv_out)
    if getattr(config, "miss_csv", None):
        config.miss_csv = _bench_path(config.miss_csv)
    pprint.pprint(config.dict())
    if not os.path.exists(config.output_dir):
        os.makedirs(config.output_dir)
    if not os.path.exists(config.model_save_path):
        os.makedirs(config.model_save_path)
    tmp = config.dict()
    f = open(os.path.join(config.output_dir, "config.json"), "w")
    f.write(json.dumps(tmp, indent=4))
    f.close()
    f = open(os.path.join(config.model_save_path, "config.json"), "w")
    f.write(json.dumps(tmp, indent=4))
    f.close()
    id_prop_path = config.id_prop_path
    use_alpaca_dataset = bool(config.alpaca_dataset_path)
    if not use_alpaca_dataset and not id_prop_path:
        raise ValueError("Set id_prop_path or alpaca_dataset_path in the config.")
    run_path = os.path.dirname(id_prop_path) if id_prop_path else ""
    num_train = config.num_train
    num_test = config.num_test
    # model_name = config.model_name
    callback_samples = config.callback_samples
    # loss_function = config.loss_function
    # id_prop_path = os.path.join(run_path, id_prop_path)
    preshard_root = (
        None
        if use_alpaca_dataset
        else _detect_presharded_root(id_prop_path, config)
    )
    use_presharded = preshard_root is not None

    if use_presharded:
        print("Using presharded dataset root:", preshard_root)

        alpaca_dir = os.path.join(preshard_root, "alpaca")
        tok_dir = os.path.join(preshard_root, "tokenized")

        if not os.path.exists(os.path.join(alpaca_dir, "dataset_dict.json")):
            raise FileNotFoundError(f"Missing alpaca dataset_dict.json at: {alpaca_dir}")
        if not os.path.exists(os.path.join(tok_dir, "dataset_dict.json")):
            raise FileNotFoundError(f"Missing tokenized dataset_dict.json at: {tok_dir}")

        ds_alpaca = load_from_disk(alpaca_dir)
        ds_tok = load_from_disk(tok_dir)

        if "train" not in ds_tok:
            raise ValueError(f"Tokenized dataset missing 'train' split. Splits={list(ds_tok.keys())}")

        tokenized_train = ds_tok["train"]
        tokenized_eval = ds_tok["validation"]

        need = {"input_ids", "attention_mask"}
        missing = sorted(list(need - set(tokenized_train.column_names)))
        if missing:
            raise ValueError(
                f"Tokenized train split missing columns={missing}. "
                f"Have={tokenized_train.column_names}"
            )

        if "labels" not in tokenized_train.column_names:
            _tok = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
            if _tok.pad_token is None:
                _tok.pad_token = _tok.eos_token or _tok.unk_token
            pad_id = _tok.pad_token_id

            def _add_labels(batch):
                batch["labels"] = [
                    [(-100 if t == pad_id else t) for t in ids]
                    for ids in batch["input_ids"]
                ]
                return batch

            tokenized_train = tokenized_train.map(_add_labels, batched=True)
            tokenized_eval = tokenized_eval.map(_add_labels, batched=True)

        keep_cols = [c for c in ("input_ids", "attention_mask", "labels") if c in tokenized_train.column_names]
        drop_train = [c for c in tokenized_train.column_names if c not in keep_cols]
        drop_eval = [c for c in tokenized_eval.column_names if c not in keep_cols]
        if drop_train:
            tokenized_train = tokenized_train.remove_columns(drop_train)
        if drop_eval:
            tokenized_eval = tokenized_eval.remove_columns(drop_eval)

        tokenized_train.set_format(type="torch", columns=keep_cols)
        tokenized_eval.set_format(type="torch", columns=keep_cols)

        m_train = ds_alpaca.get("train", [])
        m_test = ds_alpaca["test"]
        m_val = ds_alpaca.get("validation", [])
        data_collator = None  # presharded records are already padded

    elif use_alpaca_dataset:
        # Ready-made alpaca records: nothing is built from id_prop.csv or
        # structure files. The records are copied to output_dir under the
        # usual names so the run keeps a record of the data it used and the
        # rest of the pipeline is the same as for records built below.
        print("Using alpaca dataset:", config.alpaca_dataset_path)
        m_train, m_val, m_test = load_alpaca_dataset(config.alpaca_dataset_path)
        val_ids = [i.get("id", "") for i in m_val]
        print("num_train", len(m_train))
        print("num_test", len(m_test))
        print("num_val", len(m_val))
        for label, n_cfg, n in (
            ("num_train", num_train, len(m_train)),
            ("num_test", num_test, len(m_test)),
        ):
            if n_cfg and n_cfg != n:
                raise ValueError(
                    f"config {label}={n_cfg}, but {config.alpaca_dataset_path}"
                    f" has {n} records in that split."
                )
        alpaca_prop_train_filename = os.path.join(
            config.output_dir, "alpaca_prop_train.json"
        )
        alpaca_prop_val_filename = os.path.join(
            config.output_dir, "alpaca_prop_val.json"
        )
        alpaca_prop_test_filename = os.path.join(
            config.output_dir, "alpaca_prop_test.json"
        )
        dumpjson(data=m_train, filename=alpaca_prop_train_filename)
        dumpjson(data=m_val, filename=alpaca_prop_val_filename)
        dumpjson(data=m_test, filename=alpaca_prop_test_filename)
        print("Sample:\n", m_train[0])

    else:
        with open(id_prop_path, "r") as f:
            reader = csv.reader(f)
            dt = [row for row in reader]
        if not num_train:
            n_all = len(dt)
            num_test = int(n_all * (config.test_ratio or 0.0))
            num_val = int(n_all * (config.val_ratio or 0.0))
            if (
                num_val <= 0
                and (config.val_ratio or 0.0) > 0
                and num_test > 0
            ):
                num_val = 1
                num_test = max(0, num_test - 1)
            num_train = n_all - num_test - num_val

        dat = []
        ids = []
        for i in tqdm(dt, total=len(dt)):
            info = {}
            info["id"] = i[0]
            ids.append(i[0])
            tmp = [j for j in i[1:]]
            # tmp = [float(j) for j in i[1:]]
            # print("tmp", tmp)
            if len(tmp) == 1:
                try:
                    tmp = str(float(tmp[0]))
                except ValueError:
                    tmp = str(tmp[0])
            else:
                tmp = config.separator.join(map(str, tmp))

            # if ";" in i[1]:
            #    tmp = "\n".join([str(round(float(j), 2)) for j in i[1].split(";")])
            # else:
            #    tmp = str(round(float(i[1]), 3))
            info[config.prop] = (
                tmp  # float(i[1])  # [float(j) for j in i[1:]]  # float(i[1]
            )
            pth = os.path.join(run_path, info["id"])
            if config.file_format == "poscar":
                atoms = Atoms.from_poscar(pth)
            elif config.file_format == "xyz":
                atoms = Atoms.from_xyz(pth)
            elif config.file_format == "cif":
                atoms = Atoms.from_cif(pth)
            elif config.file_format == "pdb":
                # not tested well
                atoms = Atoms.from_pdb(pth)
            info["atoms"] = atoms.to_dict()
            dat.append(info)

        n_all = len(ids)
        num_val = int(n_all * (config.val_ratio or 0.0))
        if (
            num_val <= 0
            and (config.val_ratio or 0.0) > 0
            and (num_test or 0) > 0
        ):
            num_val = 1
            num_test = max(0, int(n_all * (config.test_ratio or 0.0)) - 1)
        if num_train is None or num_train <= 0:
            num_train = n_all - (num_test or 0) - num_val

        train_ids = ids[0:num_train]
        print("num_train", num_train)
        print("num_test", num_test)
        print("num_val", num_val)
        val_ids = ids[num_train : num_train + num_val]
        test_ids = ids[
            num_train
            + num_val : num_train
            + num_val
            + (num_test or 0)
        ]
        # test_ids = ids[num_train:]

        alpaca_prop_train_filename = os.path.join(
            config.output_dir, "alpaca_prop_train.json"
        )
        if not os.path.exists(alpaca_prop_train_filename):
            m_train = make_alpaca_json(
                dataset=dat,
                jids=train_ids,
                config=config,
                # prop=config.property_name,
                # instruction=config.instruction,
                # chem_info=config.chem_info,
                # output_prompt=config.output_prompt,
            )
            dumpjson(data=m_train, filename=alpaca_prop_train_filename)
        else:
            print(alpaca_prop_train_filename, " exists")
            m_train = loadjson(alpaca_prop_train_filename)
        print("Sample:\n", m_train[0])

        alpaca_prop_val_filename = os.path.join(
            config.output_dir, "alpaca_prop_val.json"
        )
        if not os.path.exists(alpaca_prop_val_filename):
            m_val = make_alpaca_json(
                dataset=dat,
                jids=val_ids,
                config=config,
                include_jid=True,
            )
            dumpjson(data=m_val, filename=alpaca_prop_val_filename)
        else:
            print(alpaca_prop_val_filename, "exists")
            m_val = loadjson(alpaca_prop_val_filename)

        alpaca_prop_test_filename = os.path.join(
            config.output_dir, "alpaca_prop_test.json"
        )
        if not os.path.exists(alpaca_prop_test_filename):

            m_test = make_alpaca_json(
                dataset=dat,
                jids=test_ids,
                config=config,
                # prop="prop",
                include_jid=True,
                # instruction=config.instruction,
                # chem_info=config.chem_info,
                # output_prompt=config.output_prompt,
            )
            dumpjson(data=m_test, filename=alpaca_prop_test_filename)
        else:
            print(alpaca_prop_test_filename, "exists")
            m_test = loadjson(alpaca_prop_test_filename)

    if config.early_stopping:
        # Checked here so that a problem shows before the model is loaded.
        if len(m_val) == 0:
            raise ValueError(
                "early_stopping needs validation records, and there are none. "
                "Give the dataset a 'validation' split, or set val_ratio "
                "above 0 for a dataset built from id_prop_path."
            )
        load_ccrmsd_function()

    # 4bit pre quantized models we support for 4x faster downloading + no OOMs.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.model_name,  # Choose ANY! eg teknium/OpenHermes-2.5-Mistral-7B
        max_seq_length=config.max_seq_length,
        dtype=config.dtype,
        load_in_4bit=config.load_in_4bit,
        trust_remote_code=config.trust_remote_code,
        # token = "hf_...", # use one if using gated models like meta-llama/Llama-2-7b-hf
    )
    # Multimodal models (e.g. Gemma 3 4B+) return a Processor, not a tokenizer.
    # Extract the text tokenizer for text-only training.
    if hasattr(tokenizer, "tokenizer"):
        tokenizer = tokenizer.tokenizer
    if not isinstance(model, PeftModel):
        # import sys
        print("Not Peft model")
        # sys.exit()
        desired_targets = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
        model_module_names = {n.split(".")[-1] for n, _ in model.named_modules()}
        lora_targets = [t for t in desired_targets if t in model_module_names]
        model = FastLanguageModel.get_peft_model(
            model,
            r=config.lora_rank,  # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
            target_modules=lora_targets,
            lora_alpha=config.lora_alpha,
            lora_dropout=0,  # Supports any, but = 0 is optimized
            bias="none",  # Supports any, but = "none" is optimized
            use_gradient_checkpointing=config.gradient_checkpointing,
            random_state=3407,
            use_rslora=False,  # We support rank stabilized LoRA
            loftq_config=None,  # And LoftQ
        )

    # The limit on generated tokens comes from the data: the longest output of
    # any record plus a small margin. No structure of the dataset is cut off,
    # and a model that does not stop on its own is not left running for long.
    max_new_tokens = 25 + max(
        longest_output_tokens(records, tokenizer)
        for records in (m_train, m_val, m_test)
    )
    print("max_new_tokens", max_new_tokens)

    if not use_presharded:
        EOS_TOKEN = tokenizer.eos_token  # Must add EOS_TOKEN
        # tokenizer.pad_token_id = tokenizer.eos_token_id
        # model.resize_token_embeddings(len(tokenizer))
        
        train_dataset = load_dataset(
            "json",
            data_files=alpaca_prop_train_filename,
            split="train",
            # "json", data_files="alpaca_prop_train.json", split="train"
        )
        eval_dataset = load_dataset(
            "json",
            data_files=alpaca_prop_val_filename
            if len(val_ids) > 0
            else alpaca_prop_test_filename,
            split="train",
            # "json", data_files="alpaca_prop_train.json", split="train"
        )

        formatting_prompts_func_with_prompt = partial(
            formatting_prompts_func,
            alpaca_prompt=config.alpaca_prompt,
            eos_token=EOS_TOKEN or "</s>",
        )
    
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
        pad_id = tokenizer.pad_token_id

        def tokenize_function(batch):
            # No padding here: pad_batch pads each batch as it is formed,
            # so short records are not stretched to max_seq_length.
            return tokenizer(
                batch["text"],
                truncation=True,
                max_length=config.max_seq_length,
            )

        data_collator = partial(pad_batch, pad_token_id=pad_id)
    
        train_dataset = train_dataset.map(
            formatting_prompts_func_with_prompt,
            batched=True,
            num_proc=config.dataset_num_proc,
        )
        eval_dataset = eval_dataset.map(
            formatting_prompts_func_with_prompt,
            batched=True,
            num_proc=config.dataset_num_proc,
        )
        # Compute the actual max sequence length in raw text
        lengths = [
            len(tokenizer(example["text"], truncation=False)["input_ids"])
            for example in eval_dataset
        ]
        max_seq_length = max(lengths)
        print(f"🧠 Suggested max_seq_length based on dataset: {max_seq_length}")
    
        tokenized_train = train_dataset.map(
            tokenize_function,
            batched=True,
            num_proc=config.dataset_num_proc,
            remove_columns=train_dataset.column_names,
        )
        tokenized_eval = eval_dataset.map(
            tokenize_function,
            batched=True,
            num_proc=config.dataset_num_proc,
            remove_columns=eval_dataset.column_names,
        )

        tokenized_train.set_format(type="torch", columns=["input_ids", "attention_mask"])
        tokenized_eval.set_format(type="torch", columns=["input_ids", "attention_mask"])

    sft_args = SFTConfig(
            max_seq_length=config.max_seq_length,
            per_device_train_batch_size=config.per_device_train_batch_size,
            per_device_eval_batch_size=config.per_device_eval_batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            learning_rate=config.learning_rate,
            lr_scheduler_type=config.lr_scheduler_type,
            warmup_ratio=config.warmup_ratio,
            warmup_steps=config.warmup_steps,
            overwrite_output_dir=True,
            # max_steps=60,
            logging_steps=config.logging_steps,
            output_dir=config.output_dir,
            optim=config.optim,
            seed=config.seed_val,
            num_train_epochs=config.num_epochs,
            save_strategy=config.save_strategy,
            save_steps=config.save_steps,
            eval_strategy=config.evaluation_strategy,
            eval_steps=config.eval_steps,
            report_to=config.report_to,
            group_by_length=config.group_by_length,
    )

    trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_eval,
            data_collator=data_collator,
            args=sft_args,
    )

        
    if callback_samples > 0:
        callback = ExampleTrainerCallback(
            some_tokenized_dataset=tokenized_eval,
            # some_tokenized_dataset=tokenized_eval,
            tokenizer=tokenizer,
            max_length=config.max_seq_length,
            callback_samples=callback_samples,
        )
        #trainer.add_callback(callback)
    gpu_usage = PrintGPUUsageCallback()
    #trainer.add_callback(gpu_usage)
    if config.early_stopping:
        early_stopping = CcrmsdEarlyStopping(
            config=config,
            records=m_val,
            tokenizer=tokenizer,
            generate=partial(
                generate_during_training, max_new_tokens=max_new_tokens
            ),
        )
        trainer.add_callback(early_stopping)
    checkpoint = None
    if config.resume_from_checkpoint:
        checkpoint = get_last_checkpoint(config.output_dir)
        print("Resuming from checkpoint:", checkpoint)
    trainer_stats = trainer.train(resume_from_checkpoint=checkpoint)
    if config.early_stopping:
        # Training ends some checks after the best one. Go back to the best.
        early_stopping.load_best_model(trainer.model)
    trainer.save_model(config.model_save_path)
    # model.save_pretrained(config.model_save_path)

    # model, tokenizer = FastLanguageModel.from_pretrained(
    #    model_name=config.model_save_path,  # YOUR MODEL YOU USED FOR TRAINING
    #    max_seq_length=config.max_seq_length,
    #    dtype=config.dtype,
    #    load_in_4bit=config.load_in_4bit,
    # )
    t2 = time.time()
    model = trainer.model
    FastLanguageModel.for_inference(model)  # Enable native 2x faster inference
    # model, tokenizer, config = load_model(path=config.model_save_path)
    # batch_evaluate(
    #   prompts=[i["input"] for i in m_test],
    #   model=model,
    #   tokenizer=tokenizer,
    #   csv_out=config.csv_out,
    #   config=config,
    # )
    # t1 = time.time()
    # batch_evaluate(
    #    test_set=m_test,
    #    model=model,
    #    tokenizer=tokenizer,
    #    csv_out=config.csv_out,
    #    config=config,
    # )
    # t2 = time.time()
    # t1a = time.time()
    t3 = time.time()
    evaluate(
        test_set=m_val if config.eval_split == "validation" else m_test,
        model=model,
        tokenizer=tokenizer,
        csv_out=config.csv_out,
        config=config,
        max_new_tokens=max_new_tokens,
    )
    t4 = time.time()
    write_timing(os.path.join(cfg_dir, "timing.json"), t1, t2, t3, t4, config.output_dir)


def write_timing(path, t1, t2, t3, t4, output_dir):
    """Write timing.json: training from t1 to t2, test-set generation from t3 to t4,
    and the early-stopping checks found in output_dir."""
    train_seconds = t2 - t1
    inference_seconds = t4 - t3
    print("Time taken:", train_seconds)
    print("Eval time taken:", inference_seconds)

    # Every duration is stored with the date-times it started and stopped at.
    timing = {
        "train_start": date_time(t1),
        "train_stop": date_time(t2),
        "train_seconds": round(train_seconds, 2),
        "inference_start": date_time(t3),
        "inference_stop": date_time(t4),
        "inference_seconds": round(inference_seconds, 2),
    }
    es_state_file = os.path.join(output_dir, "early_stopping", "state.json")
    if os.path.exists(es_state_file):
        with open(es_state_file) as f:
            es_state = json.load(f)
        timing["validation_seconds"] = es_state.get("total_validation_seconds", 0)
        # validation_seconds is a total over many checks, so the checks are
        # listed one by one. A check from before date-times were stored has
        # only its seconds.
        timing["validation_checks"] = [
            {
                "step": check["step"],
                "check_start": check.get("check_start"),
                "check_stop": check.get("check_stop"),
                "check_seconds": check.get("check_seconds"),
            }
            for check in es_state.get("checks", [])
        ]
    with open(path, "w") as f:
        json.dump(timing, f, indent=4)


if __name__ == "__main__":
    # output_dir = make_id_prop()
    # output_dir="."
    args = parser.parse_args(sys.argv[1:])
    main(config_file=args.config_name)
    #    config_file="config.json"
    # )
    # x=load_model(path="/wrk/knc6/Software/atomgpt_opt/atomgpt/lora_model_m/")

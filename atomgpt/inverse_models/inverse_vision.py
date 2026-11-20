from atomgpt.inverse_models.vision_utils import AtomGPTVisionDataCollator
from atomgpt.inverse_models.vision_dataset import (
    generate_dataset,
    generate_dataset_from_csv,
)
import torch
import os
from jarvis.db.figshare import data
from tqdm import tqdm
from jarvis.core.atoms import Atoms, get_supercell_dims, crop_square
from jarvis.analysis.stem.convolution_apprx import STEMConv
from jarvis.core.specie import Specie
from PIL import Image
import numpy as np
from jarvis.io.vasp.inputs import Poscar
from jarvis.analysis.defects.surface import Surface
from trl import SFTTrainer, SFTConfig
from transformers import TrainerCallback, TrainerState, TrainerControl
from atomgpt.inverse_models.callbacks import (
    PrintGPUUsageCallback,
    ExampleTrainerCallback,
)
import json
from tqdm import tqdm
import argparse
from atomgpt.inverse_models.loader import (
    FastVisionModel,
)  # FastLanguageModel for LLMs
from jarvis.db.jsonutils import loadjson
from datasets import Dataset
from transformers import TrainerCallback
from jarvis.core.atoms import Atoms
import numpy as np
from jarvis.core.lattice import Lattice
import sys
import pprint
from typing import List, Literal, Optional
from pydantic_settings import BaseSettings

is_bf16_supported = torch.cuda.is_bf16_supported

parser = argparse.ArgumentParser(
    description="Atomistic Generative Pre-trained Transformer."
)
parser.add_argument(
    "--config_name",
    default=None,
    help="Name of the config file (keys: see TrainingVisionConfig)",
)
# The options below predate the config file. Each one, when given, overrides
# the corresponding config value.
parser.add_argument(
    "--model_name",
    default=None,
    help="Name of the model",
)
parser.add_argument(
    "--dataset",
    default=None,
    help="Name of the dataset"
    + "from https://pages.nist.gov/jarvis/databases/",
)
parser.add_argument(
    "--id_tag",
    default=None,
    help="ID tag",
)

parser.add_argument(
    "--root_dir",
    default=None,
    help="Path to id_prop.csv with POSCAR and PNG file names, and actual files",
)
parser.add_argument(
    "--output_folder",
    default=None,
    help="Chemical information format",
)

parser.add_argument(
    "--max_samples",
    default=None,
    help="Max. no. of samples, None=all",
)


class TrainingVisionConfig(BaseSettings):
    """Vision training config defaults and validation."""

    # Data: STEM images are simulated for the JARVIS databases in `datasets`,
    # unless root_dir names a folder holding an id_prop.csv (POSCAR file name,
    # image file name per row) together with those files.
    datasets: List[str] = ["dft_2d"]
    id_tag: str = "jid"
    root_dir: Optional[str] = None
    max_samples: Optional[int] = None
    train_ratio: float = 0.9
    # Folder the simulated images and their train/test json files go to.
    output_folder: str = "formula_based"
    # Checkpoints, a copy of this config and test_predictions1.json go here.
    # None: <output_folder>_<datasets>_<model_name>
    output_dir: Optional[str] = None
    # Where to save the trained adapter. None: only checkpoints are kept.
    model_save_path: Optional[str] = None
    model_name: str = "knc6/microscopy_gpt_llama3.2_vision_11b"
    load_in_4bit: bool = True
    lora_rank: int = 8
    lora_alpha: int = 8
    finetune_vision_layers: bool = False
    finetune_language_layers: bool = True
    finetune_attention_modules: bool = False
    finetune_mlp_modules: bool = True
    num_epochs: int = 5
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    warmup_steps: int = 5
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    optim: str = "paged_adamw_8bit"
    lr_scheduler_type: str = "linear"
    seed_val: int = 3407
    logging_steps: int = 1
    save_strategy: Literal["epoch", "steps", "no"] = "steps"
    save_steps: int = 100
    report_to: str = "none"
    dataset_num_proc: int = 4
    max_seq_length: int = 1248
    # Longest generation, for the test set and the training monitor.
    max_new_tokens: int = 1554
    # The training monitor generates for one of the first `callback_samples`
    # test samples every `print_frequency` steps; 0 samples turns it off.
    callback_samples: int = 1
    print_frequency: int = 1


def text2atoms(response):
    response = response.split("assistant<|end_header_id|>\n")[1].split(
        ". The "
    )[0]
    tmp_atoms_array = response.strip("</s>").split("\n")
    # tmp_atoms_array= [element for element in tmp_atoms_array  if element != '']
    # print("tmp_atoms_array", tmp_atoms_array)
    lat_lengths = np.array(tmp_atoms_array[1].split(), dtype="float")
    lat_angles = np.array(tmp_atoms_array[2].split(), dtype="float")

    lat = Lattice.from_parameters(
        lat_lengths[0],
        lat_lengths[1],
        lat_lengths[2],
        lat_angles[0],
        lat_angles[1],
        lat_angles[2],
    )
    elements = []
    coords = []
    for ii, i in enumerate(tmp_atoms_array):
        if ii > 2 and ii < len(tmp_atoms_array):
            # if ii>2 and ii<len(tmp_atoms_array)-1:
            tmp = i.split()
            elements.append(tmp[0])
            coords.append([float(tmp[1]), float(tmp[2]), float(tmp[3])])

    atoms = Atoms(
        coords=coords,
        elements=elements,
        lattice_mat=lat.lattice(),
        cartesian=False,
    )
    return atoms


class EnhancedTrainingMonitor(TrainerCallback):
    def __init__(
        self,
        tokenizer,
        eval_dataset=None,
        print_frequency=50,
        generate_text_frequency=500,
        max_new_tokens=1554,
    ):
        self.max_new_tokens = max_new_tokens
        self.tokenizer = tokenizer
        self.eval_dataset = eval_dataset
        self.print_frequency = print_frequency
        self.generate_text_frequency = (
            generate_text_frequency  # Less frequent text generation
        )
        self.epoch = 0
        self.processor = None  # Will hold the image processor if needed

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.epoch += 1
        print(f"\n===== Beginning Epoch {self.epoch} =====\n")

    def on_step_end(self, args, state, control, **kwargs):
        """Prints training progress and sample information"""
        if state.global_step % self.print_frequency != 0:
            return

        print(f"\n=== Training Progress at Step {state.global_step} ===")

        # Print loss if available
        if state.log_history and len(state.log_history) > 0:
            last_log = state.log_history[-1]
            loss = last_log.get("loss", "N/A")
            learning_rate = last_log.get("learning_rate", "N/A")
            print(f"Loss: {loss}")
            print(f"Learning rate: {learning_rate}")

        # Sample examination
        if self.eval_dataset and len(self.eval_dataset) > 0:
            sample_idx = state.global_step % len(self.eval_dataset)
            sample = self.eval_dataset[sample_idx]

            # Print sample info
            if isinstance(sample, dict) and "id" in sample:
                print(f"\nSample ID: {sample['id']}")

            # Print input prompt
            input_prompt = None
            if (
                isinstance(sample, dict)
                and "messages" in sample
                and len(sample["messages"]) > 0
            ):
                for content in sample["messages"][0]["content"]:
                    if content["type"] == "text":
                        input_prompt = content["text"]
                        print(f"Input prompt: {input_prompt}")
                        break

            # Print expected output
            expected_output = None
            if (
                isinstance(sample, dict)
                and "messages" in sample
                and len(sample["messages"]) > 1
            ):
                for content in sample["messages"][1]["content"]:
                    if content["type"] == "text":
                        expected_output = content["text"]
                        print(f"Expected output: {expected_output}")
                        break
            model = kwargs["model"]
            # print("model",model)
            model.eval()
            # Generate text periodically (less frequently than progress reports)
            print("\n--- Attempting Text Generation ---")
            print("sample", sample)
            instruction = sample["messages"][0]["content"][0]["text"]
            image = sample["images"][0]

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": instruction},
                        # {"type": "text", "text": "The atomic structure is represented as follows:"}
                    ],
                }
            ]
            # print()
            # print("messages", messages)

            input_text = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True
            )
            inputs = self.tokenizer(
                image,
                input_text,
                add_special_tokens=False,
                return_tensors="pt",
            ).to("cuda")

            if "token_type_ids" in inputs:
                del inputs["token_type_ids"]

            outputs = model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, use_cache=True
            )
            response = self.tokenizer.batch_decode(outputs)[
                0
            ]  # .split("[/INST]")[1]
            # print("response",response)
            try:
                response = text2atoms(response)
                print("Predicted", response)
            except Exception as exp:
                print("exp", exp, "\n", response)
                pass
            # print("----------------------------")


def get_model(model_name=None, config=None):
    """Load a vision model and add LoRA adapters as set in config
    (a TrainingVisionConfig; its defaults if None). model_name, when given,
    is loaded instead of config.model_name."""
    if config is None:
        config = TrainingVisionConfig()
    if model_name is None:
        model_name = config.model_name

    model, tokenizer = FastVisionModel.from_pretrained(
        model_name,
        load_in_4bit=config.load_in_4bit,  # Use 4bit to reduce memory use. False for 16bit LoRA.
        use_gradient_checkpointing="unsloth",  # True or "unsloth" for long context
    )
    try:
        model = FastVisionModel.get_peft_model(
            model,
            # By default we do NOT finetune vision & attention layers since Pixtral uses more memory!
            finetune_vision_layers=config.finetune_vision_layers,
            finetune_language_layers=config.finetune_language_layers,
            finetune_attention_modules=config.finetune_attention_modules,
            finetune_mlp_modules=config.finetune_mlp_modules,
            r=config.lora_rank,  # The larger, the higher the accuracy, but might overfit
            lora_alpha=config.lora_alpha,  # Recommended alpha == r at least
            lora_dropout=0,
            bias="none",
            random_state=3407,
            use_rslora=False,  # We support rank stabilized LoRA
            loftq_config=None,  # And LoftQ
            # target_modules = "all-linear", # Optional now! Can specify a list if needed
        )

    except:
        pass

    return model, tokenizer


def evaluate_and_save(
    model,
    tokenizer,
    test_dataset,
    output_path="test_predictions.json",
    max_new_tokens=1554,
):
    results = []
    model.eval()
    print(f"\n🔍 Running evaluation on {len(test_dataset)} samples...")

    for example in tqdm(test_dataset):
        try:
            sample_id = example.get("id", None)
            instruction = None
            image = example["images"][0]

            for content in example["messages"][0]["content"]:
                if content["type"] == "text":
                    instruction = content["text"]

            # Format prompt
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": instruction},
                    ],
                }
            ]

            input_text = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True
            )

            inputs = tokenizer(
                image,
                input_text,
                add_special_tokens=False,
                return_tensors="pt",
            ).to("cuda")

            if "token_type_ids" in inputs:
                del inputs["token_type_ids"]

            with torch.no_grad():
                outputs = model.generate(
                    **inputs, max_new_tokens=max_new_tokens
                )

            generated = tokenizer.batch_decode(outputs)[0]

            # Target atoms
            target_text = None
            for content in example["messages"][1]["content"]:
                if content["type"] == "text":
                    target_text = content["text"]
                    break

            target_atoms = text2atoms(
                "assistant<|end_header_id|>\n" + target_text
            )
            pred_atoms = text2atoms(generated)

            results.append(
                {
                    "id": sample_id,
                    "target": target_atoms.to_dict(),
                    "predicted": pred_atoms.to_dict(),
                }
            )

        except Exception as e:
            print(f"⚠️ Error in sample {example.get('id', 'unknown')}: {e}")
            continue

    with open(output_path, "w") as f:
        json.dump(results, f)

    print(f"\n✅ Evaluation complete. Results saved to: {output_path}")


def train(config):
    """Fine-tune a vision model as set in config (a TrainingVisionConfig),
    then generate structures for the test samples."""
    if not torch.cuda.is_available():
        raise ValueError("Currently model training is possible with GPU only.")
    pprint.pprint(config.dict())
    output_dir = config.output_dir
    if output_dir is None:
        output_dir = (
            config.output_folder
            + "_"
            + "_".join(config.datasets)
            + "_"
            + config.model_name
        )
    os.makedirs(output_dir, exist_ok=True)
    f = open(os.path.join(output_dir, "config.json"), "w")
    f.write(json.dumps(config.dict(), indent=4))
    f.close()

    if config.root_dir is None:
        # e.g. datasets=["dft_3d", "dft_2d"]
        train_dataset = []
        test_dataset = []
        for i in config.datasets:
            train_i, test_i = generate_dataset(
                dataset_name=i,
                output_folder=config.output_folder,
                id_tag=config.id_tag,
                max_samples=config.max_samples,
                train_ratio=config.train_ratio,
            )
            train_dataset.extend(train_i)
            test_dataset.extend(test_i)
    else:
        dataset = generate_dataset_from_csv(
            root_dir=config.root_dir, text_extra="", miller_index=""
        )
        num_train_dataset = int(len(dataset) * config.train_ratio)
        train_dataset = dataset[0:num_train_dataset]
        test_dataset = dataset[num_train_dataset:]
    print("num_train", len(train_dataset))
    print("num_test", len(test_dataset))
    model, tokenizer = get_model(config=config)
    # train_dataset = Dataset.from_list(train_dataset)

    FastVisionModel.for_training(model)  # Enable for training!
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=AtomGPTVisionDataCollator(model, tokenizer),  # Must use!
        train_dataset=train_dataset,
        args=SFTConfig(
            per_device_train_batch_size=config.per_device_train_batch_size,  # Reduce to 1 to make Pixtral fit!
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            warmup_steps=config.warmup_steps,
            save_strategy=config.save_strategy,
            save_steps=config.save_steps,
            # max_steps = 30,
            num_train_epochs=config.num_epochs,  # Set this instead of max_steps for full training runs
            learning_rate=config.learning_rate,
            fp16=not is_bf16_supported(),
            bf16=is_bf16_supported(),
            logging_steps=config.logging_steps,
            # optim="adamw_torch_fused",
            optim=config.optim,
            weight_decay=config.weight_decay,
            lr_scheduler_type=config.lr_scheduler_type,
            seed=config.seed_val,
            output_dir=output_dir,
            report_to=config.report_to,  # For Weights and Biases
            # You MUST put the below items for vision finetuning:
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            dataset_num_proc=config.dataset_num_proc,
            max_seq_length=config.max_seq_length,
        ),
    )

    # @title Show current memory stats
    gpu_stats = torch.cuda.get_device_properties(0)
    start_gpu_memory = round(
        torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3
    )
    max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
    print(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
    print(f"{start_gpu_memory} GB of memory reserved.")

    if config.callback_samples > 0:
        callback = EnhancedTrainingMonitor(
            eval_dataset=test_dataset[0 : config.callback_samples],
            # some_tokenized_dataset=tokenized_eval,
            tokenizer=tokenizer,
            print_frequency=config.print_frequency,
            max_new_tokens=config.max_new_tokens,
            # max_length=1048,
            # callback_samples=2,
        )
        trainer.add_callback(callback)
    gpu_usage = PrintGPUUsageCallback()
    trainer.add_callback(gpu_usage)

    trainer_stats = trainer.train()
    if config.model_save_path:
        trainer.save_model(config.model_save_path)
    evaluate_and_save(
        model,
        tokenizer,
        test_dataset,
        output_path=f"{output_dir}/test_predictions1.json",
        max_new_tokens=config.max_new_tokens,
    )

    # print([i[id_tag] for i in test_dataset][0:10])
    # d = loadjson(os.path.join(output_dir, "dft_2d_test_dataset.json"))
    # db_inference(d=d)
    # d = loadjson(os.path.join(output_dir, "dft_3d_test_dataset.json"))
    # db_inference(d=d)


def run(
    datasets=["dft_2d"],
    id_tag="jid",
    model_name="unsloth/Llama-3.2-11B-Vision-Instruct",
    output_folder="formula_based",
    root_dir=None,
    max_samples=None,
    train_ratio=0.9,
):
    """Train from keyword arguments, everything else at its config default.
    Kept for existing callers; main() and train() take a full config."""
    train(
        TrainingVisionConfig(
            datasets=datasets,
            id_tag=id_tag,
            model_name=model_name,
            output_folder=output_folder,
            root_dir=root_dir,
            max_samples=max_samples,
            train_ratio=train_ratio,
        )
    )


def main(config_file=None):
    """Train from a json config file (keys: see TrainingVisionConfig).

    Without config_file the command line is read: --config_name, plus the
    older options, which override the config file's values."""
    config = {}
    args = None
    if config_file is None:
        args = parser.parse_args(sys.argv[1:])
        config_file = args.config_name
    if config_file is not None:
        print("config_file", config_file)
        config = loadjson(config_file)
    if args is not None:
        for key in ["model_name", "id_tag", "root_dir", "output_folder"]:
            if getattr(args, key) is not None:
                config[key] = getattr(args, key)
        if args.dataset is not None:
            config["datasets"] = [args.dataset]
        if args.max_samples is not None:
            config["max_samples"] = int(args.max_samples)
    train(TrainingVisionConfig(**config))


if __name__ == "__main__":
    # python inverse_vision.py --config_name config.json
    main()

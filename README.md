# AtomGPT : Atomistic Generative Pre-trained Transformer for Forward and Inverse Materials Design

# Table of Contents
* [Introduction](#intro)
* [Installation](#install)
* [Forward Property Prediction Model](#forward)
* [Inverse Property Prediction Model](#inverse)
* [DiffractGPT Model](#diffract)
* [MicroscopyGPT Model](#micro)
* [Notebooks](#notebooks)
* [HuggingFace](#hug)
* [References](#refs)
* [How to contribute](#contrib)
* [Correspondence](#corres)
* [Funding support](#fund)

<a name="intro"></a>
# Introduction

Large language models (LLMs), such as [ChatGPT](https://openai.com/chatgpt/), have demonstrated immense potential across various commercial applications; however, their applicability to materials design remains underexplored. In this work, we introduce AtomGPT, a transformer-based model specifically developed for materials design, capable of both atomistic property prediction and structure generation. AtomGPT can be used with both theoretical and experimental data, primarily taking input in `.csv` format. It has been successfully applied to the computational discovery of new superconductors and semiconductors, as well as to the acceleration of experimental workflows such as X-ray diffraction and microscopy.

<a name="install"></a>
# Installation

First create a conda environment:
Install miniforge https://github.com/conda-forge/miniforge

For example: 

```
wget "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
```

Based on your system requirements, you'll get a file something like 'Miniforge3-XYZ'.

```
bash Miniforge3-$(uname)-$(uname -m).sh
```

Now, make a conda environment:

```
conda create --name my_atomgpt python=3.10 -y
conda activate my_atomgpt
```

```
git clone https://github.com/atomgptlab/atomgpt.git
cd atomgpt
pip install -e .
```

<a name="forward"></a>
# Forward model example (structure to scalar property)

Forwards model are used for developing surrogate models for atomic structure to property predictions. It requires text input which can be either the raw POSCAR type files or a text description of the material. After that, we can use Google-T5/ OpenAI GPT2 etc. models with customizing langauage head for accomplishing such a task. The description of a material is generated with [ChemNLP/describer](https://github.com/usnistgov/jarvis/blob/master/jarvis/core/atoms.py#L1567) function. If you turn [`convert`](https://github.com/usnistgov/atomgpt/blob/develop/atomgpt/forward_models/forward_models.py#L277) to `False`, you can also train on bare POSCAR files.

Both forward and inverse models take a config.json file as an input. Such a config file provides basic training parameters, and an `id_prop.csv` file path similar to the ALIGNN (https://github.com/usnistgov/alignn) model. See an example here: [id_prop.csv](https://github.com/usnistgov/atomgpt/blob/develop/atomgpt/examples/forward_model/id_prop.csv). 

For training:

```
python atomgpt/forward_models/forward_models.py --config_name atomgpt/examples/forward_model/config.json
```

or use `atomgpt_forward_train` global executable.

For inference:


```
python atomgpt/forward_models/forward_predict.py --output_dir out --pred_csv atomgpt/examples/forward_model/pred_list_forward.csv
```

or use `atomgpt_forward_predict` global executable.

<a name="inverse"></a>
# Inverse model example (scalar property to structure)

Inverse models are used for generating materials given property and description such as chemical formula. Currently, we use Mistral model, but other models such as Gemma, Lllama etc. can also be easily used. After the structure generation, we can optimize the structure with ALIGNN-FF model (example [here](https://colab.research.google.com/github/knc6/jarvis-tools-notebooks/blob/master/jarvis-tools-notebooks/ALIGNN_Structure_Relaxation_Phonons_Interface.ipynb) and then subject to density functional theory calculations for a few selected candidates using JARVIS-DFT or similar workflow (tutorial for example [here](https://pages.nist.gov/jarvis/tutorials/). Note that currently, the inversely model training as well as conference requires GPUs.

For training:

```
python atomgpt/inverse_models/inverse_models.py --config_name atomgpt/examples/inverse_model/config.json
```

or use `atomgpt_inverse_train` global executable.

To search for good training settings (learning rate, warmup, ...) with Optuna:

```
python -m atomgpt.inverse_models.hyperparameter_search --config_name config.json --hp_config atomgpt/examples/inverse_model/hp_search_config.json
```

Each trial is one training run, scored by the ccRMSD ([atombench](https://github.com/atomgptlab/atombench)) of the structures generated for validation records; the test split is not used. The search needs `optuna` and `atombench` installed. See the top of `atomgpt/inverse_models/hyperparameter_search.py` for the files it writes.

To stop training when the model stops getting better, set `"early_stopping": true` in the config. During training, structures are generated for the validation records and scored with ccRMSD ([atombench](https://github.com/atomgptlab/atombench), which must be installed). Training stops after `early_stopping_patience` checks in a row without improvement, and the saved model and the final csv come from the best check, not the last one. The dataset needs validation records: a `validation` split, or `val_ratio` above 0 for a dataset built from `id_prop_path`.

| Setting | Default | Meaning |
|---|---|---|
| `early_stopping` | `false` | Switches early stopping on. |
| `early_stopping_patience` | `3` | Checks in a row without improvement before training stops. |
| `early_stopping_min_delta` | `0.0` | A check is an improvement only if its ccRMSD is lower than the best so far by more than this. |
| `early_stopping_strategy` | `"epoch"` | A check runs at the end of every `"epoch"`, or every `early_stopping_steps` `"steps"`. The final state is always checked too. |
| `early_stopping_steps` | `500` | Steps between checks, for the `"steps"` strategy. |
| `early_stopping_num_val` | `null` | Number of validation records scored at each check; `null` means all. Fewer is faster. |
| `early_stopping_min_valid_fraction` | `0.8` | A check with a smaller share of readable structures is skipped: it cannot be the best and uses up no patience. |

With the `"epoch"` strategy, `num_epochs` has to be larger than the patience for training to stop early. The checks are written to `early_stopping/` in `output_dir`: the structures of each check, the best model, and `state.json` with every score. A run continued with `resume_from_checkpoint` carries on from that file.

For inference:

```
python atomgpt/inverse_models/inverse_predict.py --output_dir outputs/checkpoint-2/  --pred_csv "atomgpt/examples/inverse_model/pred_list_inverse.csv"
```


If you want to use the huggingface model:

```
python atomgpt/inverse_models/inverse_predict.py --model_name knc6/atomgpt_mistral_tc_supercon  --pred_csv "atomgpt/examples/inverse_model/pred_list_inverse.csv"
```

or if you want infer for just one compound


```
python atomgpt/inverse_models/inverse_predict.py --model_name knc6/atomgpt_mistral_tc_supercon  --formula FeTe  --config_path atomgpt/examples/inverse_model/config.json --prop_val 10
```

Instead of python atomgpt/inverse_models/inverse_predict.py you can also use `atomgpt_inverse_predict` global executable.

<a name="diffract"></a>
# DiffractGPT model example (spectral property to structure)

Inverse models are also used for generating materials given spectra/multi value property such as X-ray diffraction and description such as chemical formula. 

For training:

```
python atomgpt/inverse_models/inverse_models.py --config_name atomgpt/examples/inverse_model_multi/config.json
```

For inference:

```
python atomgpt/inverse_models/inverse_predict.py --model_name knc6/diffractgpt_mistral_chemical_formula --formula LaB6 --dat_path atomgpt/examples/inverse_model_multi/my_data.dat --config_path atomgpt/examples/inverse_model_multi/config.json
```

For multiple files/formats

```
python atomgpt/inverse_models/inverse_predict.py --output_dir outputs_xrd/checkpoint-2 --pred_csv atomgpt/examples/inverse_model_multi/pred_list_inverse.csv --config_path atomgpt/examples/inverse_model_multi/config.json
```

<a name="micro"></a>
# MicroscopyGPT model example (image property to structure)

Example training:

Change dft_2d to c2db or alex_pbe_2d_all if you need larger training set as given here https://atomgptlab.github.io/jarvis-tools/databases/.

Remove max_samples command to train on entire dataset.


```
python atomgpt/inverse_models/inverse_vision.py  --dataset dft_2d --max_samples 10
```

Using id_prop.csv like format for POSCAR files and corresponding images:

```
python atomgpt/inverse_models/inverse_vision.py --id_prop_path atomgpt/examples/inverse_model_vision/id_prop.csv
```

Example inference:

```
python atomgpt/inverse_models/inverse_vision_predict.py --image_path atomgpt/examples/inverse_model_vision/FeTe.png --formula FeTe
```

Example to train models from id_prop.csv with POSCAR files and PNG files only

```
python inverse_models/inverse_vision.py --root_dir  examples/inverse_model_vision
```

All training settings can also be given in a config file, as for the text models
(keys: `TrainingVisionConfig` in `inverse_vision.py`); the options above override it:

```
python atomgpt/inverse_models/inverse_vision.py --config_name atomgpt/examples/inverse_model_vision/config.json
```
More detailed examples/case-studies would be added here soon.

<a name="notebooks"></a>
# Google colab/Jupyter notebook


| Notebooks                                                                                                                                      | Google&nbsp;Colab                                                                                                                                        | Descriptions                                                                                                                                                                                                                                                                                                                                                                                              |
| ---------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Forward Model training](https://colab.research.google.com/github/knc6/jarvis-tools-notebooks/blob/master/jarvis-tools-notebooks/atomgpt_forward_example.ipynb)                                                       | [![Open in Google Colab]](https://colab.research.google.com/github/knc6/jarvis-tools-notebooks/blob/master/jarvis-tools-notebooks/atomgpt_forward_example.ipynb)                                 | Example of forward model training for exfoliation energy.                                                                                                                                                                                                                                                                       |
| [Inverse Model training](https://colab.research.google.com/github/knc6/jarvis-tools-notebooks/blob/master/jarvis-tools-notebooks/atomgpt_example.ipynb)                                                       | [![Open in Google Colab]](https://colab.research.google.com/github/knc6/jarvis-tools-notebooks/blob/master/jarvis-tools-notebooks/atomgpt_example.ipynb)                                 | Example of installing AtomGPT, inverse model training for 5 sample materials, using the trained model for inference, relaxing structures with ALIGNN-FF, generating a database of atomic structures.                                                                                                                                                                                                                                                                       |
 [HuggingFace AtomGPT model inference](https://colab.research.google.com/github/knc6/jarvis-tools-notebooks/blob/master/jarvis-tools-notebooks/atomgpt_example_huggingface.ipynb)                                                  | [![Open in Google Colab]](https://colab.research.google.com/github/knc6/jarvis-tools-notebooks/blob/master/jarvis-tools-notebooks/atomgpt_example_huggingface.ipynb)                            | AtomGPT Structure Generation/Inference example with a model hosted on Huggingface.                                                                                                  | 
 [DiffractGPT inference](https://colab.research.google.com/github/knc6/jarvis-tools-notebooks/blob/master/jarvis-tools-notebooks/DiffractGPT_example.ipynb)                                                       | [![Open in Google Colab]](https://colab.research.google.com/github/knc6/jarvis-tools-notebooks/blob/master/jarvis-tools-notebooks/DiffractGPT_example.ipynb)                                 | Example of predicting crystal structure from X-ray diffraction data.                                                                                                                                                                                                                       |                                                                                                                                  |
 [MicroscopyGPT inference](https://colab.research.google.com/github/knc6/jarvis-tools-notebooks/blob/master/jarvis-tools-notebooks/MicroscopyGPT.ipynb)                                                       | [![Open in Google Colab]](https://colab.research.google.com/github/knc6/jarvis-tools-notebooks/blob/master/jarvis-tools-notebooks/MicroscopyGPT.ipynb)                                 | Example of predicting crystal structure from STEM image data.                                                                                                                                                                                                                       |                                                                                                                                  |


[Open in Google Colab]: https://colab.research.google.com/assets/colab-badge.svg




For similar other notebook examples, see [JARVIS-Tools-Notebook Collection](https://github.com/JARVIS-Materials-Design/jarvis-tools-notebooks)

<a name="hug"></a>
# HuggingFace link :hugs:

https://huggingface.co/knc6

<a name="refs"></a>
# Referenes:

1. [AtomGPT: Atomistic Generative Pretrained Transformer for Forward and Inverse Materials Design](https://pubs.acs.org/doi/full/10.1021/acs.jpclett.4c01126)
2. [DiffractGPT: Atomic Structure Determination from X-ray Diffraction Patterns using Generative Pre-trained Transformer](https://pubs.acs.org/doi/10.1021/acs.jpclett.4c03137)
3. [MicroscopyGPT: Generating Atomic-Structure Captions from Microscopy Images of 2D Materials with Vision-Language Transformers](https://pubs.acs.org/doi/10.1021/acs.jpclett.5c01257)
4. [ChemNLP: A Natural Language Processing based Library for Materials Chemistry Text Data](https://github.com/usnistgov/chemnlp)
5. [JARVIS-Leaderboard](https://pages.nist.gov/jarvis_leaderboard)
6. [NIST-JARVIS Infrastructure](https://jarvis.nist.gov/)
7. [Unsloth AI](https://github.com/unslothai/unsloth)
   


<a name="contrib"></a>
How to contribute
-----------------

For detailed instructions, please see [Contribution instructions](https://github.com/usnistgov/jarvis/blob/master/Contribution.rst)

<a name="corres"></a>
Correspondence
--------------------

Please report bugs as Github issues (https://github.com/usnistgov/atomgpt/issues) or email to kamal.choudhary@nist.gov.

<a name="fund"></a>
Funding support
--------------------

NIST-MGI (https://www.nist.gov/mgi) and CHIPS (https://www.nist.gov/chips)

Note: This project was originally developed under the github.com/usnistgov organization. New updates and developments will be carried out here.

Code of conduct
--------------------

Please see [Code of conduct](https://github.com/usnistgov/jarvis/blob/master/CODE_OF_CONDUCT.md)

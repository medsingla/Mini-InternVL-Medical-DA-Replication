# MCOUT ScienceQA Replication

This repository contains a replication of the MCOUT (Multimodal Chain of Continuous Thought) framework on the ScienceQA dataset using the OmniMod codebase. All setup, training, and evaluation steps are executed through the provided Jupyter notebook.

To reproduce results, run the notebook in `notebooks/setup_env_colab.ipynb` and follow the documented steps inside.

The ScienceQA dataset must be downloaded separately and extracted to:
`OmniMod/datasets/datasets_image/ScienceQA/`
with `train`, `val`, and `test` image folders. Image files are excluded from this repository due to size and licensing constraints.

Paths to the dataset must be set manually in:
`train_configs/train_image.yaml`  
and  
`eval_configs/evaluate_image.yaml`

Pretrained model checkpoints from the official OmniMod / MCOUT repository must be placed in:
`OmniMod/ImageFuse/`

This project requires access to the Hugging Face model:
`meta-llama/Llama-3.2-1B-Instruct`
Please ensure you have accepted the LLaMA license and are authenticated via `huggingface-cli login`.

Evaluation metrics (extracted MCQ accuracy, BLEU, ROUGE) are computed using `OmniMod/metrics/metrics.py`. Paths and configuration options may need adjustment depending on the execution environment.

Official OmniMod repository:
https://github.com/Hanhpt23/OmniMod


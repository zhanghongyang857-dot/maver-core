# maver-core

Core implementation and configuration for the MAVER multimodal verification model.

This repository contains only the main MAVER model path and the configuration needed
to reproduce it. It intentionally excludes cloud operation scripts, archived logs,
comparison baselines, ablations, and unrelated experiment entries.

## Main Model

The default model configuration is:

- Text encoder: `microsoft/deberta-v3-base`
- Vision encoder: `google/siglip2-base-patch16-224`
- Text mode: dual claim/evidence encoding
- Representation dimension: `384`
- Projectors: MLP sequence projectors
- Memory refinement: self-attention memory refinement for evidence and vision
- Reasoner: claim-centric transformer reasoner with 4 layers
- Pooling: attentive pooling
- Head: 3-way classifier over `support`, `refute`, and `nei`

The main architecture is defined in:

```text
src/models/assemblers/mm_verify_assembler.py
src/models/lit_module.py
configs/model/mm_verify.yaml
```

## Data Layout

Place data under:

```text
data/model_data/
  train_1_train.json
  train_2_train.json
  train_1_val.json
  train_2_val.json
  train_1_test.json
  train_2_test.json
  images/
```

Each record should provide `id`, `claim`, `evidence`, `images`, and `label`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Train

```bash
python -m src.train
```

For a single GPU:

```bash
python -m src.train trainer=gpu
```

## Evaluate

```bash
python -m src.eval ckpt_path=/path/to/checkpoint.ckpt
```

## Predict

```bash
python -m src.predict ckpt_path=/path/to/checkpoint.ckpt
```

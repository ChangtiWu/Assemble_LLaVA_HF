# Assemble LLaVA HF

Assemble a complete **pretrained** LLaVA-1.5-7b model (before SFT using llava-665k) in "Improved Baselines with Visual Instruction Tuning", from Vicuna, CLIP, and pretrained projector weights in HuggingFace-compatible safetensors format.

## Features

- Merge Vicuna-7b, CLIP-ViT-Large, and multimodal projector weights
- Automatically expand vocabulary (32000 → 32064) for LLaVA special tokens
- Export to safetensors format compatible with LlamaFactory and other tools

## Usage

1. Configure paths in `assemble_llava_hf.py`:

```python
VICUNA_PATH = "your_vicuna_path"
CLIP_PATH = "your_clip_path"
PROJECTOR_PATH = "your_projector_path"
REFERENCE_PATH = "your_reference_llava_path"
OUTPUT_PATH = "your_output_path"
```

2. Run the script:

```bash
python assemble_llava_hf.py
```

## Requirements

- **Vicuna-7b-v1.5**: Language model backbone
- **CLIP-ViT-Large-Patch14-336**: Vision encoder
- **LLaVA pretrained projector**: `mm_projector.bin` file
- **Reference LLaVA-1.5-7b-hf**: For copying config files

## Output

The assembled model contains:
- `model-xxxxx-of-xxxxx.safetensors`: Sharded weight files
- `model.safetensors.index.json`: Weight index
- Config files (config.json, tokenizer, etc.)

## Loading the Model

```python
from transformers import LlavaForConditionalGeneration

model = LlavaForConditionalGeneration.from_pretrained("OUTPUT_PATH")
```

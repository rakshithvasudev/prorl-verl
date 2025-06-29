# ProRL Dataset Preparation

This directory contains scripts to prepare all datasets required for ProRL (Prolonged Reinforcement Learning) training as specified in the paper.

## 📊 Dataset Overview

ProRL uses a multi-domain training approach with **136,000 total examples** across 5 domains:

| Domain | Dataset | Training Examples | Validation Dataset |
|--------|---------|------------------|-------------------|
| 🧮 **Math** | DeepScaleR | 40,000 | AIME-2024 |
| 💻 **Code** | Eurus-2-RL | 24,000 | Codeforces |
| 🔬 **STEM** | SCP-116K | 25,000 | GPQA-Diamond |
| 🧩 **Logic** | Reasoning Gym | 37,000 (96 tasks) | Graph Coloring |
| 📋 **Instruction Following** | Llama-Nemotron | 10,000 | IFEval |

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Install Python dependencies
pip install -r verl/recipe/prolonged_grpo/data_prep/requirements.txt

# Ensure verl is installed
pip install -e .
```

### 2. Prepare All Datasets

```bash
# Simple: Prepare all datasets to default location
bash verl/recipe/prolonged_grpo/prepare_datasets.sh

# Custom: Specify data directory
bash verl/recipe/prolonged_grpo/prepare_datasets.sh --data-dir /path/to/data

# Selective: Prepare only specific domains
bash verl/recipe/prolonged_grpo/prepare_datasets.sh --datasets math,code,stem
```

### 3. Validate Prepared Datasets

```bash
# Validate all datasets
python3 verl/recipe/prolonged_grpo/data_prep/validate_datasets.py

# Custom data directory
python3 verl/recipe/prolonged_grpo/data_prep/validate_datasets.py --data_dir /path/to/data

# Verbose output with detailed statistics
python3 verl/recipe/prolonged_grpo/data_prep/validate_datasets.py --verbose
```

## 📁 Output Structure

After successful preparation, your data directory will look like:

```
~/data/prorl/
├── math/
│   ├── deepscaler-40k.parquet      # 40K math training problems
│   └── aime-2024.parquet           # AIME validation set
├── code/
│   ├── eurus-24k.parquet           # 24K code training problems
│   └── codeforces.parquet          # Codeforces validation set
├── stem/
│   ├── scp-25k.parquet             # 25K STEM training problems
│   └── gpqa-diamond.parquet        # GPQA validation set
├── logic/
│   ├── reasoning-gym-37k.parquet   # 37K logic training problems
│   └── graph-color.parquet         # Graph coloring validation set
├── instruct/
│   ├── llama-nemotron-10k.parquet  # 10K instruction training
│   └── ifeval.parquet              # IFEval validation set
└── dataset_preparation.log         # Preparation log
```

## 🛠️ Advanced Usage

### Custom Dataset Sources

If you have access to the original ProRL datasets, update the dataset names in `prepare_prorl_datasets.py`:

```python
# Update these lines with actual dataset repositories
dataset_name = "jysong/DeepScaleR-40k"  # Math
dataset_name = "PRIME-RL/Eurus-2-RL-Data"  # Code  
dataset_name = "scify/SCP-116K"  # STEM
dataset_name = "reasoning-machines/reasoning-gym"  # Logic
dataset_name = "nvidia/Llama-Nemotron-10k"  # Instruction
```

### Prepare Individual Domains

```bash
# Math only (40K examples)
python3 -m verl.recipe.prolonged_grpo.data_prep.prepare_prorl_datasets --datasets math

# Code + STEM only
python3 -m verl.recipe.prolonged_grpo.data_prep.prepare_prorl_datasets --datasets code,stem

# With HDFS backup
python3 -m verl.recipe.prolonged_grpo.data_prep.prepare_prorl_datasets --hdfs_dir /user/data/prorl
```

### Validation Options

```bash
# Save validation report to JSON
python3 verl/recipe/prolonged_grpo/data_prep/validate_datasets.py --output validation_report.json

# Check specific directory
python3 verl/recipe/prolonged_grpo/data_prep/validate_datasets.py --data_dir /custom/path

# Get detailed statistics
python3 verl/recipe/prolonged_grpo/data_prep/validate_datasets.py --verbose
```

## 📋 Dataset Format

All datasets follow the standard verl format:

```python
{
    "data_source": "math_deepscaler",       # Domain identifier
    "prompt": [                             # Chat format
        {"role": "user", "content": "..."}
    ],
    "ability": "math",                      # Capability category
    "reward_model": {                       # Reward function config
        "style": "rule",                    # Evaluation method
        "ground_truth": "42"                # Expected answer
    },
    "extra_info": {                         # Metadata
        "split": "train",
        "index": 0,
        "original_source": "DeepScaleR",
        "question": "...",
        "answer": "..."
    }
}
```

## 🔧 Troubleshooting

### Common Issues

1. **Missing HuggingFace Datasets**
   ```bash
   # Login to HuggingFace if needed
   huggingface-cli login
   
   # Update datasets library
   pip install --upgrade datasets
   ```

2. **Memory Issues with Large Datasets**
   ```bash
   # Process datasets one at a time
   bash prepare_datasets.sh --datasets math
   bash prepare_datasets.sh --datasets code
   # ... etc
   ```

3. **HDFS Connectivity Issues**
   ```bash
   # Skip HDFS if not available
   bash prepare_datasets.sh --hdfs-dir ""
   ```

4. **Validation Errors**
   ```bash
   # Check detailed errors
   python3 validate_datasets.py --verbose --output errors.json
   ```

### Dataset Fallbacks

The preparation script includes automatic fallbacks when original datasets are unavailable:

- **Math**: DeepScaleR → MATH + AIME + AMC competitions
- **Code**: Eurus-2-RL → APPS + CodeContests + HumanEval
- **STEM**: SCP-116K → GPQA + SciQ + ARC-Challenge
- **Logic**: Reasoning Gym → Synthetic reasoning tasks (96 task types)
- **Instruction**: Llama-Nemotron → Alpaca + Vicuna + OASST

## 📊 Data Statistics

After preparation, expect these approximate statistics:

| Metric | Value |
|--------|-------|
| Total Training Examples | 136,000 |
| Total Validation Examples | ~5,000 |
| Average Prompt Length | ~200 tokens |
| Average Response Length | ~500 tokens |
| Disk Space Required | ~500 MB |
| Preparation Time | 30-60 minutes |

## 🔗 Integration with ProRL Training

Once datasets are prepared, update your ProRL config:

```yaml
# verl/recipe/prolonged_grpo/config/prolonged_grpo_trainer.yaml
data:
  train_files: [
    "~/data/prorl/math/deepscaler-40k.parquet",
    "~/data/prorl/code/eurus-24k.parquet", 
    "~/data/prorl/stem/scp-25k.parquet",
    "~/data/prorl/logic/reasoning-gym-37k.parquet",
    "~/data/prorl/instruct/llama-nemotron-10k.parquet"
  ]
  val_files: [
    "~/data/prorl/math/aime-2024.parquet",
    "~/data/prorl/code/codeforces.parquet",
    "~/data/prorl/stem/gpqa-diamond.parquet", 
    "~/data/prorl/logic/graph-color.parquet",
    "~/data/prorl/instruct/ifeval.parquet"
  ]
```

Then start training:

```bash
cd verl/recipe/prolonged_grpo
bash run_prolonged_grpo_qwen_1.5b.sh
```

## 📖 References

- **ProRL Paper**: "ProRL: Prolonged Reinforcement Learning" 
- **MATH Dataset**: [hendrycks/competition_math](https://huggingface.co/datasets/hendrycks/competition_math)
- **Eurus-2-RL**: [PRIME-RL/Eurus-2-RL-Data](https://huggingface.co/datasets/PRIME-RL/Eurus-2-RL-Data)
- **GPQA**: [Idavidrein/gpqa](https://huggingface.co/datasets/Idavidrein/gpqa)

## 🐛 Issues & Contributing

If you encounter issues with dataset preparation:

1. Check the preparation log: `~/data/prorl/dataset_preparation.log`
2. Run validation with verbose output: `--verbose`
3. Try preparing individual domains separately
4. Open an issue with the error details

For contributing new dataset sources or improvements, please submit a pull request with:
- Updated dataset mappings in `prepare_prorl_datasets.py`
- Additional validation checks in `validate_datasets.py`  
- Documentation updates in this README 
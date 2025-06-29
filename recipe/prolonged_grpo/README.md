# ProRL: Prolonged Reinforcement Learning for verl

Complete implementation of **"ProRL: Prolonged Reinforcement Learning"** research paper, achieving **state-of-the-art 1.5B reasoning model** performance through extended RL training across 5 domains.

## 🎯 **Key Results from Paper**

**Nemotron-Research-Reasoning-Qwen-1.5B** (our target) vs. **DeepSeek-R1-Distill-Qwen-1.5B** (baseline):

| Domain | Baseline | ProRL Model | Improvement |
|--------|----------|-------------|-------------|
| 🧮 **Math** | 44.45% | **60.14%** | **+15.7%** |
| 💻 **Code** | 23.08% | **37.49%** | **+14.4%** |
| 🔬 **STEM** | 15.86% | **41.78%** | **+25.9%** |
| 🧩 **Logic** | 4.24% | **59.06%** | **+54.8%** |
| 📋 **Instruction** | 44.05% | **66.02%** | **+22.0%** |

**Key Finding**: *RL can expand reasoning boundaries beyond base model capabilities when given sufficient training time and diverse tasks.*

## 📊 **Dataset Preparation (136K Examples)**

### **Quick Start: Prepare All Datasets**

```bash
# 1. Install dependencies
pip install -r data_prep/requirements.txt

# 2. Prepare all 5 domains (one command!)
bash prepare_datasets.sh

# 3. Validate datasets
python3 data_prep/validate_datasets.py

# 4. Start training
bash run_prolonged_grpo_qwen_1.5b.sh
```

### **Dataset Composition (Appendix D)**

| Domain | Dataset Source | Examples | Reward Type | Description |
|--------|---------------|----------|-------------|-------------|
| 🧮 **Math** | DeepScaleR | **40,000** | Binary | Math competitions with \\boxed{} format |
| 💻 **Code** | Eurus-2-RL | **24,000** | Continuous | Programming contests (test case pass rate) |
| 🔬 **STEM** | SCP-116K | **25,000** | Binary | Scientific reasoning (GPT-4o filtered) |
| 🧩 **Logic** | Reasoning Gym | **37,000** | Continuous | 96 reasoning tasks, synthetic generation |
| 📋 **Instruction** | Llama-Nemotron | **10,000** | Continuous | Constraint-following instructions |

### **Advanced Dataset Options**

```bash
# Prepare specific domains only
bash prepare_datasets.sh --datasets math,code,stem

# Custom data directory
bash prepare_datasets.sh --data-dir /path/to/data

# With HDFS backup
bash prepare_datasets.sh --hdfs-dir /user/data/prorl

# Individual domain preparation
python3 -m data_prep.prepare_prorl_datasets --datasets math
```

## 🚀 **Training: 8-Run Recipe (Appendix E)**

### **Training Overview**
- **Hardware**: 4×8 H100-80GB nodes (32 GPUs)
- **Duration**: ~16,000 GPU hours across 2000+ steps
- **Algorithm**: GRPO + DAPO with KL regularization
- **Key Innovation**: Reference policy resets + prolonged training

### **8-Run Training Schedule**

| Run | Focus | Context | Rollout | Key Changes |
|-----|--------|---------|---------|-------------|
| **1-2** | Initial training + reset | 8096 | 16 | 4 domains (no instruction) |
| **3** | Add instruction data | 8096 | 16 | 5th domain integration |
| **4-5** | Reward shaping | 8096 | 16 | Termination penalties |
| **6-7** | Rollout scaling | 8096 | 32 | Increased exploration |
| **8** | Context expansion | **16384** | 16 | Final capability boost |

### **Quick Training Start**

```bash
# Full-scale training (4×8 H100 nodes)
export NNODES=4 GPUS_PER_NODE=8
bash run_prolonged_grpo_qwen_1.5b.sh

# Test training (smaller scale)
bash test_prolonged_grpo_minimal.sh
```

## 📋 **Implementation Details**

### **Core Algorithm Components**

1. **GRPO + DAPO**: Group relative policy optimization with decoupled clipping
2. **KL Regularization**: Prevents entropy collapse, maintains exploration
3. **Reference Resets**: Periodic hard resets every 500 steps + plateau detection
4. **Dynamic Sampling**: Filter prompts with accuracy 0 or 1 (no learning signal)
5. **Multi-Stage Training**: 8 sequential runs with different hyperparameters

### **Key Hyperparameters (Exact Paper Values)**

```yaml
# Training configuration
train_batch_size: 256
mini_batch_size: 64
learning_rate: 2e-6  # Constant AdamW
max_response_length: 8096  # → 16384 in final run

# DAPO decoupled clipping  
clip_ratio_low: 0.2   # ε_low
clip_ratio_high: 0.4  # ε_high (higher for exploration)

# KL regularization
kl_coef: 0.001       # β for KL penalty
use_kl_in_reward: true

# Sampling parameters
temperature: 1.2     # High for exploration
top_p: 0.95
rollout_n: 16 → 32 → 16  # Dynamic across runs
```

### **Research Insights Implemented**

1. **"The Weaker the Start, the Stronger the Gain"**: Tasks where base model struggles show largest RL improvements
2. **Three Training Regimes**: Diminish (narrow outputs), Plateau (early saturation), Sustained (continued gains)
3. **Novel Reasoning Patterns**: RL discovers solutions absent in base model, measurable via creativity index
4. **Pass@k Expansion**: Prolonged training expands reasoning boundaries beyond base model limitations

## 🔍 **Validation & Analysis**

### **Continuous Monitoring** 
```bash
# Validate prepared datasets
python3 data_prep/validate_datasets.py --verbose

# Training progress monitoring (automatic)
# - AIME2024 (Math)
# - Codeforces (Code)  
# - GPQA-Diamond (STEM)
# - Graph Coloring (Logic)
# - IFEval (Instruction)
```

### **Research Analysis Tools**

```python
# Creativity index measurement
def creativity_index(response, pretraining_corpus):
    overlap = compute_ngram_overlap(response, pretraining_corpus)
    return 1.0 - overlap  # Higher = more novel

# Pass@k evaluation (up to k=256)
# OOD generalization testing
# Reasoning boundary analysis
```

## 📁 **Directory Structure**

```
verl/recipe/prolonged_grpo/
├── config/
│   └── prolonged_grpo_trainer.yaml      # Main training config
├── data_prep/                           # Dataset preparation
│   ├── prepare_prorl_datasets.py        # Main preparation script
│   ├── validate_datasets.py             # Validation script  
│   ├── requirements.txt                 # Dependencies
│   └── README.md                        # Dataset documentation
├── prolonged_grpo_ray_trainer.py        # ProRL trainer class
├── main_prolonged_grpo.py               # Training entry point
├── run_prolonged_grpo_qwen_1.5b.sh      # Production training script
├── test_prolonged_grpo_minimal.sh       # Test training script
├── prepare_datasets.sh                  # Dataset preparation script
├── __init__.py                          # Package exports
├── README.md                            # This file
└── PAPER_ALIGNMENT.md                   # Complete paper compliance
```

## 🔧 **Quick Troubleshooting**

### **Common Issues**

1. **Missing datasets**: Run `bash prepare_datasets.sh` first
2. **Memory issues**: Reduce batch size or enable gradient checkpointing
3. **HDFS errors**: Use `--hdfs-dir ""` to skip HDFS backup
4. **Validation failures**: Check `data_prep/validate_datasets.py --verbose`

### **Hardware Requirements**

- **Minimum**: 1×8 H100 (test training)
- **Recommended**: 4×8 H100 (paper reproduction)
- **Memory**: ~80GB per GPU for 1.5B model
- **Storage**: ~1GB for datasets, ~50GB for checkpoints

## 📖 **Key References**

- **Paper**: "ProRL: Prolonged Reinforcement Learning" 
- **Base Model**: [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
- **Target Model**: [Nemotron-Research-Reasoning-Qwen-1.5B](https://huggingface.co/nvidia/Nemotron-Research-Reasoning-Qwen-1.5B)
- **Framework**: [verl](https://github.com/volcengine/verl)

## 🎯 **Success Metrics**

Your implementation is working correctly if you achieve:

- ✅ **Dataset Preparation**: 136K examples across 5 domains
- ✅ **Training Stability**: 2000+ steps without divergence  
- ✅ **Performance Gains**: Improvements on all 5 domains
- ✅ **Reasoning Expansion**: Pass@k improvements on challenging tasks
- ✅ **Novel Solutions**: Higher creativity index scores

## 🚀 **Next Steps**

1. **Prepare datasets**: `bash prepare_datasets.sh`
2. **Start training**: `bash run_prolonged_grpo_qwen_1.5b.sh`  
3. **Monitor progress**: Validation metrics every 50 steps
4. **Analyze results**: Pass@k evaluation and creativity analysis
5. **Scale up**: Move to production hardware for full reproduction

This implementation provides a complete, paper-faithful reproduction of the ProRL methodology, enabling researchers to achieve state-of-the-art reasoning performance through prolonged reinforcement learning. 
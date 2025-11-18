# Finetuning

This guide provides installation instructions for running the Unsloth fine-tuning script on your local machine as a `.py` file.

## Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (recommended for training)
- pip package manager
- At least 20GB free disk space
- GPU with at least 16GB VRAM (recommended)

## Installation Steps

### 1. Create a Virtual Environment (Recommended)
```bash
# Create a virtual environment
python -m venv unsloth_env

# Activate the virtual environment
# On Windows:
unsloth_env\Scripts\activate

# On macOS/Linux:
source unsloth_env/bin/activate
```

### 2. Install PyTorch with CUDA Support

Visit [PyTorch's official website](https://pytorch.org/get-started/locally/) to get the command for your specific system. 

### 3. Install Core Dependencies

## Quick Installation (All-in-One)

You can also install everything at once:
```bash
# Activate your virtual environment first, then run:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install unsloth transformers==4.56.2 trl==0.22.2 sentencepiece protobuf "datasets>=3.4.1,<4.0.0" "huggingface_hub>=0.34.0" accelerate peft bitsandbytes triton xformers unsloth_zoo cut_cross_entropy hf_transfer

```
or use the requirement.txt file. (Recommended)

```bash
pip install -r requirement.txt
```
## One by one. (You can use this if above causes issues to find out which library is causing issue) 


```bash
# Install unsloth
pip install unsloth

# Install specific versions of transformers and trl
pip install transformers==4.56.2
pip install trl==0.22.2

# Install additional required packages
pip install sentencepiece protobuf
pip install "datasets>=3.4.1,<4.0.0"
pip install "huggingface_hub>=0.34.0"
pip install accelerate
pip install peft
pip install bitsandbytes
```

### 4. Install Optional Dependencies (Recommended for Performance)
```bash
# For better performance
pip install triton  # Note: May not work on Windows
pip install xformers

# For unsloth zoo models
pip install unsloth_zoo

# For optimized cross-entropy
pip install cut_cross_entropy

# For faster downloads from Hugging Face
pip install hf_transfer
```



## Verify Installation

Run the following commands to verify your installation:
```bash
# Check if unsloth is installed
python -c "from unsloth import FastLanguageModel; print('Unsloth installed successfully!')"

# Check CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA devices: {torch.cuda.device_count()}')"
```

## Running Your Script

Once everything is installed, run your Python script:
```bash
python qwen3_(14b)_reasoning_conversational_action_trajectory_w_inference_script_virtual_home.py
```

## Troubleshooting

### CUDA Issues

**Check CUDA installation:**
```bash
nvcc --version
```

**Check GPU availability in PyTorch:**
```python
import torch
print(torch.cuda.is_available())
print(torch.cuda.device_count())
print(torch.cuda.get_device_name(0))
```


## Environment Variables (Optional)

For faster Hugging Face Hub downloads:
```bash
# Linux/macOS
export HF_HUB_ENABLE_HF_TRANSFER=1

# Windows (Command Prompt)
set HF_HUB_ENABLE_HF_TRANSFER=1

# Windows (PowerShell)
$env:HF_HUB_ENABLE_HF_TRANSFER=1
```



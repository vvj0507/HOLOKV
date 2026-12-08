# HoloKV LM Studio Generator Plugin (Option 2B)

Keep the **LM Studio Desktop Chat UI** while running your local **9B / 8B / 7B LLM** through **HoloKV's real 4.5-bit `uint8` packed progressive KV cache** (`-71.88%` KV VRAM, Block-Local RoPE-Tracking, Cauchy-Schwarz R-FWHT, Dual-Trigger Adaptive control).

Designed specifically for consumer NVIDIA GPUs such as **RTX 4070 Laptop (8 GB VRAM)**:
- Model weights load in **4-bit NF4 (`--load-in-4bit`, ~5.5 GB for 9B)**
- Historical KV cache is sealed every 64 tokens into **4.5-bit `uint8` bit-planes** (zero BF16 history retained!)
- Native `<think>...</think>` streaming renders inside LM Studio's collapsible **Thinking** panel, plus live KV VRAM telemetry after each reply.

## Quick Setup (Windows / Linux)

### 1. Install Python GPU Backend (one-time)
```powershell
cd D:\klo\HoloKV
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install transformers accelerate bitsandbytes
pip install -e .
```

### 2. Start the Local HoloKV 9B Server (Terminal 1)
Replace `--model` with your HuggingFace 9B model ID or local directory (e.g. `Qwen/Qwen3-8B`, `THUDM/glm-4-9b-chat`, `google/gemma-2-9b-it`, or local path):
```powershell
python -m holokv.server --model <your-9b-model-id> --load-in-4bit --mode holokv_adaptive --port 8765
```
*(Or test LM Studio plugin connectivity first without downloading a model: `python -m holokv.server --mock --port 8765`)*

### 3. Attach the Plugin to LM Studio (Terminal 2)
```powershell
cd D:\klo\HoloKV\plugins\lmstudio-holokv
npm install
lms dev
```

### 4. Select `holokv/holokv-local-engine` in LM Studio
Open **LM Studio -> Chat**, pick **`holokv/holokv-local-engine`** from the top model/generator dropdown, and chat normally! You can switch between `HoloKV-Adaptive`, `HoloKV Full-4b`, `HoloKV Base-2b`, and `Full BF16` live in LM Studio's right sidebar.

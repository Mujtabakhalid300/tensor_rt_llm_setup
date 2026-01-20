This is the **advanced, high-performance guide** tailored for the **H100**.

To achieve "peak performance" on an H100, we must use **FP8 (8-bit Floating Point)** quantization. The H100's Transformer Engine is specifically designed to accelerate FP8 tensor cores, potentially doubling throughput compared to BF16 while using significantly less memory (allowing larger batch sizes on your 24GB slice).

### **Key Changes for FP8**

1. **Calibration:** We cannot just "switch" to FP8; we must "calibrate" the model. This involves running a small amount of text data through the model so it learns the range of activation values to preserve accuracy.
2. **Dataset Dependency:** You need to download a small calibration dataset on your internet PC.

---

### **Phase 1: Preparation (On Internet PC)**

You need to download the Docker image, Model, and a **Calibration Dataset**.

#### **1. Download Docker Image & Model (Same as before)**

```bash
# Docker Image
docker pull nvcr.io/nvidia/tensorrt-llm/release:v0.16.0
docker save nvcr.io/nvidia/tensorrt-llm/release:v0.16.0 -o trt_llm_v0.16.0.tar

# Model
pip install -U "huggingface_hub[cli]"
huggingface-cli download Qwen/Qwen2.5-Coder-7B-Instruct \
    --local-dir ./Qwen2.5-Coder-7B-Instruct \
    --local-dir-use-symlinks False

```

#### **2. Download Calibration Dataset (New Step)**

The quantization script needs text samples to calibrate. We will use the `cnn_dailymail` dataset (standard for this).
*Download the first validation file manually:*

1. Go to: [HuggingFace cnn_dailymail](https://www.google.com/search?q=https://huggingface.co/datasets/cnn_dailymail/tree/main/3.0.0)
2. Download `validation-00000-of-00001.parquet` (it’s small, ~15MB).
3. Rename it to `calib_data.parquet` for simplicity.

#### **3. Transfer Files**

Move these to your offline GPU server:

1. `trt_llm_v0.16.0.tar`
2. Folder `Qwen2.5-Coder-7B-Instruct`
3. File `calib_data.parquet`

---

### **Phase 2: Setup (On Offline GPU Server)**

#### **1. Directory Structure**

Organize your files precisely:

```bash
mkdir -p /data/llm-serving/model_input
mkdir -p /data/llm-serving/model_output
mkdir -p /data/llm-serving/engine_output
mkdir -p /data/llm-serving/calib

```

* Place `Qwen2.5-Coder-7B-Instruct` inside `/data/llm-serving/model_input/`.
* Place `calib_data.parquet` inside `/data/llm-serving/calib/`.

#### **2. Start Docker**

```bash
docker load -i trt_llm_v0.16.0.tar

docker run --rm -it \
    --runtime=nvidia \
    --gpus all \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /data/llm-serving:/workspace \
    -p 8000:8000 \
    nvcr.io/nvidia/tensorrt-llm/release:v0.16.0 bash

```

---

### **Phase 3: Quantize & Build FP8 Engine (Inside Docker)**

This is the critical part for speed. We use NVIDIA ModelOpt (included in the image) to quantize the weights and activations to FP8.

#### **Step 1: Quantization (Calibration)**

We run the quantization script. This reads the BF16 weights, runs the calibration data through them, and outputs scaling factors (scales) along with the weights.

```bash
cd /app/tensorrt_llm/examples/qwen

# We use the built-in quantization script
# Note: We point to our local parquet file for calibration to avoid internet access
python3 ../quantization/quantize.py \
    --model_dir /workspace/model_input/Qwen2.5-Coder-7B-Instruct \
    --dtype bfloat16 \
    --qformat fp8 \
    --kv_cache_dtype fp8 \
    --output_dir /workspace/model_output/qwen_fp8_ckpt \
    --calib_dataset /workspace/calib/calib_data.parquet \
    --tp_size 1

```

* `--qformat fp8`: Enables FP8 for weights and activations (GEMM).
* `--kv_cache_dtype fp8`: Compresses the KV cache to FP8 (Crucial for 24GB VRAM! It lets you fit 2x more context).

#### **Step 2: Build the FP8 Engine**

Now compile the quantized checkpoint. The build flags must strictly match the quantization.

```bash
trtllm-build \
    --checkpoint_dir /workspace/model_output/qwen_fp8_ckpt \
    --output_dir /workspace/engine_output/qwen_fp8_engine \
    --gemm_plugin fp8 \
    --gpt_attention_plugin fp8 \
    --max_batch_size 128 \
    --max_input_len 8192 \
    --max_num_tokens 8192 \
    --strongly_typed

```

* `--gemm_plugin fp8`: Tells TRT to use H100 FP8 tensor cores.
* `--max_batch_size 128`: Since FP8 cuts memory usage significantly, we can increase the batch size (from 64 to 128) for higher throughput.

---

### **Phase 4: Serve the FP8 Model**

Launch the server with the new engine.

```bash
trtllm-serve \
    --model_path /workspace/engine_output/qwen_fp8_engine \
    --tokenizer_path /workspace/model_input/Qwen2.5-Coder-7B-Instruct \
    --host 0.0.0.0 \
    --port 8000

```

### **Why this is the "Peak Performance" setup:**

1. **Compute:** H100 FP8 Tensor Cores provide up to **2x the FLOPS** of BF16.
2. **Memory Bandwidth:** FP8 weights are half the size, effectively **doubling your memory bandwidth** (the usual bottleneck for LLMs).
3. **KV Cache:** Using `--kv_cache_dtype fp8` reduces the memory footprint of the context window by 50%, allowing you to handle longer conversations or more concurrent users on your 24GB slice without hitting Out-Of-Memory errors.

---

### **Verification (How to check it's working)**

Look at the server logs when it starts. You should see lines referencing **"FP8"** or **"TransformerEngine"**.

**Test Command (Host):**

```bash
curl -X POST "http://localhost:8000/v1/chat/completions" \
     -H "Content-Type: application/json" \
     -d '{
       "model": "qwen",
       "messages": [{"role": "user", "content": "Write a quick sort in Python."}],
       "max_tokens": 500
     }'

```

### **Troubleshooting the Offline Calibration**

If the `quantize.py` script complains about the dataset format (since we are manually providing a parquet file), you can create a simple dummy calibration script inside the container if necessary, but pointing to the parquet usually works with recent TRT-LLM versions.

**If `quantize.py` fails to read the parquet file offline:**
Run this simple Python snippet inside the container to generate a compatible JSONL file from your parquet (or just create a dummy one if you don't care about perfect accuracy):

```python
# Create a dummy calibration file if parquet fails
import json
data = [{"text": "Hello world " * 100} for _ in range(512)]
with open("/workspace/calib/calib.jsonl", "w") as f:
    for entry in data:
        json.dump(entry, f)
        f.write('\n')

```

Then use `--calib_dataset /workspace/calib/calib.jsonl` in the quantize command.

### **Next Step**

Would you like the **Python client script** that benchmarks this FP8 server against a standard implementation to visualize the speedup (Tokens Per Second)?

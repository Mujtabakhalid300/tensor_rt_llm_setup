This is a complete, step-by-step guide to deploying Qwen2.5-Coder-7B-Instruct on an offline H100 MIG (24GB) slice using TensorRT-LLM.

Since you are on an offline system, strict discipline with file transfer is required. We will use the latest trtllm-serve workflow, which provides an OpenAI-compatible API out of the box without the complexity of manually configuring Triton Inference Server XML files.

Phase 1: Preparation (On Internet PC)
You need to download three things: the Docker image, the model weights, and the Python dependencies.

1. Download the Docker Image
We will use the official NVIDIA TensorRT-LLM release image. It contains all necessary CUDA and Python dependencies. (Note: As of early 2026, we use the stable release. Ensure you have enough disk space.)

Bash

# Pull the latest stable image
docker pull nvcr.io/nvidia/tensorrt-llm/release:v0.16.0

# Save it to a tar file for offline transfer
docker save nvcr.io/nvidia/tensorrt-llm/release:v0.16.0 -o trt_llm_v0.16.0.tar
2. Download the Model
Use huggingface-cli to download the model correctly. Do not just "git clone" as that can miss LFS files or grab unnecessary history.

Bash

pip install -U "huggingface_hub[cli]"

# Download to a specific local folder
huggingface-cli download Qwen/Qwen2.5-Coder-7B-Instruct \
    --local-dir ./Qwen2.5-Coder-7B-Instruct \
    --local-dir-use-symlinks False
3. Transfer Files
Move the following to your offline GPU server (e.g., via USB or secure SCP):

trt_llm_v0.16.0.tar

The folder Qwen2.5-Coder-7B-Instruct

Phase 2: Setup (On Offline GPU Server)
1. Load the Docker Image
Bash

docker load -i trt_llm_v0.16.0.tar
2. Prepare Directory Structure
Create a clean workspace on the server to keep things organized.

Bash

mkdir -p /data/llm-serving/model_input
mkdir -p /data/llm-serving/model_output
mkdir -p /data/llm-serving/engine_output
Move your transferred Qwen2.5-Coder-7B-Instruct folder into /data/llm-serving/model_input/.

3. Start the Container
We will launch the container interactively to build the engine. We mount the current directory so files persist after the container stops.

Bash

# Adjust the volume paths (-v) to match your actual server paths
docker run --rm -it \
    --runtime=nvidia \
    --gpus all \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /data/llm-serving:/workspace \
    -p 8000:8000 \
    nvcr.io/nvidia/tensorrt-llm/release:v0.16.0 bash
(Note: gpus all allows the container to see the MIG slice if the host driver has configured it correctly. Inside the container, run nvidia-smi to verify you see the 24GB slice.)

Phase 3: Build the Engine (Inside Docker)
TensorRT-LLM requires converting the HuggingFace PyTorch weights into a compiled TensorRT engine optimized for the H100.

Step 1: Convert Checkpoint
We convert the HF model to the TensorRT-LLM checkpoint format.

--dtype bfloat16: H100 works best with BF16.

--tp_size 1: We are using 1 GPU slice.

Bash

# Inside the container /workspace
cd /app/tensorrt_llm/examples/qwen

# Convert weights
python3 convert_checkpoint.py \
    --model_dir /workspace/model_input/Qwen2.5-Coder-7B-Instruct \
    --output_dir /workspace/model_output/qwen_ckpt \
    --dtype bfloat16 \
    --tp_size 1
Step 2: Build the Engine
Now we compile the engine.

--gpt_attention_plugin bfloat16: Enables optimized FlashAttention.

--gemm_plugin bfloat16: Optimizes matrix multiplications.

--max_batch_size 64: Adjust based on expected load, 64 is safe for 24GB.

--max_input_len 8192: Context window. Qwen2.5 supports up to 128k, but for a 24GB card, limit this to 8k or 16k to prevent OOM (Out Of Memory).

Bash

trtllm-build \
    --checkpoint_dir /workspace/model_output/qwen_ckpt \
    --output_dir /workspace/engine_output/qwen_engine \
    --gemm_plugin bfloat16 \
    --gpt_attention_plugin bfloat16 \
    --max_batch_size 64 \
    --max_input_len 8192 \
    --max_num_tokens 8192
Phase 4: Serve the Model (Inside Docker)
We will use trtllm-serve, which spins up a high-performance C++ server compatible with the OpenAI API.

1. Launch the Server
Bash

trtllm-serve \
    --model_path /workspace/engine_output/qwen_engine \
    --tokenizer_path /workspace/model_input/Qwen2.5-Coder-7B-Instruct \
    --host 0.0.0.0 \
    --port 8000
If successful, you will see logs indicating the server is Healthy and listening on port 8000.

Why this is faster than Ollama:

H100 Optimization: The engine you built is compiled specifically for the H100's Hopper architecture using bfloat16 kernels.

In-flight Batching: trtllm-serve uses continuous batching (iteration-level scheduling), allowing it to process new requests while others are decoding, rather than waiting for a whole batch to finish.

Phase 5: Testing (Client Side)
Since the server is compatible with OpenAI, you can use curl or the standard Python openai library to test it from your application.

Test with Curl (from the host or another machine):

Bash

curl -X POST "http://localhost:8000/v1/chat/completions" \
     -H "Content-Type: application/json" \
     -d '{
       "model": "qwen",
       "messages": [
         {"role": "user", "content": "Write a Python function to calculate Fibonacci numbers."}
       ],
       "max_tokens": 500,
       "temperature": 0.7
     }'
Troubleshooting & Optimization
OOM (Out of Memory):

If the engine build fails or server crashes with OOM, reduce --max_batch_size to 16 or 32 in the build step.

Reduce --max_input_len if you don't need long context.

Tokenization Issues:

Ensure the --tokenizer_path points to the original HuggingFace folder (Phase 1 download), NOT the built engine folder. The server needs the tokenizer.json and tokenizer_config.json raw files.

H100 FP8 Speedup (Advanced):

The H100 is a beast at FP8. If you need even more speed (roughly 2x throughput), you can convert the checkpoint using --qformat fp8 in Step 1 (Convert Checkpoint).

Command modification: Add --enable_fp8 --fp8_kv_cache to the convert_checkpoint.py command.

Summary of Next Step
Would you like me to generate a Python script to stress-test this server once it is running, to measure exactly how many tokens per second (TPS) you are gaining over Ollama?

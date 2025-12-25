# Offline AI Coding Assistant (Qwen 2.5 Coder 32B)

## Goal

Deploy a high-performance AI coding assistant on a fully offline system using **Qwen 2.5 Coder 32B (Int4 GPTQ)** with **TensorRT-LLM**, optimized for **partitioned GPUs (MIG)**.

All models and TensorRT engines are stored on disk.  
The engine is built **once** and never needs rebuilding.

---

## System Requirements

- Linux OS
- NVIDIA GPU (MIG or full GPU)
- Docker
- NVIDIA Container Toolkit
- Internet access (Phase 1 only)

---

## 🛑 Phase 1: Internet System (Download Everything)

Perform these steps on a Linux PC **with internet access**.

### 1. Create Deployment Folder

```bash
mkdir -p ~/deploy_pkg/model
mkdir -p ~/deploy_pkg/engines
mkdir -p ~/deploy_pkg/docker_images
2. Download Model (Qwen 2.5 Coder 32B Int4)
The Int4 GPTQ model fits within MIG GPU memory constraints.

bash
Copy code
pip install huggingface-hub

huggingface-cli download Qwen/Qwen2.5-Coder-32B-Instruct-GPTQ-Int4 \
  --local-dir ~/deploy_pkg/model \
  --local-dir-use-symlinks False
3. Download & Save Docker Images
bash
Copy code
docker pull nvcr.io/nvidia/tensorrt-llm:v0.13.0
docker pull ghcr.io/open-webui/open-webui:main

docker save nvcr.io/nvidia/tensorrt-llm:v0.13.0 \
  -o ~/deploy_pkg/docker_images/trt_llm.tar

docker save ghcr.io/open-webui/open-webui:main \
  -o ~/deploy_pkg/docker_images/open_webui.tar
4. Transfer Files
Copy the entire deploy_pkg directory to a USB drive.

🛠️ Phase 2: Offline System (Installation & Build)
Perform these steps on the offline GPU system.

1. Restore Data
bash
Copy code
cp -r /path/to/usb/deploy_pkg ~/deploy_pkg
2. Load Docker Images
bash
Copy code
docker load -i ~/deploy_pkg/docker_images/trt_llm.tar
docker load -i ~/deploy_pkg/docker_images/open_webui.tar
3. Find GPU or MIG UUID
bash
Copy code
nvidia-smi -L
Example MIG UUID:

Copy code
MIG-12345678-abcd-1234-efgh-1234567890ab
If using a full GPU, replace GPU flags with:

bash
Copy code
--gpus all
4. Build TensorRT Engine (Run Once)
Start the builder container:

bash
Copy code
docker run --rm -it --ipc=host --ulimit memlock=-1 \
  --gpus '"device=PASTE_UUID_HERE"' \
  -v ~/deploy_pkg:/data \
  nvcr.io/nvidia/tensorrt-llm:v0.13.0 bash
Inside the container, convert weights:

bash
Copy code
python3 /app/tensorrt_llm/examples/qwen/convert_checkpoint.py \
  --model_dir /data/model \
  --output_dir /data/checkpoint \
  --use_weight_only \
  --weight_only_precision int4_gptq
Compile the TensorRT engine:

bash
Copy code
trtllm-build \
  --checkpoint_dir /data/checkpoint \
  --output_dir /data/engines/qwen32b \
  --gemm_plugin float16 \
  --gpt_attention_plugin float16 \
  --kv_cache_type fp8 \
  --max_batch_size 16 \
  --max_input_len 4096 \
  --max_output_len 2048 \
  --tp_size 1
Exit the container:

bash
Copy code
exit
🚀 Phase 3: Daily Usage (Run)
1. Start TensorRT-LLM Backend
bash
Copy code
docker run -d --rm --ipc=host --ulimit memlock=-1 \
  --gpus '"device=PASTE_UUID_HERE"' \
  -v ~/deploy_pkg:/data \
  -p 8000:8000 \
  --name trt_llm_server \
  nvcr.io/nvidia/tensorrt-llm:v0.13.0 \
  trtllm-serve \
    --model_path /data/engines/qwen32b \
    --host 0.0.0.0 \
    --port 8000 \
    --backend tensorrtllm
2. Start OpenWebUI Frontend
bash
Copy code
docker run -d --network host \
  --name open-webui \
  -v open-webui-data:/app/backend/data \
  -e OPENAI_API_BASE_URL=http://localhost:8000/v1 \
  -e OPENAI_API_KEY=dummy \
  ghcr.io/open-webui/open-webui:main
3. Access the UI
Open your browser and go to:

arduino
Copy code
http://localhost:8080
Notes
Fully offline after Phase 1

TensorRT engine is built once

MIG and full GPUs supported

Optimized for low-latency coding workloads

License & Disclaimer
Ensure compliance with NVIDIA, Hugging Face, and Qwen model licensing terms before use.

yaml
Copy code

---

If you want, I can also:
- Add **hardware sizing recommendations**
- Add **troubleshooting (OOM, MIG issues, Docker errors)**
- Convert this into a **GitHub template repo structure**

Just tell me.







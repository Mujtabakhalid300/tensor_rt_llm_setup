""DOWNLOAD NECESSARY DEPENDENCIES**

# tensor-rt-llm image
docker pull nvcr.io/nvidia/tensorrt-llm/release:1.1.0rc1
docker save -o tensorrt-llm.tar nvcr.io/nvidia/tensorrt-llm/release:1.1.0rc1

#hugging face models
pip install huggingface_hub

# Dolphin 8B
huggingface-cli download dphn/Dolphin3.0-Llama3.1-8B --local-dir ./dolphin-8b

# DeepSeek 8B
huggingface-cli download deepseek-ai/DeepSeek-R1-Distill-Llama-8B --local-dir ./deepseek-8b

tar -czf dolphin-8b.tar.gz dolphin-8b
tar -czf deepseek-8b.tar.gz deepseek-8b

# if customization is required donwload the tensor rt python repo
git clone https://github.com/NVIDIA/TensorRT-LLM.git
tar -czf TensorRT-LLM.tar.gz TensorRT-LLM

**move to your gpu server**

# run the tensor rt image
docker load -i tensorrt-llm.tar

#unzip models

tar -xzf dolphin-8b.tar.gz -C /opt/models/
tar -xzf deepseek-8b.tar.gz -C /opt/models/

run the tensor rt llm openai compatible server using docker 

docker run --rm -it --gpus all --ipc=host \
  -p 8001:8000 \   "PORT"
  -v /opt/models:/models \  "mount models path"
  nvcr.io/nvidia/tensorrt-llm/release:1.1.0rc1 \
  bash -lc 'trtllm-serve /models/dolphin-8b --host 0.0.0.0 --port 8000 --trust_remote_code'

#setup OPENWEBUI with the new tensor rt llm server 

**NOTE**
Use docker's port instead of using host network


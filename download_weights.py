from huggingface_hub import snapshot_download
import os
import sys

print("Downloading Mega-ASR weights...")
snapshot_download(
    repo_id="zhifeixie/Mega-ASR",
    local_dir="ckpt/Mega-ASR",
    local_dir_use_symlinks=False
)

print("Downloading base Qwen3-ASR model...")
snapshot_download(
    repo_id="Qwen/Qwen3-ASR-1.7B",
    local_dir="ckpt/Mega-ASR/Qwen3-ASR-1.7B",
    local_dir_use_symlinks=False
)

print("Preloading and materializing LoRA weights...")
# Add src to python path so we can import MegaASR
sys.path.append(os.path.abspath("src"))
from MegaASR.model.megaASR import MegaASR

# This will materialize the LoRA checkpoint once so it is cached and ready for vLLM
model = MegaASR(
    model_path="ckpt/Mega-ASR/Qwen3-ASR-1.7B",
    lora_dir="ckpt/Mega-ASR/mega-asr-merged",
    routing_enabled=False,
    backend="vllm",
    vllm_apply_lora_on_load=True,
    vllm_materialized_lora_dir="ckpt/Mega-ASR/mega-asr-vllm-materialized",
    vllm_materialize_lora_force=True,
    vllm_materialize_lora_device_map="cpu",  # Materialize on CPU during build to avoid needing a GPU
)

print("All weights downloaded and materialized successfully!")

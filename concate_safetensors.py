import os
import re
import torch
from safetensors.torch import load_file, save_file

def natural_key(fname):
    """
    Extract the starting index from filenames like '0_2620.safetensors'.
    """
    match = re.match(r"(\d+)_\d+\.safetensors", fname)
    return int(match.group(1)) if match else 0

def concat_safetensors(dir_path, output_path):
    print(f"[INFO] Loading shards from {dir_path}")
    
    files = [f for f in os.listdir(dir_path) if f.endswith(".safetensors")]
    if not files:
        raise ValueError("No safetensors found!")

    # Sort by starting index to ensure correct order
    files.sort(key=natural_key)
    print(f"[INFO] Found {len(files)} shards.")

    all_tensors = {}

    for fname in files:
        fpath = os.path.join(dir_path, fname)
        data = load_file(fpath)

        for tensor_key, tensor in data.items():
            if tensor_key not in all_tensors:
                all_tensors[tensor_key] = []
            all_tensors[tensor_key].append(tensor)

        print(f"  Loaded {fname}: keys={list(data.keys())}")

    print("[INFO] Concatenating...")
    merged = {}
    for tensor_key, tensors in all_tensors.items():
        merged[tensor_key] = torch.cat(tensors, dim=0)
        print(f"[INFO] {tensor_key}: shape={tuple(merged[tensor_key].shape)}")

    print(f"[INFO] Saving to {output_path}")
    save_file(merged, output_path)

    print("[INFO] Done!")


if __name__ == "__main__":
    input_dir = "/workspace/multimodal-sae/sae_cache/llava_llama_3_sae_la_1p6_131k_knowrecall_en_with_text_prompt/model.layers.24"
    output_file = "/workspace/multimodal-sae/sae_cache/llava_llama_3_sae_la_1p6_131k_knowrecall_en_with_text_prompt/model.layers.24.concat.safetensors"

    concat_safetensors(input_dir, output_file)

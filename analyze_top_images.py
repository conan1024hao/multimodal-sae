import json
from safetensors.torch import load_file
import torch
from tqdm import tqdm
import heapq
from datasets import load_dataset
from IPython.display import display

device = "cuda" if torch.cuda.is_available() else "cpu"

sae_cach_file_path = "/workspace/multimodal-sae/sae_cache/llava_llama_3_sae_la_1p6_131k_knowrecall_en_with_text_prompt/model.layers.24.concat.safetensors"

with open(sae_cach_file_path, "r") as f:
    sae_state_dict = load_file(sae_cach_file_path)
    print("============================")
    print("Loaded SAE state dictionary from safetensors file.")

FEATURE_IDX = 123909

locations = sae_state_dict["locations"]
activations = sae_state_dict["activations"]
max_feature_idx = locations[:, 2].max().item()
print(f"Maximum feature index in SAE: {max_feature_idx}")

top_5_activations = []

for loc, act in tqdm(zip(locations, activations), 
                      total=locations.shape[0], 
                      desc="Analyzing top images"):
    loc = loc.tolist()
    if loc[0] % 2 != 0:
        continue
    if loc[2] != FEATURE_IDX:
        continue
    
    heapq.heappush(top_5_activations, (act.item(), loc[0]))
    if len(top_5_activations) > 5:
        heapq.heappop(top_5_activations)

top_5_activations.sort(reverse=True)
print("Top 5 largest activations:")
for act, img_idx in top_5_activations:
    print(f"  Image {img_idx}: activation = {act}")

dataset = load_dataset("nlp-waseda/KnowRecall", split="en")

print("Top 5 images:")
for act, img_idx in top_5_activations:
    sample = dataset[img_idx]
    print(f"\nImage {img_idx} (activation = {act}):")
    if "image" in sample:
        image_path = "/workspace/multimodal-sae/tmp_image_show/image_{}.png".format(img_idx)
        sample["image"].save(image_path)
        print(f"  Saved image to {image_path}")
    else:
        print("  No image field found in dataset")
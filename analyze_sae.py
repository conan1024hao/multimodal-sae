import json
from safetensors.torch import load_file
import torch
from tqdm import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"

known_unknown_file_path = "/workspace/traveling-across-languages/known_unknown_image_idxs_knowrecall_en.json"
sae_cach_file_path = "/workspace/multimodal-sae/sae_cache/llava_llama_3_sae_la_1p6_131k_knowrecall_en_with_text_prompt/model.layers.24.concat.safetensors"

with open(known_unknown_file_path, "r") as f:
    known_unknown_data = json.load(f)
    known_image_idxs = known_unknown_data["known_image_idxs"]
    unknown_image_idxs = known_unknown_data["unknown_image_idxs"]
    print("============================")
    print("Loaded known and unknown image indices.")
    print(f"Number of known images: {len(known_image_idxs)}"
          f", Number of unknown images: {len(unknown_image_idxs)}")

with open(sae_cach_file_path, "r") as f:
    sae_state_dict = load_file(sae_cach_file_path)
    sae_dimension = 131072
    print("============================")
    print("Loaded SAE state dictionary from safetensors file.")

# -----------------------------------------------------------------------------
# 1. 准备工作：建立全局索引映射和结果容器
# -----------------------------------------------------------------------------
all_locs = sae_state_dict["locations"]
all_acts = sae_state_dict["activations"]
total_len = all_locs.shape[0]
num_images = len(known_image_idxs)

# 建立图片 ID 映射表 (O(1) 查找)
# 假设已知图片 ID 最大值不超过 range 范围，直接用 tensor 做 lookup table
# 获取所有 known_image_idxs 中最大的 ID 用于确定映射表大小`
max_known_id = max(known_image_idxs) 
mapper = torch.full((max_known_id + 1,), -1, device=device, dtype=torch.long)
known_idxs_tensor = torch.tensor(known_image_idxs, device=device)
# 将 known_image_idxs 映射为 0, 1, 2...
mapper[known_idxs_tensor] = torch.arange(len(known_image_idxs), device=device)

# 初始化最终结果矩阵 [sae_dimension, num_images]
final_grid = torch.zeros((sae_dimension, num_images), device=device, dtype=all_acts.dtype)

# -----------------------------------------------------------------------------
# 2. 分块流水线处理 (Batch Processing)
# -----------------------------------------------------------------------------
BATCH_SIZE = 10_000_000  # 每次处理 1000 万行，显存占用可控

for i in tqdm(range(0, total_len, BATCH_SIZE), desc="Processing SAE features"):
    # A. 切片：只取一小部分数据加载到 GPU
    end = min(i + BATCH_SIZE, total_len)
    batch_locs = all_locs[i:end].to(device, non_blocking=True)
    batch_acts = all_acts[i:end].to(device, non_blocking=True)

    # B. 过滤：向量化操作 (同之前的逻辑)
    # 过滤 1: locations[0] 必须是偶数
    mask_valid = (batch_locs[:, 0] % 2 == 0)
    batch_locs = batch_locs[mask_valid]
    batch_acts = batch_acts[mask_valid]

    if batch_locs.shape[0] == 0: continue

    # 计算原始 Image ID
    raw_img_idxs = batch_locs[:, 0] // 2
    
    # 过滤 2: Image ID 必须在映射表范围内
    mask_in_range = (raw_img_idxs <= max_known_id)
    batch_locs = batch_locs[mask_in_range]
    batch_acts = batch_acts[mask_in_range]
    raw_img_idxs = raw_img_idxs[mask_in_range]

    if batch_locs.shape[0] == 0: continue

    # 映射 Image ID
    mapped_img_idxs = mapper[raw_img_idxs]

    # 过滤 3: Image ID 必须是我们感兴趣的 (mapped_idx != -1)
    mask_known = (mapped_img_idxs != -1)
    
    # 获取最终有效的 feature_idx 和 image_pos
    valid_feature_idxs = batch_locs[mask_known, 2].long()
    valid_img_pos = mapped_img_idxs[mask_known]
    valid_acts = batch_acts[mask_known]

    if valid_acts.shape[0] == 0: continue

    # C. 聚合：直接更新全局结果矩阵 (scatter_reduce_)
    # 算出扁平化索引
    flat_indices = valid_feature_idxs * num_images + valid_img_pos
    
    # 原地更新 final_grid，取最大值
    final_grid.view(-1).scatter_reduce_(
        0, 
        flat_indices, 
        valid_acts, 
        reduce="amax", 
        include_self=True
    )

    del batch_locs, batch_acts, mask_valid, mask_known

# -----------------------------------------------------------------------------
# 3. 结果导出 (转回 CPU 和 字典)
# -----------------------------------------------------------------------------
final_grid = final_grid.cpu()
known_feature_activations = {}
for feature_idx in range(sae_dimension):
    known_feature_activations[feature_idx] = {
        "activations": final_grid[feature_idx].tolist(),
        "avg_activation": final_grid[feature_idx].mean().item()
    }

print("============================")
print("Top 10 features by average activation for known images:")
top_known_features = sorted(known_feature_activations.items(), key=lambda x: x[1]["avg_activation"], reverse=True)[:10]
for feature_idx, data in top_known_features:
    print(f"Feature {feature_idx}: Average Activation = {data['avg_activation']}, Head 10: {data['activations'][:10]}")


# 同样地处理unknown images
num_images = len(unknown_image_idxs)
max_unknown_id = max(unknown_image_idxs) 
mapper = torch.full((max_unknown_id + 1,), -1, device=device, dtype=torch.long)
unknown_idxs_tensor = torch.tensor(unknown_image_idxs, device=device)
# 将 unknown_image_idxs 映射为 0, 1, 2...
mapper[unknown_idxs_tensor] = torch.arange(len(unknown_image_idxs), device=device)

# 初始化最终结果矩阵 [sae_dimension, num_images]
final_grid = torch.zeros((sae_dimension, num_images), device=device, dtype=all_acts.dtype)

# -----------------------------------------------------------------------------
# 2. 分块流水线处理 (Batch Processing)
# -----------------------------------------------------------------------------
BATCH_SIZE = 10_000_000  # 每次处理 1000 万行，显存占用可控

for i in tqdm(range(0, total_len, BATCH_SIZE), desc="Processing SAE features"):
    # A. 切片：只取一小部分数据加载到 GPU
    end = min(i + BATCH_SIZE, total_len)
    batch_locs = all_locs[i:end].to(device, non_blocking=True)
    batch_acts = all_acts[i:end].to(device, non_blocking=True)

    # B. 过滤：向量化操作 (同之前的逻辑)
    # 过滤 1: locations[0] 必须是偶数
    mask_valid = (batch_locs[:, 0] % 2 == 0)
    batch_locs = batch_locs[mask_valid]
    batch_acts = batch_acts[mask_valid]

    if batch_locs.shape[0] == 0: continue

    # 计算原始 Image ID
    raw_img_idxs = batch_locs[:, 0] // 2
    
    # 过滤 2: Image ID 必须在映射表范围内
    mask_in_range = (raw_img_idxs <= max_unknown_id)
    batch_locs = batch_locs[mask_in_range]
    batch_acts = batch_acts[mask_in_range]
    raw_img_idxs = raw_img_idxs[mask_in_range]

    if batch_locs.shape[0] == 0: continue

    # 映射 Image ID
    mapped_img_idxs = mapper[raw_img_idxs]

    # 过滤 3: Image ID 必须是我们感兴趣的 (mapped_idx != -1)
    mask_unknown = (mapped_img_idxs != -1)
    
    # 获取最终有效的 feature_idx 和 image_pos
    valid_feature_idxs = batch_locs[mask_unknown, 2].long()
    valid_img_pos = mapped_img_idxs[mask_unknown]
    valid_acts = batch_acts[mask_unknown]

    if valid_acts.shape[0] == 0: continue

    # C. 聚合：直接更新全局结果矩阵 (scatter_reduce_)
    # 算出扁平化索引
    flat_indices = valid_feature_idxs * num_images + valid_img_pos
    
    # 原地更新 final_grid，取最大值
    final_grid.view(-1).scatter_reduce_(
        0, 
        flat_indices, 
        valid_acts, 
        reduce="amax", 
        include_self=True
    )

    del batch_locs, batch_acts, mask_valid, mask_unknown

# -----------------------------------------------------------------------------
# 3. 结果导出 (转回 CPU 和 字典)
# -----------------------------------------------------------------------------
final_grid = final_grid.cpu()
unknown_feature_activations = {}
for feature_idx in range(sae_dimension):
    unknown_feature_activations[feature_idx] = {
        "activations": final_grid[feature_idx].tolist(),
        "avg_activation": final_grid[feature_idx].mean().item()
    }

print("============================")
print("Top 10 features by average activation for unknown images:")
top_unknown_features = sorted(unknown_feature_activations.items(), key=lambda x: x[1]["avg_activation"], reverse=True)[:10]
for feature_idx, data in top_unknown_features:
    print(f"Feature {feature_idx}: Average Activation = {data['avg_activation']}, Head 10: {data['activations'][:10]}")

scores_known = {}
scores_unknown = {}
for feature_idx in range(sae_dimension):
    if feature_idx == 124864:
        print("Debugging feature 124864")
        print(f"  Known avg activation: {known_feature_activations[feature_idx]['avg_activation']}")
        print(f"  Unknown avg activation: {unknown_feature_activations[feature_idx]['avg_activation']}")
    scores_known[feature_idx] = known_feature_activations[feature_idx]["avg_activation"] - unknown_feature_activations[feature_idx]["avg_activation"]
    scores_unknown[feature_idx] = unknown_feature_activations[feature_idx]["avg_activation"] - known_feature_activations[feature_idx]["avg_activation"]

print("============================")
print("Top 10 features by score difference (known - unknown):")
top_score_known = sorted(scores_known.items(), key=lambda x: x[1], reverse=True)[:10]
print("Feature\tScore Difference")
for feature_idx, score in top_score_known:
    print(f"{feature_idx}\t{score}")
print("============================")
print("Top 10 features by score difference (unknown - known):")
top_score_unknown = sorted(scores_unknown.items(), key=lambda x: x[1], reverse=True)[:10]
print("Feature\tScore Difference")
for feature_idx, score in top_score_unknown:
    print(f"{feature_idx}\t{score}")
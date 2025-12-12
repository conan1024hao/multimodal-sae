import json


FILE_PATH = "/workspace/traveling-across-languages/logs/knowrecall/llama3-llava-next-8b/1203_1651_model_outputs_llava_model_args_390f65/knowrecall_en.json"

with open(FILE_PATH, "r") as f:
    data = json.load(f)

results_dir = {
    "known_image_idxs": [],
    "unknown_image_idxs": []
}

for idx, entry in enumerate(data["logs"]):
    if idx % 2 != 0:
        continue
    
    image_id = entry["doc_id"] // 2
    exact_match = entry["exact_match"]
    next_exact_match = data["logs"][idx + 1]["exact_match"] if idx + 1 < len(data["logs"]) else False
    
    if exact_match and next_exact_match:
        results_dir["known_image_idxs"].append(image_id)
    elif not exact_match and not next_exact_match:
        results_dir["unknown_image_idxs"].append(image_id)

with open("known_unknown_image_idxs_knowrecall_en.json", "w") as f:
    json.dump(results_dir, f, indent=4)

#!/bin/bash

LOG="/workspace/multimodal-sae/log_1211_clamp_sheet.txt"
# start with a fresh log file (remove the leading ":" to keep previous content)
: > "$LOG"
# redirect all stdout/stderr to the log (and still show on console)
exec > >(tee -a "$LOG") 2>&1

# known_feature_idxs=(47897 47749 23345 129501 29942)
unknown_feature_idxs=(63028 6200 115896)
# random_feature_idxs=(1 12345 67890 23456 78901)

images=("tokyo_tower.jpg" "one_world_trade_center.png" "niaochao.png")


for image in "${images[@]}"
do
    python tools/model_steering.py \
        -t "What is this place called?" \
        --sae-path "lmms-lab/llama3-llava-next-8b-hf-sae-131k" \
        -k 5 \
        -f "${unknown_feature_idxs[@]}" \
    -i /workspace/test_imgs/$image
done

# for feature_idx in "${known_feature_idxs[@]}"
# do
#     for image in "${images[@]}"
#     do
#         python tools/model_steering.py \
#             -t "What is this place called?" \
#             --sae-path "lmms-lab/llama3-llava-next-8b-hf-sae-131k" \
#             -k 50 -f $feature_idx \
#             -i /workspace/test_imgs/$image
#     done
# done

for feature_idx in "${unknown_feature_idxs[@]}"
do
    for image in "${images[@]}"
    do
        python tools/model_steering.py \
            -t "What is this place called?" \
            --sae-path "lmms-lab/llama3-llava-next-8b-hf-sae-131k" \
            -k 5 -f $feature_idx \
            -i /workspace/test_imgs/$image
    done
done

# for feature_idx in "${random_feature_idxs[@]}"
# do
#     for image in "${images[@]}"
#     do
#         python tools/model_steering.py \
#             -t "What is this place called?" \
#             --sae-path "lmms-lab/llama3-llava-next-8b-hf-sae-131k" \
#             -k 50 -f $feature_idx \
#             -i /workspace/test_imgs/$image
#     done
# done

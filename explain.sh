
LLaVA_VERSION="llava-hf/llama3-llava-next-8b-hf"
DATASET_VERSION="nlp-waseda/KnowRecall"
SAE_PATH="lmms-lab/llama3-llava-next-8b-hf-sae-131k"

python -m sae_auto_interp.launch.explain.explain_images \
    --model $LLaVA_VERSION \
    --dataset $DATASET_VERSION \
    --example_ctx_len 64 \
    --n_splits 128 \
    --sae_path $SAE_PATH \
    --split "en" \
    --save_dir ./sae_cache/llava_llama_3_sae_la_1p6_131k_knowrecall_en \
    --width 131072 \
    --explanation_dir  ./explanation_dir/llava_llama_3_sae_la_1p6_131k_knowrecall_en \
    --filters_path /workspace/multimodal-sae/filter.json \
    --max_examples 5
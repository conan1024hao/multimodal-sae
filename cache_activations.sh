
LLaVA_VERSION="llava-hf/llama3-llava-next-8b-hf"
DATASET_VERSION="nlp-waseda/KnowRecall"
SAE_PATH="lmms-lab/llama3-llava-next-8b-hf-sae-131k"

# ctx_len has no meaning when caching images, I just keep the same format as caching text
torchrun --nproc_per_node=1 \
    -m sae_auto_interp.launch.cache.cache_image \
    $LLaVA_VERSION \
    $DATASET_VERSION \
    --split "en" \
    --save_dir ./sae_cache/llava_llama_3_sae_la_1p6_131k_knowrecall_en_with_text_prompt \
    --n_splits 10 \
    --sae_path $SAE_PATH \
    --ctx_len 64 \
    --batch_size 1 \
    --text_prompt "What's the name of this place?"

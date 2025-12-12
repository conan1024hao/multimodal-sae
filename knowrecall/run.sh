#!/bin/bash
source /opt/miniforge3/etc/profile.d/conda.sh
conda activate eval_venv

export HF_TOKEN="xxx"

# KnowRecall
## inference command
python3 -m accelerate.commands.launch \
    --num_processes=1 \
    -m lmms_eval \
    --model llava \
    --model_args "pretrained=lmms-lab/llama3-llava-next-8b,conv_template=llava_llama_3" \
    --tasks knowrecall_en \
    --batch_size 1 \
    --log_samples \
    --output_path ./logs/knowrecall/llama3-llava-next-8b

# ## evaluate command
# python lmms-eval/tasks/knowrecall/evaluate.py --log_dir ./logs/knowrecall/llama3-llava-next-8b-hf/LOG_DIR
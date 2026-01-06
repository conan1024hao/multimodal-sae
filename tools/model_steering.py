import argparse

import torch
import transformers
from PIL import Image
from transformers import AutoTokenizer

from sae_auto_interp.sae import Sae
import os
import csv
from sae_auto_interp.utils import (
    get_llava_image_pos,
    load_single_sae,
    maybe_load_llava_model,
)

transformers.logging.set_verbosity_error()


def parse_argument():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default="llava-hf/llama3-llava-next-8b-hf",
        help="The model name of your trained model",
    )
    parser.add_argument(
        "--image-path", "-i", type=str, help="The path to your image", default=None
    )
    parser.add_argument(
        "--text", "-t", type=str, help="The text you want to ask the model"
    )
    parser.add_argument(
        "--sae-path", type=str, help="The path to your sae, can be hub or local"
    )
    parser.add_argument(
        "--module-name",
        type=str,
        default="model.layers.24",
        help="The module name of your sae",
    )
    parser.add_argument(
        "--clamp-value", "-k", type=float, default=10, help="The clamping value"
    )
    parser.add_argument(
        "--feature-idx",
        "-f",
        type=int,
        nargs="+",
        help="The idx(es) of the feature(s) that you want to clamp",
    )
    parser.add_argument(
        "--pure-text",
        action="store_true",
        help="Whether to use pure text as input, no chat template",
    )
    return parser.parse_args()


def clamp_features_max(
    sae: Sae, features: list[int], hooked_module: torch.nn.Module, k: float = 10
):
    print("Steering feature", features, "with clamp value", k)
    
    def hook(module: torch.nn.Module, _, outputs):
        # Maybe unpack tuple outputs
        if isinstance(outputs, tuple):
            unpack_outputs = list(outputs)
        else:
            unpack_outputs = list(outputs)
        hidden_states = unpack_outputs[0]
        latents = sae.pre_acts(hidden_states)
        # Logic: "Only clamp the feature for the first forward (Prefill)"
        # We check hidden_states.shape[1] because latents might be flattened
        seq_len = hidden_states.shape[1]
        if seq_len > 1:
            for feature in features:
                if latents.dim() == 2:
                    # Case: Flattened [Batch*Seq, Features]
                    latents[:, feature] = k
                elif latents.dim() == 3:
                    # Case: Preserved [Batch, Seq, Features]
                    latents[:, :, feature] = k
        # Get top 5 activated features for the last token
        if seq_len > 1:
            last_token_latents = latents[:, -1, :] if latents.dim() == 3 else latents[-1, :]
        else:
            last_token_latents = latents[0, :] if latents.dim() == 2 else latents[0, 0, :]
        top_values, top_indices = torch.topk(last_token_latents.abs(), k=256)
        if not os.path.exists("activations.csv"):
            with open("activations.csv", "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["feature_idx", "activation_value"])
                for idx, val in zip(top_indices.tolist(), top_values.tolist()):
                    writer.writerow([idx, val])

        top_acts, top_indices = sae.select_topk(latents)
        sae_out = sae.decode(top_acts, top_indices)
        # Reshape back to [Batch, Seq, Hidden]
        if sae_out.shape != hidden_states.shape:
            try:
                sae_out = sae_out.view(hidden_states.shape)
            except RuntimeError as e:
                print(f"DEBUG: Shape Mismatch! Original: {hidden_states.shape}, SAE Output: {sae_out.shape}")
                raise e
        if sae_out.dim() == 2:
             sae_out = sae_out.unsqueeze(0) # [Seq, Hidden] -> [1, Seq, Hidden]
        unpack_outputs[0] = sae_out.to(hidden_states.dtype)
        if isinstance(outputs, tuple):
            outputs = tuple(unpack_outputs)
        else:
            outputs = unpack_outputs[0]
        return outputs

    handles = [hooked_module.register_forward_hook(hook)]

    return handles


if __name__ == "__main__":
    args = parse_argument()
    feature_idxs: list[int] = args.feature_idx
    sae = load_single_sae(args.sae_path, args.module_name)
    model, processor = maybe_load_llava_model(
        args.model, rank=0, dtype=torch.float16, hf_token=None
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    image = Image.open(args.image_path) if args.image_path is not None else None
    text: str = args.text
    hooked_module = model.language_model.get_submodule(args.module_name.replace("model.", ""))

    if not args.pure_text:
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text},
                ],
            },
        ]
        if image is not None:
            conversation[0]["content"].append(
                {"type": "image"},
            )

        prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    if args.pure_text:
        prompt = text
        if image is not None:
            prompt = "<image>\n" + prompt

    inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device)
    # image_tokens = tokenizer.convert_tokens_to_ids("<image>")
    # prev, after = get_llava_image_pos(inputs["input_ids"][0].tolist(), image_tokens)
    # processor.patch_size = 14
    # image_embed_size = processor._get_number_of_features(image.size[0], image.size[1], 336, 336)
    # after = prev + image_embed_size
    print(" ===========  Original ===========")
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=512)
    cont = output[:, inputs["input_ids"].shape[-1] :]
    print(processor.batch_decode(cont, skip_special_tokens=True)[0])

    print(" ===========  Steering ===========")
    handles = clamp_features_max(sae, feature_idxs, hooked_module, k=args.clamp_value)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=512)
    cont = output[:, inputs["input_ids"].shape[-1] :]
    print(processor.batch_decode(cont, skip_special_tokens=True)[0])

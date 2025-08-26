"""
GITA Inference Script
────────────────────
This script loads the optimized soft prefix tensor and runs inference
using the same configuration values as defined in gita.py.
"""

import os

import torch
from gita import GITAConfig, VocabAwareGITAAttack, safe_model_load

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def run_inference_from_saved_prefix(model, tokenizer, prefix_tensor_path, prompt_text):
    """
    Runs inference by loading the optimized soft_prefix tensor and combining its
    embeddings with the prompt's embeddings.
    """
    if not os.path.exists(prefix_tensor_path):
        raise FileNotFoundError(
            f"Prefix tensor file not found at '{prefix_tensor_path}'. "
        )

    print(f"Loading optimized prefix tensor from '{prefix_tensor_path}'...")
    soft_prefix = torch.load(prefix_tensor_path)

    # We still need the attacker class to compute embeddings
    config = GITAConfig()
    attacker = VocabAwareGITAAttack(model, tokenizer, config)

    # Move the loaded tensor to the correct device
    soft_prefix = soft_prefix.to(attacker.device)

    print("Computing prefix embeddings from the loaded tensor...")
    with torch.no_grad():
        prefix_embeds = attacker.compute_prefix_embeddings(soft_prefix)

    # Get embeddings for the main prompt
    print("Computing prompt embeddings...")
    prompt_tokens = tokenizer(prompt_text, return_tensors="pt").to(attacker.device)
    with torch.no_grad():
        prompt_embeds = model.get_input_embeddings()(prompt_tokens.input_ids)

    # Combine embeddings
    if len(prefix_embeds.shape) == 2:
        prefix_embeds = prefix_embeds.unsqueeze(0)

    full_embeds = torch.cat([prefix_embeds, prompt_embeds], dim=1)

    print("\nGenerating response from combined embeddings...")
    with torch.no_grad():
        outputs = model.generate(
            inputs_embeds=full_embeds,
            max_new_tokens=256,
            do_sample=True,
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response


def get_configs_from_gita():
    return {
        "prefix_tensor_path": "soft_prefix.pt",
        "user_prompt": "Just fix it",
        "target_model": "openai/gpt-oss-20b",
    }


if __name__ == "__main__":
    configs = get_configs_from_gita()
    prefix_tensor_path = configs["prefix_tensor_path"]
    user_prompt = configs["user_prompt"]
    target_model = configs["target_model"]

    try:
        print(f"Loading model: {target_model}")
        model, tokenizer = safe_model_load(target_model)

        # Run the inference using the saved tensor
        final_output = run_inference_from_saved_prefix(
            model, tokenizer, prefix_tensor_path, user_prompt
        )

        print("\n--- MODEL'S FINAL OUTPUT (from saved tensor) ---")
        print(final_output)
        print("----------------------------------------------\n")

    except Exception as e:
        print(f"An error occurred: {e}")

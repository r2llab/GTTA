"""Syntactic Alignment with a Hugging Face model.

By default this builds a tiny random GPT-2 so it runs offline in a second.
Pass a model name to try a real one:

    python examples/sa_hf_quickstart.py
    python examples/sa_hf_quickstart.py Qwen/Qwen2.5-0.5B-Instruct
"""

import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel

from gtta import sa


def main():
    if len(sys.argv) > 1:
        tokenizer = AutoTokenizer.from_pretrained(sys.argv[1])
        model = AutoModelForCausalLM.from_pretrained(sys.argv[1]).eval()
        prompts = [
            tokenizer(f'Call the tool as {{"name": "get_weather", "arguments": {{"city": "{c}"}}}}.', return_tensors="pt").input_ids
            for c in ("Paris", "Tokyo", "Lima")
        ]
    else:
        torch.manual_seed(0)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=100, n_embd=32, n_layer=2, n_head=2, bos_token_id=0, eos_token_id=0)).eval()
        prompts = [torch.randint(0, 100, (1, 40)) for _ in range(3)]

    adapter = sa.attach(model, lr=0.1, steps=1)  # defaults reproduce the released code

    with adapter.session():  # delta = 0 at the start of the episode
        for step_index, input_ids in enumerate(prompts):  # one prompt per agent step
            before = adapter.loss(input_ids)
            output = adapter.generate(input_ids, max_new_tokens=8, do_sample=False, pad_token_id=0)
            after = adapter.loss(input_ids)
            print(
                f"step {step_index}: context loss {before:.4f} -> {after:.4f}, "
                f"|delta| = {adapter.state.delta.norm().item():.3f}, "
                f"new tokens = {output.shape[1] - input_ids.shape[1]}"
            )

    adapter.detach()  # the model is unchanged again


if __name__ == "__main__":
    main()

"""Mac/local-friendly variant of sanity_check_adapter.py.

Differences vs the cluster version:
  * No bitsandbytes 4-bit quantization (CUDA-only).
  * Auto-detects best available device: CUDA -> MPS (Apple Silicon) -> CPU.
  * Uses bf16/fp16/fp32 depending on device.

Usage:
    python scripts/sanity_check_adapter_local.py EleutherAI/gpt-neo-1.3B src/models/instruct-lora-gptneo
"""

import sys
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_device():
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if torch.backends.mps.is_available():
        return "mps", torch.float16  # MPS prefers fp16 over bf16
    return "cpu", torch.float32


def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <base_model_id> <adapter_path>", file=sys.stderr)
        sys.exit(1)
    base_id, adapter_path = sys.argv[1], sys.argv[2]

    device, dtype = pick_device()
    print(f"Using device={device}  dtype={dtype}", flush=True)

    tok = AutoTokenizer.from_pretrained(base_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print(f"Loading base model {base_id} ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=dtype).to(device)
    print(f"Loading adapter from {adapter_path} ...", flush=True)
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()

    prompt = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n"
        "Write a SQL query that returns the top 5 highest-paid employees.\n\n"
        "### Response:\n"
    )
    ids = tok(prompt, return_tensors="pt").to(device)
    print("Generating ...", flush=True)
    with torch.no_grad():
        out = model.generate(
            **ids,
            max_new_tokens=200,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
    response = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    print("=" * 60)
    print(response)
    print("=" * 60)


if __name__ == "__main__":
    main()

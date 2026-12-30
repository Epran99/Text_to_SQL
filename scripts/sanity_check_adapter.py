"""Quick sanity check: load a Stage 1 instruction-tuned adapter and generate
from a simple prompt. Pass model id and adapter path as CLI args."""
import sys
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

base_id = sys.argv[1]            # e.g. facebook/opt-1.3b
adapter_path = sys.argv[2]       # e.g. src/models/instruct-lora-opt

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained(base_id)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
base = AutoModelForCausalLM.from_pretrained(base_id, quantization_config=bnb,
                                            device_map="auto")
model = PeftModel.from_pretrained(base, adapter_path)
model.eval()

prompt = ("Below is an instruction that describes a task. "
          "Write a response that appropriately completes the request.\n\n"
          "### Instruction:\n"
          "Write a SQL query that returns the top 5 highest-paid employees.\n\n"
          "### Response:\n")
ids = tok(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(**ids, max_new_tokens=200, do_sample=False,
                         pad_token_id=tok.pad_token_id)
print("=" * 60)
print(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
print("=" * 60)

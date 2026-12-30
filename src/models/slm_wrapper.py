"""
SLM Wrapper — loads and runs Small Language Models via HuggingFace Transformers.
"""

from __future__ import annotations

import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from loguru import logger

from .base import BaseModel


class SLMWrapper(BaseModel):
    """Wrapper for Small Language Models (Phi, Gemma, Qwen, Mistral, etc.)."""

    def __init__(
        self,
        model_name: str,
        quantization: str | None = None,
        device: str = "auto",
        dtype: str = "float16",
        max_new_tokens: int = 512,
        lora_path: str | None = None,
        **kwargs,
    ):
        super().__init__(model_name, **kwargs)
        self.quantization = quantization
        self.device = device
        self.dtype_str = dtype
        self.max_new_tokens = max_new_tokens
        self.lora_path = lora_path
        self.model = None
        self.tokenizer = None

    def load(self) -> None:
        """Load model and tokenizer from HuggingFace."""
        logger.info(f"Loading model: {self.model_name}")
        hf_token = os.getenv("HUGGINGFACE_HUB_TOKEN") or os.getenv("HF_TOKEN")

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=False,
            token=hf_token,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.truncation_side = "left"

        # Quantization config
        quant_config = None
        if self.quantization == "4bit":
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        elif self.quantization == "8bit":
            quant_config = BitsAndBytesConfig(load_in_8bit=True)

        # Dtype
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(self.dtype_str, torch.float16)

        # Model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=quant_config,
            device_map=self.device,
            torch_dtype=torch_dtype,
            trust_remote_code=False,
            token=hf_token,
        )
        
        if self.lora_path:
            logger.info(f"Loading LoRA adapter from {self.lora_path}")
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, self.lora_path)

        self.model.eval()

        param_count = sum(p.numel() for p in self.model.parameters())
        logger.info(
            f"Model loaded: {self.model_name} "
            f"({param_count / 1e9:.2f}B parameters)"
        )

    def generate_sql(self, prompt: str, **kwargs) -> str:
        """Generate SQL from a single prompt."""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        max_new_tokens = kwargs.get("max_new_tokens", self.max_new_tokens)
        temperature = kwargs.get("temperature", 0.0)

        # Respect model's max context length — truncate input to leave room for generation
        max_model_len = getattr(self.tokenizer, "model_max_length", 2048)
        if max_model_len is None:
            max_model_len = 2048
        elif max_model_len > 100_000:
            max_model_len = 8192  # Safe limit for LLaMa/Mistral if they report 100k+
        max_input_len = max_model_len - max_new_tokens
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=max_input_len,
        ).to(self.model.device)

        # Catch Llama 3 and Mistral end tokens to stop generation early and save time!
        terminators = [self.tokenizer.eos_token_id]
        if isinstance(terminators[0], list):
            terminators = terminators[0]
            
        for special_token in ["<|eot_id|>", "<|im_end|>"]:
            if special_token in self.tokenizer.get_vocab():
                terminators.append(self.tokenizer.vocab[special_token])

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "max_length": None,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": terminators,
        }

        if temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
        else:
            gen_kwargs["do_sample"] = False

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        # Decode only the generated tokens (exclude input)
        generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        sql = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        return self._postprocess_sql(sql)

    def generate_batch(self, prompts: list[str], batch_size: int = 8, **kwargs) -> list[str]:
        """Generate SQL for a batch of prompts efficiently."""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        if len(prompts) == 1:
            return [self.generate_sql(prompts[0], **kwargs)]

        max_new_tokens = kwargs.get("max_new_tokens", self.max_new_tokens)
        temperature = kwargs.get("temperature", 0.0)

        max_model_len = getattr(self.tokenizer, "model_max_length", 2048)
        if max_model_len is None:
            max_model_len = 2048
        elif max_model_len > 100_000:
            max_model_len = 8192
        max_input_len = max_model_len - max_new_tokens

        self.tokenizer.padding_side = "left"

        terminators = [self.tokenizer.eos_token_id]
        if isinstance(terminators[0], list):
            terminators = terminators[0]
            
        for special_token in ["<|eot_id|>", "<|im_end|>"]:
            if special_token in self.tokenizer.get_vocab():
                terminators.append(self.tokenizer.vocab[special_token])

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "max_length": None,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": terminators,
        }

        if temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
        else:
            gen_kwargs["do_sample"] = False

        all_results = []
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i : i + batch_size]
            
            inputs = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_len,
            ).to(self.model.device)

            with torch.no_grad():
                output_ids = self.model.generate(**inputs, **gen_kwargs)

            input_lengths = inputs["input_ids"].shape[1]
            for j, out_id in enumerate(output_ids):
                # Subtract number of input tokens for each generation
                generated_ids = out_id[input_lengths:]
                sql = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                all_results.append(self._postprocess_sql(sql))

        return all_results

    @staticmethod
    def _postprocess_sql(raw_sql: str) -> str:
        """Clean up generated SQL."""
        import re
        sql = raw_sql.strip()

        # SynSQL / CoT-style output: "<think>reasoning</think><answer>SQL</answer>".
        # Isolate the SQL from the <answer> tags FIRST, before any other
        # splitting -- the <think> block often contains words like "Question:"
        # or "Schema:" that would otherwise trip the stop-sequence truncation.
        ans = re.search(r"<answer>\s*(.*?)\s*</answer>", sql, re.IGNORECASE | re.DOTALL)
        if ans:
            sql = ans.group(1).strip()
        elif "<think>" in sql.lower() or "<answer>" in sql.lower():
            # Generation truncated before a closing </answer>: drop any complete
            # <think>...</think> block, then take whatever follows an open <answer>.
            sql = re.sub(r"<think>.*?</think>", "", sql, flags=re.IGNORECASE | re.DOTALL)
            open_ans = re.search(r"<answer>\s*(.*)", sql, re.IGNORECASE | re.DOTALL)
            if open_ans:
                sql = open_ans.group(1)
            sql = sql.strip()

        # Truncate common hallucinated few-shot prompt continuation markers
        for stop_seq in ["\n---", "\nSchema:", "\nQuestion:", "\nSQL:"]:
            if stop_seq in sql:
                sql = sql.split(stop_seq)[0]

        sql = sql.strip()

        # Extract from markdown code blocks if present
        match = re.search(r"```(?:sql)?(.*?)```", sql, re.IGNORECASE | re.DOTALL)
        if match:
            sql = match.group(1).strip()
        else:
            # Fallback if there is a start but no end
            match = re.search(r"```(?:sql)?(.*)", sql, re.IGNORECASE | re.DOTALL)
            if match:
                sql = match.group(1).strip()
            else:
                # Remove any markdown code block start or end just in case
                if sql.startswith("```sql"):
                    sql = sql[6:]
                elif sql.startswith("```"):
                    sql = sql[3:]
                if "```" in sql:
                    sql = sql.split("```")[0]

        sql = sql.strip()

        # Take only the first SQL statement
        if ";" in sql:
            sql = sql.split(";")[0] + ";"
        elif not sql.endswith(";"):
            sql += ";"

        return sql

    def get_model_info(self) -> dict:
        info = super().get_model_info()
        info.update({
            "quantization": self.quantization,
            "device": self.device,
            "dtype": self.dtype_str,
            "max_new_tokens": self.max_new_tokens,
        })
        if self.model is not None:
            info["param_count"] = sum(p.numel() for p in self.model.parameters())
        return info

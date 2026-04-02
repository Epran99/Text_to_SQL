"""
SLM Wrapper — loads and runs Small Language Models via HuggingFace Transformers.
"""

from __future__ import annotations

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
        **kwargs,
    ):
        super().__init__(model_name, **kwargs)
        self.quantization = quantization
        self.device = device
        self.dtype_str = dtype
        self.max_new_tokens = max_new_tokens
        self.model = None
        self.tokenizer = None

    def load(self) -> None:
        """Load model and tokenizer from HuggingFace."""
        logger.info(f"Loading model: {self.model_name}")

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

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
            trust_remote_code=True,
        )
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

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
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

    def generate_batch(self, prompts: list[str], **kwargs) -> list[str]:
        """Generate SQL for a batch of prompts."""
        # For SLMs, we typically process one at a time to avoid OOM
        results = []
        for prompt in prompts:
            sql = self.generate_sql(prompt, **kwargs)
            results.append(sql)
        return results

    @staticmethod
    def _postprocess_sql(raw_sql: str) -> str:
        """Clean up generated SQL."""
        sql = raw_sql.strip()

        # Remove markdown code blocks if present
        if sql.startswith("```sql"):
            sql = sql[6:]
        elif sql.startswith("```"):
            sql = sql[3:]
        if sql.endswith("```"):
            sql = sql[:-3]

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

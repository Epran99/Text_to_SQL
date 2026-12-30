"""
LoRA Fine-tuning script for Text-to-SQL on the BIRD dataset.
"""

import argparse
import os
import torch
from pathlib import Path
from loguru import logger
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--dataset_path", type=str, default="data/raw/bird/train.json")
    parser.add_argument("--output_dir", type=str, default="models/adapters/llama-3-bird-lora")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    return parser.parse_args()

def format_instruction(example):
    question = example.get('question', '')
    schema = example.get('evidence', '')
    db_id = example.get('db_id', '')
    query = example.get('SQL', example.get('query', ''))
    
    prompt = f"You are a SQL expert. Given the database '{db_id}' and evidence/schema:\n{schema}\n\nWrite a SQL query to answer this question: {question}\n\nSQL:\n"
    return {"text": prompt + query}

def main():
    args = parse_args()
    logger.info(f"Starting LoRA fine-tuning for {args.model_id} on BIRD dataset")
    
    logger.info(f"Loading dataset from {args.dataset_path}")
    dataset = load_dataset('json', data_files=args.dataset_path, split='train')
    dataset = dataset.map(format_instruction)
    
    logger.info("Initializing 4-bit quantized model")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto"
    )
    
    model = prepare_model_for_kbit_training(model)
    
    logger.info("Setting up LoRA configuration")
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear", # This dynamically matches modules for Pythia, Llama, Gemma, etc.
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    training_args = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=10,
        num_train_epochs=args.epochs,
        save_strategy="epoch",
        fp16=False,
        bf16=True,
        optim="paged_adamw_8bit",
        report_to="none",
        dataset_text_field="text",
        max_length=2048
    )
    
    logger.info("Initializing SFTTrainer")
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        peft_config=peft_config,
        processing_class=tokenizer
    )
    
    logger.info("Starting training loop...")
    trainer.train()
    
    logger.info(f"Saving fine-tuned adapter to {args.output_dir}")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    logger.info("Fine-tuning complete!")

if __name__ == "__main__":
    main()

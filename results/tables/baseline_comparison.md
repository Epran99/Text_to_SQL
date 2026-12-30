# Baseline Execution Accuracy Comparison

Filter: only runs with `num_examples >= 100`.

## BIRD

| Model | Size (B) | Type | Strategy | n | EX | EM | VR | avg t (s) |
|---|---:|---|---|---:|---:|---:|---:|---:|
| llama-3.1-8b | 8.0 | instruct | lora_zero_shot | 1534 | 0.1845 | 0.0593 | 1.0000 | 1.57 |
| phi-3-3.8b | 3.8 | instruct | lora_zero_shot | 1534 | 0.1428 | 0.0489 | 1.0000 | 1.67 |
| gemma-2b | 2.0 | instruct | lora_zero_shot | 1534 | 0.0319 | 0.0072 | 1.0000 | 1.41 |
| tinyllama-1.1b | 1.1 | instruct | lora_zero_shot | 1534 | 0.0130 | 0.0026 | 1.0000 | 2.70 |
| pythia-2.8b | 2.8 | base | lora_zero_shot | 1534 | 0.0059 | 0.0000 | 1.0000 | 4.07 |
| phi-1.5 | 1.5 | base | lora_zero_shot | 1534 | 0.0020 | 0.0007 | 0.9993 | 3.42 |
| gpt-neo-1.3b | 1.3 | base | lora_zero_shot | 1534 | 0.0000 | 0.0000 | 0.9993 | 5.05 |

## SPIDER

| Model | Size (B) | Type | Strategy | n | EX | EM | VR | avg t (s) |
|---|---:|---|---|---:|---:|---:|---:|---:|
| gemma-2b | 2.0 | instruct | few_shot | 1034 | 0.2795 | 0.1673 | 1.0000 | 1.12 |
| phi-3-3.8b | 3.8 | instruct | few_shot | 1034 | 0.0909 | 0.0116 | 1.0000 | 18.15 |
| tinyllama-1.1b | 1.1 | instruct | few_shot | 1034 | 0.0687 | 0.0377 | 1.0000 | 8.50 |
| phi-1.5 | 1.5 | base | few_shot | 1034 | 0.0010 | 0.0010 | 1.0000 | 8.14 |
| gpt-neo-1.3b | 1.3 | base | few_shot | 1034 | 0.0000 | 0.0000 | 1.0000 | 10.60 |
| pythia-2.8b | 2.8 | base | few_shot | 1034 | 0.0000 | 0.0000 | 1.0000 | 14.81 |
| llama-3.1-8b | 8.0 | llm | zero_shot | 1034 | 0.3559 | 0.0870 | 0.9990 | 32.85 |
| tinyllama-1.1b | 1.1 | instruct | zero_shot | 1034 | 0.1973 | 0.0774 | 1.0000 | 4.70 |

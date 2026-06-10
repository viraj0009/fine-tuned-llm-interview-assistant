import os

os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"

import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
import json

REPO_ID = "viraj-ai/ai-interview-assistant"

CACHE_DIR = Path("E:/hf_cache")
MODEL_DIR = Path("E:/temp_results")

os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["TRANSFORMERS_CACHE"] = str(CACHE_DIR)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "dataset" / "fine_tuning_dataset.json"

dataset = load_dataset("json", data_files=str(DATASET_PATH))

model_name = "distilbert/distilgpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir = str(CACHE_DIR))
model = AutoModelForCausalLM.from_pretrained(model_name,
                                             torch_dtype=torch.float32,
                                             device_map={"":"cpu"},
                                             cache_dir = str(CACHE_DIR)
                                             )

peft_config = LoraConfig(
    r=8,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()
tokenizer.pad_token = tokenizer.eos_token

def format_data(example):
    return {
        "text": f"### Question: {example['instruction']}\n### Answer: {example['output']}{tokenizer.eos_token}"
    }

dataset = dataset.map(format_data)

def tokenize(example):
    tokens = tokenizer(example["text"], truncation=True, padding="max_length", max_length=128)
    tokens["labels"] = [
        token_id if token_id != tokenizer.pad_token_id else -100
        for token_id in tokens["input_ids"]
    ]
    return tokens

dataset = dataset.map(tokenize, batched=True)

training_args = TrainingArguments(
    output_dir=str(MODEL_DIR),
    per_device_train_batch_size=1,
    num_train_epochs=5,
    learning_rate=5e-5,
    weight_decay=0.01,
    logging_steps=10,  
    use_cpu=True, 
    save_strategy="no",
    push_to_hub=True,
    hub_model_id=REPO_ID
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"]
)

print("Starting training loop...")
trainer.train()

loss_history = trainer.state.log_history

metrics_path = MODEL_DIR / "training_matrics.json"

with open(metrics_path, "w") as f:

    json.dump(loss_history, f, indent=4)

print(f"Training metrics successfully saved to {metrics_path}")


model.save_pretrained(str(MODEL_DIR))


model.push_to_hub(REPO_ID, commit_message="Fine-tuned LLM with LoRA adapters")

tokenizer.push_to_hub(REPO_ID)
print("Success!")
import os
import json
import torch

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from datasets import load_dataset
from peft import LoraConfig, get_peft_model

os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"

REPO_ID = "viraj-ai/ai-interview-assistant"

CACHE_DIR = Path("E:/hf_cache")
MODEL_DIR = Path("E:/temp_results")

os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["TRANSFORMERS_CACHE"] = str(CACHE_DIR)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "dataset" / "fine_tuning_dataset.json"

MODEL_NAME = "distilbert/distilgpt2"

dataset = load_dataset(
    "json",
    data_files=str(DATASET_PATH)
)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    cache_dir=str(CACHE_DIR)
)

tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32,
    device_map={"": "cpu"},
    cache_dir=str(CACHE_DIR)
)

peft_config = LoraConfig(
    r=8,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["c_attn"]
)

model = get_peft_model(model, peft_config)

model.print_trainable_parameters()


def format_data(example):
    return {
        "text": (
            f"### Question: {example['instruction']}\n"
            f"### Answer: {example['output']}"
            f"{tokenizer.eos_token}"
        )
    }


dataset = dataset.map(format_data)


def tokenize(example):
    tokens = tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )

    labels = tokens["input_ids"].copy()

    question_tokens = tokenizer(
        f"### Question: {example['instruction']}\n### Answer:",
        truncation=True,
        max_length=128
    )

    question_length = len(question_tokens["input_ids"])

    labels[:question_length] = [-100] * question_length

    labels = [
        token_id if token_id != tokenizer.pad_token_id else -100
        for token_id in labels
    ]

    tokens["labels"] = labels

    return tokens


dataset = dataset.map(
    tokenize,
    remove_columns=dataset["train"].column_names
)

training_args = TrainingArguments(
    output_dir=str(MODEL_DIR),
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_train_epochs=10,
    learning_rate=2e-4,
    weight_decay=0.01,
    logging_steps=5,
    use_cpu=True,
    save_strategy="no",
    report_to="none",
    push_to_hub=True,
    hub_model_id=REPO_ID
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"]
)

print("Starting training...")

trainer.train()

loss_history = trainer.state.log_history

metrics_path = MODEL_DIR / "training_metrics.json"

with open(metrics_path, "w") as f:
    json.dump(loss_history, f, indent=4)

model.save_pretrained(str(MODEL_DIR))
tokenizer.save_pretrained(str(MODEL_DIR))

model.push_to_hub(
    REPO_ID,
    commit_message="Fine-tuned DistilGPT2 with LoRA"
)

tokenizer.push_to_hub(REPO_ID)

print("Training completed successfully!")
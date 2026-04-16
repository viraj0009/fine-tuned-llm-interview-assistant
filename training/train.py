import os
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "dataset" / "fine_tuning_dataset.json"
MODEL_DIR = Path("D:/model")
CACHE_DIR = Path("D:/hf_cache")

os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["TRANSFORMERS_CACHE"] = str(CACHE_DIR)

dataset = load_dataset("json", data_files=str(DATASET_PATH))

model_name = "distilgpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=str(CACHE_DIR))
model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=str(CACHE_DIR))
tokenizer.pad_token = tokenizer.eos_token

def format_data(example):
    return {
        "text": f"### Question: {example['instruction']}\n### Answer: {example['output']}"
    }

dataset = dataset.map(format_data)

def tokenize(example):
    tokens = tokenizer(example["text"], truncation=True, padding="max_length", max_length=128)
    tokens["labels"] = [
        token_id if token_id != tokenizer.pad_token_id else -100
        for token_id in tokens["input_ids"]
    ]
    return tokens

dataset = dataset.map(tokenize)

training_args = TrainingArguments(
    output_dir=str(MODEL_DIR),
    per_device_train_batch_size=1,
    num_train_epochs=5,
    learning_rate=5e-5,
    weight_decay=0.01,
    logging_steps=10,
    save_strategy="no"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"]
)

trainer.train()

model.save_pretrained(str(MODEL_DIR))
tokenizer.save_pretrained(str(MODEL_DIR))
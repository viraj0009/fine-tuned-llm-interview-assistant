from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base_model_name = "distilbert/distilgpt2"
adapter_name = r"E:\temp_results"

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(base_model_name)
tokenizer.pad_token = tokenizer.eos_token

print("Loading original base model...")

base_model = AutoModelForCausalLM.from_pretrained(base_model_name)

print("Loading Fine-tuned model...")

fine_tuned_model = PeftModel.from_pretrained(
    base_model,
    adapter_name,
    is_trainable=False
)

fine_tuned_model.eval()

prompt = "### Question: What is overfitting?\n### Answer:"

inputs = tokenizer(
    prompt,
    return_tensors="pt"
)

print("\n--- Generate Base Model Answer ---")

base_outputs = base_model.generate(
    **inputs,
    max_new_tokens=80,
    do_sample=False,
    repetition_penalty=1.2,
    no_repeat_ngram_size=3,
    pad_token_id=tokenizer.eos_token_id
)

base_answer = tokenizer.decode(
    base_outputs[0][inputs["input_ids"].shape[1]:],
    skip_special_tokens=True
)

print(base_answer.strip())

print("\n--- Generate Fine-tuned Model Answer ---")

ft_output = fine_tuned_model.generate(
    **inputs,
    max_new_tokens=80,
    do_sample=False,
    repetition_penalty=1.2,
    no_repeat_ngram_size=3,
    pad_token_id=tokenizer.eos_token_id
)

ft_answer = tokenizer.decode(
    ft_output[0][inputs["input_ids"].shape[1]:],
    skip_special_tokens=True
)

print(ft_answer.strip())
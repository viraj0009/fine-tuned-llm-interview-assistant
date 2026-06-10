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
fine_tuned_model = PeftModel.from_pretrained(base_model, adapter_name)

prompt = "### Question: Tell me about yourself. \n###Answer"
inputs = tokenizer(prompt, return_tensors="pt")

print("\n--- Generate Base Model Answer ---")
base_outputs = base_model.generate(**inputs,
                                    max_new_tokens=50, 
                                    do_sample=True,
                                    temperature=0.7,
                                    top_k=50,
                                    no_repeat_ngram_size=2,
                                    pad_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(base_outputs[0], skip_special_tokens=True))

print("\n--- Generating Fine-Tuned Model Answer ---")
ft_output = fine_tuned_model.generate(**inputs, 
                                      max_new_tokens=50,
                                      do_sample=True,
                                      temperature=0.7,
                                      top_k=50,
                                      no_repeat_ngram_size=2,
                                      pad_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(ft_output[0], skip_special_tokens=True))
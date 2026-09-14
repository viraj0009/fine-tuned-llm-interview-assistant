import gradio as gr
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL_ID = "distilbert/distilgpt2"
ADAPTER_ID = "viraj-ai/ai-interview-assistant"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID)

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_ID
)

model.eval()


def is_relevant(question):
    keywords = [
        "machine learning",
        "deep learning",
        "ai",
        "artificial intelligence",
        "neural network",
        "nlp",
        "model",
        "training",
        "overfitting",
        "underfitting",
        "classification",
        "regression",
        "transformer",
        "llm",
        "fine-tuning",
        "lora",
        "rag"
    ]

    question = question.lower()

    return any(keyword in question for keyword in keywords)


def generate_answer(question):
    if not question.strip():
        return "Please enter valid question."

    if not is_relevant(question):
        return "Warning: This question is not related to AI/ML."

    prompt = f"### Question: {question}\n### Answer:"

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=80,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    answer = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()

    return answer if answer else "No answer generated."


demo = gr.Interface(
    fn=generate_answer,
    inputs=gr.Textbox(
        lines=2,
        placeholder="Ask your question here...",
        label="Interview Question"
    ),
    outputs=gr.Textbox(
        label="AI Assistant Answer"
    ),
    title="AI Interview Assistant",
    description="Ask machine learning or deep learning interview questions to get fine-tuned insights."
)


if __name__ == "__main__":
    demo.launch()
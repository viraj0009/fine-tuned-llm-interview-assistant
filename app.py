import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "viraj-ai/ai-interview-assistant"

def is_relevant(question):
    keywords = [
        "machine learning", "deep learning", "ai",
        "neural network", "nlp", "model", "training",
        "overfitting", "underfitting"
    ]
    
    question = question.lower()
    return any(keyword in question for keyword in keywords)

print("Loading model from Hugging Face...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
except Exception as error:
    print(f"Error loading model: {error}")
    raise error

def generate_answer(question):
    if not question.strip():
        return "Please enter valid question."
    
    if not is_relevant(question):
        return "Warning: This question not related to AI/ML."
    
    prompt = f"### Question: {question}\n###Answer:"
    inputs = tokenizer(prompt, return_tensors="pt")
    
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

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = generated_text.replace(prompt, "", 1).strip()

    return answer if answer else "No answer generated."

demo = gr.Interface(
    fn=generate_answer,
    inputs=gr.Textbox(lines=2, placeholder="Ask your question here...", label="Interview Question"),
    outputs=gr.Textbox(label="AI Assistant Answer"),
    title="AI Interview Assistant",
    description="Ask machine learning or deep learning interview questions to get fine-tuned insights."
)

if __name__ == "__main__":
    demo.launch()
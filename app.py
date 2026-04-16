import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path

MODEL_DIR = "D:/model"

def is_relevant(question):
    keywords = [
        "machine learning", "deep learning", "ai",
        "neural network", "nlp", "model", "training",
        "overfitting", "underfitting"
    ]
    
    question = question.lower()
    return any(keyword in question for keyword in keywords)

@st.cache_resource
def load_model():
    model_path = Path(MODEL_DIR)
    required_files = [
        "config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ]

    missing_files = [file_name for file_name in required_files if not (model_path / file_name).exists()]
    if missing_files:
        missing_list = ", ".join(missing_files)
        raise FileNotFoundError(
            f"Missing model/tokenizer files in {MODEL_DIR}: {missing_list}. "
            "Run training/train.py again to save the complete model."
        )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, model

try:
    tokenizer, model = load_model()
except Exception as error:
    st.error(f"Could not load the model from `{MODEL_DIR}`.")
    st.info(
        "Make sure `training/train.py` has finished running and saved both the model and tokenizer files."
    )
    st.code(str(error))
    st.stop()

st.title("AI Interview Assistant")

question = st.text_input("Ask your question:")

if st.button("Get Answer"):
    if question:

        if not is_relevant(question):
            st.warning("This question is not related to AI/ML.")
            st.stop()

        prompt = f"### Question: {question}\n### Answer:"
        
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

        st.write(answer if answer else "No answer generated.")
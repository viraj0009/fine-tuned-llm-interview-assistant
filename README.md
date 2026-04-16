# 📄 Fine-Tuned LLM AI Interview Assistant

This project is a **fine-tuned language model system** that allows users to ask AI/ML-related interview questions and get answers using a custom-trained model.

The system uses a pretrained model (**DistilGPT-2**) and fine-tunes it on a small dataset of question-answer pairs.

---

## 🚀 What This Project Does

* Takes an AI/ML-related question as input
* Filters out irrelevant questions
* Uses a fine-tuned LLM to generate answers
* Displays responses through a simple UI (Streamlit)

---

## 🛠 Tech Stack

* Python
* Hugging Face Transformers
* Datasets
* PyTorch
* Streamlit

---

## ▶️ How to Run

**1. Activate environment**

```
.\llm_env\Scripts\Activate.ps1
```

**2. Train the model**

```
python training/train.py
```

**3. Run Streamlit UI**

```
streamlit run app.py
```

---

## 📷 Demo

```
![App Screenshot](screenshot.png)
```

---

## ⚠️ Notes

* The model used (**DistilGPT-2**) is very small, so responses may not be very accurate
* The dataset is limited, which affects learning quality
* The model is not instruction-tuned, so answers may not be clean or well-structured
* This project focuses on understanding the fine-tuning pipeline rather than perfect output
* The trained model is not included in this repository
* Run training/train.py to generate the model locally
* Model is saved to D:/model. Update MODEL_DIR path if needed

---

## 🎯 What I Learned

* How LLM fine-tuning works end-to-end
* How to prepare and format training datasets
* Tokenization and label masking for training
* Using Hugging Face Trainer API
* Deploying models using Streamlit
* Understanding limitations of small models

---

## 📌 Future Improvements

* Use larger models (GPT-2 Medium, LLaMA, etc.)
* Increase dataset size and quality
* Apply instruction tuning techniques
* Use LoRA / PEFT for efficient fine-tuning
* Improve response quality with better prompting

---

## 👨‍💻 About Me

I am transitioning from a mechanical engineering background into AI/ML, focusing on Generative AI and building practical projects like this.
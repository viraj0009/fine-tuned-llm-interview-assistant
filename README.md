# 🚀 AI Interview Assistant (Fine-Tuned LLM with LoRA)

A Generative AI project that fine-tunes DistilGPT-2 using LoRA (Low-Rank Adaptation) to answer AI/ML interview questions.

The project demonstrates the complete LLM fine-tuning workflow including:

- Dataset preparation
- Tokenization
- PEFT/LoRA fine-tuning
- Model evaluation
- Loss tracking & visualization
- Hugging Face Hub integration
- Interactive Gradio application

---

# 📌 Project Overview

This system is designed to answer AI/ML interview questions using a fine-tuned language model.

Instead of performing full model fine-tuning, the project uses Parameter-Efficient Fine-Tuning (PEFT) with LoRA adapters, reducing trainable parameters while maintaining performance.

The trained adapter is pushed to Hugging Face Hub and loaded dynamically inside the application.

---

# 🏗️ System Architecture

User Question
        │
        ▼
 Gradio Interface
        │
        ▼
 Question Validation
        │
        ▼
 Fine-Tuned DistilGPT-2
      (LoRA Adapter)
        │
        ▼
 Generated Answer

---

# 🛠 Tech Stack

### Generative AI & NLP

- Hugging Face Transformers
- PEFT (LoRA)
- DistilGPT-2
- Datasets

### Deep Learning

- PyTorch

### Deployment & UI

- Gradio
- Hugging Face Hub

### Data Processing

- Python
- JSON

### Visualization

- Matplotlib

---

# ✨ Features

✅ LoRA-based Fine-Tuning

✅ Hugging Face Hub Integration

✅ Interactive Gradio UI

✅ Training Loss Tracking

✅ Training Metrics Export

✅ Base Model vs Fine-Tuned Model Evaluation

✅ AI/ML Question Filtering

✅ Reproducible Training Pipeline

---

# 📂 Project Structure

```text
Fine-Tuned LLM Project/
│
├── dataset/
│   └── fine_tuning_dataset.json
│
├── training/
│   └── train.py
│
├── app.py
├── evaluate.py
├── plot_loss.py
├── requirements.txt
├── screenshot.png
└── README.md
```

---

# ⚙️ Installation

### Clone Repository

```bash
git clone <your-repository-link>
cd <repository-name>
```

### Create Virtual Environment

```bash
python -m venv llm_env
```

### Activate Environment

Windows:

```bash
.\llm_env\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🏋️ Fine-Tuning

Run:

```bash
python training/train.py
```

This script:

- Loads DistilGPT-2
- Applies LoRA adapters
- Fine-tunes on custom AI/ML dataset
- Stores training metrics
- Pushes adapters to Hugging Face Hub

---

# 📊 Training Loss Visualization

Generate training loss graph:

```bash
python plot_loss.py
```

This creates:

```text
loss_curve.png
```

which helps monitor model learning behavior during training.

---

# 🧪 Model Evaluation

Run:

```bash
python evaluate.py
```

This compares:

- Original DistilGPT-2
- Fine-Tuned LoRA Model

and displays generated answers for comparison.

---

# ▶️ Run Application

```bash
python app.py
```

The Gradio interface allows users to ask AI/ML interview questions and receive answers from the fine-tuned model.

---

# 📷 Demo

![Application Screenshot](screenshot.png)

---

# 🎯 Learning Outcomes

Through this project I learned:

- LLM fine-tuning workflow
- PEFT / LoRA implementation
- Tokenization strategies
- Hugging Face Trainer API
- Adapter-based model training
- Model evaluation techniques
- Training metric visualization
- Hugging Face Hub deployment
- Building AI applications with Gradio

---

# 🚧 Future Improvements

- Larger instruction-tuned models
- Better dataset quality
- Automated evaluation metrics
- RAG integration
- Quantized deployment
- Multi-turn conversation support
- Cloud deployment on Hugging Face Spaces

---

# 👨‍💻 Author

Mechanical Engineering graduate transitioning into AI/ML and Generative AI through project-based learning.

Focused on:

- Generative AI
- LLM Applications
- NLP
- AI Engineering
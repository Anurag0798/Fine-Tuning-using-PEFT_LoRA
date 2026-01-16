# Fine-Tuning using PEFT (LoRA)

This repository is a practical and theoretical guide to modern large language model (LLM) fine-tuning with a focus on **parameter-efficient fine-tuning (PEFT)**, particularly **LoRA**.

The project walks through:

- Fine-tuning models locally (GPU-based) using LoRA
- Pushing fine-tuned models to the Hugging Face Hub
- Theoretical workflow for fine-tuning with OpenAI
- Fine-tuning any model on Hugging Face (including a conceptual overview of AutoTrain)
- Theory and data preparation for multiple fine-tuning paradigms:
  - SFT (Supervised Fine-Tuning)
  - GT (Generic Trainer / generic supervised pipelines)
  - RT (Reward Trainer)
  - DPO (Direct Preference Optimization)
  - ORPO (Online / Preference-based Optimization)
- Conceptual comparison of **fine-tuning vs RAG (Retrieval Augmented Generation)**

## 1. Project Overview

This project aims to:

- Demonstrate **local PEFT-based fine-tuning** using LoRA.
- Show how to **prepare, train, and export** fine-tuned models or adapters.
- Explain **different fine-tuning strategies** and how to structure data for each.
- Discuss the **trade-offs between fine-tuning and RAG** in real applications.
- Bridge the gap between:
  - Local fine-tuning (Hugging Face + PEFT)
  - Managed fine-tuning (OpenAI, HF AutoTrain)
  - Theoretical understanding of alignment and preference-based training.

## 2. Installation and Setup

### 2.1 Clone the Repository

```bash
git clone https://github.com/Anurag0798/Fine-Tuning-using-PEFT_LoRA.git

cd Fine-Tuning-using-PEFT_LoRA
```

### 2.2 Create and Activate an Environment

Using `conda`:

```bash
conda create -n peft-lora python=3.10 -y

conda activate peft-lora
```

Using `venv`:

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### 2.3 Install Dependencies

```bash
pip install -r requirements.txt
```

Common libraries used:

- `transformers`
- `datasets`
- `peft`
- `accelerate`
- `bitsandbytes`
- `huggingface_hub`
- `openai`
- `jupyter`/`notebook`

## 3. Parameter-Efficient Fine-Tuning (PEFT)

Classic full fine-tuning updates all parameters of a model. This is costly in terms of:

- GPU memory
- Training time
- Checkpoint size

**PEFT** keeps almost all of the weights frozen and adds a small number of **trainable parameters**, typically in the form of adapters.

Key benefits exploited in this project:

- Reduced VRAM usage
- Faster training
- Smaller artifacts (adapters) that are easy to share and reuse
- Ability to fine-tune large models on limited hardware

This repository focuses on:

- **LoRA (Low-Rank Adaptation)**

## 4. Fine-Tuning with OpenAI (Theory)

The project includes a theoretical explanation of fine-tuning using OpenAI’s platform:

- Choose a base model (for example, `gpt-4.1-mini`).
- Prepare data in JSONL with chat-style messages.
- Upload the dataset and create a fine-tuning job via OpenAI API.
- Use the returned fine-tuned model identifier in your applications.

Key focus:

- Convert SFT-style datasets to OpenAI’s expected format.
- How OpenAI fine-tuning compares with local LoRA/QLoRA fine-tuning.
- When you might prefer managed fine-tuning (no infrastructure management) vs local control.

## 5. Fine-Tuning on Hugging Face (Transformers and AutoTrain)

This repository covers two Hugging Face-based approaches:

1. **Manual fine-tuning** with `transformers`, `peft`, and `datasets`:
   - Implemented in the LoRA and QLoRA scripts and notebooks.
   - Full control over model, training loop, and evaluation.

2. **AutoTrain (conceptual)**:
   - Upload data, select a task, and let AutoTrain manage model choice and training.
   - The project discusses:
     - Data formats per task.
     - How AutoTrain can simplify workflows for non-experts.
     - How AutoTrain relates to manual PEFT-based fine-tuning.

## 6. Fine-Tuning vs RAG (Retrieval Augmented Generation)

- When to rely on **fine-tuning**.
- When to use **RAG**.
- When to combine both.

### 6.1 Fine-Tuning

Pros:

- Behavior and some domain knowledge are encoded into weights.
- Inference is fast (no retrieval step).
- Great for:
  - Instruction following
  - Style and tone
  - Structured response formats

Cons:

- Requires high-quality labeled data.
- Updating knowledge means retraining or additional fine-tuning.
- Even PEFT has some training and infra cost.

### 6.2 RAG

RAG augments prompts with retrieved documents from an external store.

Pros:

- Knowledge lives in the database or vector store, not in the model weights.
- Easy to update by changing documents/embeddings.
- Helpful for reducing hallucinations when retrieval is effective.

Cons:

- System complexity (indexing, retrieval, ranking).
- Potentially higher latency from retrieval steps.
- Quality depends strongly on retrieval performance.

### 6.3 Combining Fine-Tuning and RAG

A common best practice:

- Use fine-tuning (LoRA/QLoRA) to:
  - Improve base model behavior, style, and safety.
- Use RAG to:
  - Provide up-to-date and large-scale knowledge.
  - Ground responses in factual, external data.

This repository is structured to help you think about and prototype these combined strategies.

## 7. Data Preparation Strategies

| Method | Goal | Typical Fields |
|--------|------|----------------|
| SFT | Supervised behavior and task learning | `instruction`, `input`, `output` or chat `messages` |
| GT | Generic supervised tasks | `text`, `label` or `input`, `target` |
| RT | Reward modeling | `prompt`, `chosen`, `rejected` |
| DPO | Preference-based policy optimization | `prompt`, `chosen`, `rejected` |
| ORPO | Online preference optimization | `prompt`, `response`, `feedback` logs converted to preferences |

Contributions, issues, and suggestions related to this project are welcome.
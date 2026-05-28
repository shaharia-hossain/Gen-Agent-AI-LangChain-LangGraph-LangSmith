# 🔗 LangChain Mastery — Advanced Learning System

> A structured, engineering-focused, documentation-driven learning path for mastering LangChain from fundamentals to production.

[![LangChain](https://img.shields.io/badge/LangChain-1.3.2-blue)](https://python.langchain.com/)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](https://python.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## 📋 What Is This?

This repository contains a **14-section deep learning system** for mastering LangChain — the most widely-used framework for building applications powered by large language models.

Each section follows a **rigorous 18-point structure** designed to help you:

- 🧠 **Deeply understand** every LangChain concept
- 🛠️ **Build production-ready** LangChain applications
- 💼 **Prepare for AI engineering interviews**
- 📁 **Showcase your skills** to recruiters on GitHub

---

## 🗺️ Learning Roadmap

### Phase 1 — Foundation

| # | Section | Key Concepts |
|:--|:--------|:-------------|
| 01 | [LangChain Fundamentals](01-Fundamentals/01_langchain_fundamentals.md) | Architecture, ecosystem, Runnable protocol, LLMs vs Chat Models |
| 02 | [Prompt Templates](02-Prompt-Templates/02_prompt_templates.md) | ChatPromptTemplate, few-shot, dynamic prompts, composition |
| 03 | [Models](03-Models/03_models.md) | OpenAI, Groq, HuggingFace, Ollama, streaming, tool calling |

### Phase 2 — Core Features

| # | Section | Key Concepts |
|:--|:--------|:-------------|
| 04 | [Structured Outputs](04-Structured-Outputs/04_structured_outputs.md) | `.with_structured_output()`, Pydantic schemas, JSON mode |
| 05 | [Output Parsers](05-Output-Parsers/05_output_parsers.md) | JSON/List/Datetime parsers, custom parsers, output fixing |
| 06 | [Chains](06-Chains/06_chains.md) | LCEL, pipe operator, sequential/parallel/conditional chains |
| 07 | [Runnables](07-Runnables/07_runnables.md) | Runnable protocol, primitives, async, batch, streaming |
| 08 | [Tools](08-Tools/08_tools.md) | @tool decorator, BaseTool, schemas, toolkits |

### Phase 3 — Data & Retrieval

| # | Section | Key Concepts |
|:--|:--------|:-------------|
| 09 | [Memory](09-Memory/09_memory.md) | RunnableWithMessageHistory, session management, trimming |
| 10 | [Embeddings](10-Embeddings/10_embeddings.md) | OpenAI, HuggingFace, Ollama embeddings, similarity search |
| 11 | [Vector Stores](11-Vector-Stores/11_vector_stores.md) | FAISS, Chroma, Qdrant, Pinecone, persistence |
| 12 | [Retrievers](12-Retrievers/12_retrievers.md) | MultiQuery, compression, parent document, ensemble |
| 13 | [RAG](13-RAG/13_rag.md) | Document loaders, chunking, retrieval pipelines, hybrid search |

### Phase 4 — Production

| # | Section | Key Concepts |
|:--|:--------|:-------------|
| 14 | [Production LangChain](14-Production/14_production.md) | LangServe, LangSmith, deployment, scaling, monitoring |

---

## 📐 Section Structure

Every section follows this exact **18-point engineering template**:

```
1.  What Is This?                    — Deep concept explanation
2.  Why Is This Important?           — Motivation and context
3.  Core Concepts                    — Internal architecture
4.  LangChain Documentation Notes    — Official docs approach
5.  Old vs New LangChain Approach    — Deprecated vs modern
6.  Step-by-Step Example             — Practical code with latest syntax
7.  Deep Engineering Explanation     — Internal execution flow
8.  Real-World Use Cases             — Production examples
9.  Best Practices                   — Scalable patterns
10. Common Mistakes                  — Debugging and pitfalls
11. Mini Exercise                    — Small practice task
12. Practice Questions               — Conceptual + coding + debugging
13. Answers and Explanations         — Detailed solutions
14. Advanced Challenge               — Hard engineering task
15. Interview Questions              — Recruiter + engineer questions
16. GitHub Portfolio Tip             — How to showcase professionally
```

---

## 🛠️ Tech Stack

| Component | Version | Purpose |
|:----------|:--------|:--------|
| `langchain` | 1.3.2 | Core framework |
| `langchain-core` | 1.4.0 | Primitives and interfaces |
| `langchain-groq` | 1.1.2 | Groq cloud inference |
| `langchain-huggingface` | 1.2.2 | HuggingFace models |
| `langchain-ollama` | 1.1.0 | Local Ollama models |
| `pydantic` | 2.13.4 | Schema validation |
| `sentence-transformers` | 5.5.1 | Local embeddings |

---

## 🚀 Getting Started

```bash
# Clone the repository
git clone https://github.com/your-username/Gen-Agent-AI-LangChain-LangGraph-LangSmith.git
cd Gen-Agent-AI-LangChain-LangGraph-LangSmith

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env with your API keys (GROQ_API_KEY, etc.)
```

---

## 📝 How to Use This Learning System

1. **Read sequentially** — Sections build on each other progressively
2. **Run the code** — Copy examples into Jupyter notebooks or Python files
3. **Complete exercises** — Each section has mini exercises and advanced challenges
4. **Answer interview questions** — Test your understanding after each section
5. **Build portfolio projects** — Follow the GitHub Portfolio Tips in each section

---

## 👨‍💻 Author

**Shaharia Hossain**  
AI Engineering Student | LangChain Practitioner

---

## 📄 License

This project is licensed under the MIT License.

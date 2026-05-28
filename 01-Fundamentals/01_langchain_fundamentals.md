# Section 01 — LangChain Fundamentals

---

## What Is This?

**LangChain** is a Python (and JavaScript) framework for building applications powered by Large Language Models (LLMs). It provides a standardized interface to connect LLMs with external data, tools, memory, and complex workflows.

Think of LangChain as the **"Django of AI applications"** — just as Django provides structure for web apps (models, views, templates), LangChain provides structure for AI apps (models, prompts, chains, retrievers, tools).

At its core, LangChain solves one fundamental problem: **LLMs alone are stateless text-in/text-out functions.** Real-world AI applications need to:
- Format dynamic prompts
- Parse structured outputs
- Remember conversation history
- Access external data (databases, APIs, documents)
- Call tools and execute actions
- Chain multiple steps together

LangChain provides the **glue layer** that connects all these pieces into coherent applications.

### The Key Insight

Without LangChain:
```python
# Raw OpenAI SDK — you manage everything manually
import openai
client = openai.OpenAI()

# Manually format the prompt
prompt = f"Translate '{user_input}' to {target_language}"

# Manually call the API
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": prompt}]
)

# Manually extract the result
result = response.choices[0].message.content
```

With LangChain:
```python
# LangChain — declarative, composable, standardized
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

# Declare the pipeline
chain = (
    ChatPromptTemplate.from_template("Translate '{text}' to {language}")
    | ChatOpenAI(model="gpt-4o")
    | StrOutputParser()
)

# One call — automatically handles formatting, API call, and parsing
result = chain.invoke({"text": user_input, "language": target_language})
```

The second approach is **declarative**, **reusable**, **testable**, and automatically supports **streaming**, **batching**, and **async** execution.

---

## Why Is This Important?

### 1. Standardization
LangChain created a **universal interface** called the `Runnable` protocol. Every component — prompts, models, parsers, retrievers — implements the same methods:
- `.invoke()` — single input
- `.batch()` — multiple inputs
- `.stream()` — streaming output
- `.ainvoke()` — async single input

This means you can **swap any component** without rewriting your application.

### 2. Composability
The pipe operator (`|`) lets you chain components like Unix pipes:
```python
chain = prompt | model | parser
```
Each component's output feeds into the next component's input.

### 3. Ecosystem
LangChain is not one library — it's an ecosystem:

| Package | Purpose |
|:--------|:--------|
| `langchain-core` | Base abstractions (Runnable, prompts, parsers) |
| `langchain` | Higher-level chains and orchestration |
| `langchain-openai` | OpenAI integration |
| `langchain-groq` | Groq integration |
| `langchain-ollama` | Ollama integration |
| `langchain-huggingface` | HuggingFace integration |
| `langchain-community` | Community-maintained integrations |
| `langsmith` | Monitoring, tracing, evaluation |
| `langserve` | Deploy chains as REST APIs |

### 4. Industry Adoption
LangChain is used by thousands of companies for:
- Customer support chatbots
- Document Q&A systems (RAG)
- Code generation assistants
- Data analysis pipelines
- Autonomous AI agents

---

## Core Concepts

### The Runnable Protocol — The Heart of LangChain

Everything in modern LangChain implements the `Runnable` interface. This is the single most important concept:

```
┌─────────────────────────────────────────────────┐
│                 Runnable Protocol                │
├─────────────────────────────────────────────────┤
│  .invoke(input)      → single execution         │
│  .batch([inputs])    → parallel execution        │
│  .stream(input)      → streaming execution       │
│  .ainvoke(input)     → async execution           │
│  .abatch([inputs])   → async parallel execution  │
│  .astream(input)     → async streaming           │
│  .get_input_schema() → what it accepts           │
│  .get_output_schema()→ what it returns           │
└─────────────────────────────────────────────────┘
```

**Why this matters:** Once you learn the Runnable interface, you know how to use EVERY LangChain component.

### Component Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    LangChain Application                     │
├──────────────┬──────────────┬──────────────┬────────────────┤
│   Prompts    │    Models    │   Parsers    │   Retrievers   │
│              │              │              │                │
│ PromptTempl  │ ChatOpenAI   │ StrOutput    │ VectorStore    │
│ ChatPrompt   │ ChatGroq     │ JsonOutput   │ MultiQuery     │
│ FewShot      │ ChatOllama   │ Pydantic     │ Ensemble       │
├──────────────┴──────────────┴──────────────┴────────────────┤
│                      langchain-core                          │
│              (Runnable protocol, base classes)                │
├─────────────────────────────────────────────────────────────┤
│                    Provider Packages                          │
│    langchain-openai  |  langchain-groq  |  langchain-ollama  │
└──────────────────────────────────────────────────────────────┘
```

### LLMs vs Chat Models

This is a critical distinction in LangChain:

| Feature | LLM (Legacy) | Chat Model (Modern) |
|:--------|:-------------|:--------------------|
| **Input** | Single string | List of messages |
| **Output** | String | `AIMessage` object |
| **Use case** | Text completion | Conversation, instruction following |
| **Status** | Deprecated | **Recommended** |
| **Example** | `OpenAI()` | `ChatOpenAI()` |
| **Supports tools** | No | Yes |

**Rule of thumb:** Always use **Chat Models** in modern LangChain. They support tool calling, structured outputs, and multi-turn conversation.

```python
# ❌ OLD — Legacy LLM (deprecated)
from langchain_openai import OpenAI
llm = OpenAI()  # Text completion model

# ✅ NEW — Chat Model (modern)
from langchain_openai import ChatOpenAI
chat = ChatOpenAI(model="gpt-4o")  # Chat model
```

### Message Types

Chat models work with typed messages:

```python
from langchain_core.messages import (
    SystemMessage,   # Instructions for the AI
    HumanMessage,    # User input
    AIMessage,       # AI response
    ToolMessage,     # Tool execution result
)

messages = [
    SystemMessage(content="You are a helpful translator."),
    HumanMessage(content="Translate 'hello' to French."),
]

response = chat.invoke(messages)
# response is an AIMessage object
print(response.content)  # "Bonjour"
```

---

## LangChain Documentation Notes

The official LangChain documentation (https://python.langchain.com/) is organized into:

1. **Tutorials** — Step-by-step guides for beginners
2. **How-to Guides** — Task-specific recipes
3. **Conceptual Guide** — Architecture explanations
4. **API Reference** — Complete class/method documentation

### Key Documentation Patterns

- **Every component page** shows: installation, instantiation, invocation, and chaining
- **Import paths** always start from the correct package:
  - Core abstractions: `from langchain_core.___`
  - Provider models: `from langchain_openai import ___` (NOT `from langchain.llms`)
  - Community tools: `from langchain_community.___`

### Documentation Tips

1. Always check the **API Reference** for the exact import path
2. Look for the **"Deprecated"** badge on old classes
3. The **Conceptual Guide** is the best place to understand architecture
4. **How-to Guides** are the fastest way to solve specific problems

---

## Old vs New LangChain Approach

LangChain has undergone massive architectural changes. Understanding the evolution helps you avoid deprecated patterns.

### Package Structure Evolution

```python
# ❌ OLD (pre-2024) — Everything in one monolithic package
from langchain.llms import OpenAI
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate

# ✅ NEW (2025+) — Modular package architecture
from langchain_openai import ChatOpenAI          # Provider package
from langchain_core.prompts import ChatPromptTemplate  # Core package
from langchain_core.output_parsers import StrOutputParser  # Core package
```

### Chain Creation Evolution

```python
# ❌ OLD — LLMChain (deprecated)
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

prompt = PromptTemplate(template="Tell me about {topic}", input_variables=["topic"])
chain = LLMChain(llm=llm, prompt=prompt)
result = chain.run("AI")  # .run() is deprecated

# ✅ NEW — LCEL (LangChain Expression Language)
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("Tell me about {topic}")
chain = prompt | ChatGroq(model="llama-3.3-70b-versatile") | StrOutputParser()
result = chain.invoke({"topic": "AI"})  # .invoke() is modern
```

### Agent Creation Evolution

```python
# ❌ OLD — initialize_agent (deprecated)
from langchain.agents import initialize_agent, AgentType
agent = initialize_agent(tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION)

# ✅ NEW — create_react_agent (modern, uses LangGraph under the hood)
from langgraph.prebuilt import create_react_agent
agent = create_react_agent(model, tools)
```

### Key Migration Rules

| Old Pattern | New Pattern | Package |
|:------------|:-----------|:--------|
| `from langchain.llms` | `from langchain_openai` | Provider packages |
| `LLMChain` | LCEL with `\|` operator | `langchain-core` |
| `SequentialChain` | `RunnableSequence` | `langchain-core` |
| `chain.run()` | `chain.invoke()` | Universal |
| `ConversationBufferMemory` | `RunnableWithMessageHistory` | `langchain-core` |
| `initialize_agent` | `create_react_agent` | `langgraph` |

---

## Step-by-Step Example

Let's build a complete "Hello World" LangChain application using **Groq** (which you have installed):

### Step 1: Setup Environment

```python
import os
from dotenv import load_dotenv

# Load API keys from .env file
load_dotenv()

# Verify the key is loaded
assert os.getenv("GROQ_API_KEY"), "GROQ_API_KEY not found in .env"
```

### Step 2: Initialize a Chat Model

```python
from langchain_groq import ChatGroq

# Initialize with specific model and temperature
model = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7,    # Controls randomness (0 = deterministic, 1 = creative)
    max_tokens=500,     # Maximum response length
)
```

### Step 3: Invoke with Messages

```python
from langchain_core.messages import SystemMessage, HumanMessage

# Direct invocation with message list
response = model.invoke([
    SystemMessage(content="You are a Python expert."),
    HumanMessage(content="What is a decorator in Python?"),
])

print(response.content)
print(f"Tokens used: {response.usage_metadata}")
```

### Step 4: Create a Prompt Template

```python
from langchain_core.prompts import ChatPromptTemplate

# Define a reusable prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert {role}. Explain concepts clearly and concisely."),
    ("human", "Explain {concept} in {style} style."),
])

# Preview what the prompt looks like
formatted = prompt.format_messages(
    role="Python developer",
    concept="list comprehensions",
    style="beginner-friendly"
)
for msg in formatted:
    print(f"{msg.type}: {msg.content}")
```

### Step 5: Build an LCEL Chain

```python
from langchain_core.output_parsers import StrOutputParser

# Compose the chain: prompt → model → parser
chain = prompt | model | StrOutputParser()

# Invoke the chain with a dictionary of inputs
result = chain.invoke({
    "role": "Python developer",
    "concept": "list comprehensions",
    "style": "beginner-friendly",
})

print(result)
```

### Step 6: Stream the Response

```python
# Stream tokens as they arrive
for chunk in chain.stream({
    "role": "data scientist",
    "concept": "gradient descent",
    "style": "intuitive",
}):
    print(chunk, end="", flush=True)
```

### Step 7: Batch Multiple Inputs

```python
# Process multiple inputs in parallel
inputs = [
    {"role": "web developer", "concept": "REST APIs", "style": "technical"},
    {"role": "data engineer", "concept": "ETL pipelines", "style": "practical"},
    {"role": "ML engineer", "concept": "feature engineering", "style": "concise"},
]

results = chain.batch(inputs)
for i, result in enumerate(results):
    print(f"\n--- Result {i+1} ---")
    print(result[:200])  # First 200 chars
```

---

## Deep Engineering Explanation

### How the Pipe Operator Works

When you write `prompt | model | parser`, LangChain creates a `RunnableSequence`:

```
chain = prompt | model | parser

# This is equivalent to:
from langchain_core.runnables import RunnableSequence
chain = RunnableSequence(first=prompt, middle=[model], last=parser)
```

**Execution flow when you call `chain.invoke({"topic": "AI"})`:**

```
Step 1: prompt.invoke({"topic": "AI"})
        → Returns: ChatPromptValue([SystemMessage(...), HumanMessage(...)])

Step 2: model.invoke(ChatPromptValue)
        → Sends messages to Groq API
        → Returns: AIMessage(content="AI is...")

Step 3: parser.invoke(AIMessage)
        → Extracts: "AI is..." (plain string)

Final:  Returns "AI is..." to caller
```

### The Runnable Protocol Under the Hood

Every `Runnable` implements these methods via the `Runnable` base class in `langchain_core`:

```python
class Runnable(ABC):
    @abstractmethod
    def invoke(self, input, config=None):
        """Process a single input."""

    def batch(self, inputs, config=None):
        """Process multiple inputs (default: calls invoke in a thread pool)."""
        return [self.invoke(inp) for inp in inputs]

    def stream(self, input, config=None):
        """Stream output chunks (default: yields invoke result as single chunk)."""
        yield self.invoke(input)

    # The pipe operator creates a RunnableSequence
    def __or__(self, other):
        return RunnableSequence(self, other)
```

### Performance Implications

| Method | Use When | Performance |
|:-------|:---------|:-----------|
| `.invoke()` | Single request | Synchronous, blocking |
| `.batch()` | Multiple requests | Parallel via thread pool |
| `.stream()` | Real-time UI | First token appears faster |
| `.ainvoke()` | Async web server | Non-blocking, event loop |

**Key insight:** `.batch()` is NOT sequential — LangChain runs all inputs through a thread pool for concurrent execution. This is significantly faster than calling `.invoke()` in a loop.

---

## Real-World Use Cases

### 1. Customer Support Chatbot
```
ChatPromptTemplate (with company context)
    → ChatModel (with tool calling)
    → Tool execution (search KB, create ticket)
    → Response formatting
```

### 2. Document Q&A (RAG)
```
User question
    → Embedding model (vectorize question)
    → Vector store retrieval (find relevant docs)
    → ChatPromptTemplate (question + context)
    → ChatModel (generate answer)
    → Output parser (structured response)
```

### 3. Data Extraction Pipeline
```
Raw text input (emails, reports, invoices)
    → ChatPromptTemplate (extraction instructions)
    → ChatModel with .with_structured_output()
    → Pydantic model (validated, typed data)
    → Database insertion
```

### 4. Content Generation System
```
RunnableParallel:
    Branch 1: Generate headline
    Branch 2: Generate body
    Branch 3: Generate SEO tags
    → Merge results → Format final content
```

---

## Best Practices

### 1. Always Use Provider-Specific Packages
```python
# ✅ GOOD — Direct provider import
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

# ❌ BAD — Community wrapper (slower updates, may be deprecated)
from langchain_community.chat_models import ChatGroq
```

### 2. Always Use LCEL for Chains
```python
# ✅ GOOD — Declarative LCEL
chain = prompt | model | parser

# ❌ BAD — Legacy imperative chain
chain = LLMChain(llm=model, prompt=prompt)
```

### 3. Always Use `invoke()`, Never `run()` or `predict()`
```python
# ✅ GOOD
result = chain.invoke({"topic": "AI"})

# ❌ BAD (deprecated)
result = chain.run("AI")
result = chain.predict(topic="AI")
```

### 4. Pin Your Dependencies
```
# requirements.txt — Always pin exact versions
langchain==1.3.2
langchain-core==1.4.0
langchain-groq==1.1.2
```

### 5. Use Environment Variables for API Keys
```python
# ✅ GOOD — Environment variable (secure)
from dotenv import load_dotenv
load_dotenv()
model = ChatGroq()  # Automatically reads GROQ_API_KEY

# ❌ BAD — Hardcoded key (security risk)
model = ChatGroq(api_key="gsk_abc123...")
```

---

## Common Mistakes

### Mistake 1: Wrong Import Paths
```python
# ❌ ImportError: module 'langchain' has no attribute 'ChatOpenAI'
from langchain import ChatOpenAI

# ✅ Correct import from provider package
from langchain_openai import ChatOpenAI
```

### Mistake 2: Using String Input with Chat Models
```python
# ❌ TypeError: Chat models expect messages, not strings
model.invoke("Tell me about AI")

# ✅ Use HumanMessage or pass as message tuple
from langchain_core.messages import HumanMessage
model.invoke([HumanMessage(content="Tell me about AI")])

# ✅ Or use a prompt template (preferred)
chain = ChatPromptTemplate.from_template("{question}") | model
chain.invoke({"question": "Tell me about AI"})
```

### Mistake 3: Forgetting StrOutputParser
```python
# Without parser — returns AIMessage object
result = (prompt | model).invoke({"topic": "AI"})
print(result)  # AIMessage(content="...", response_metadata={...})

# With parser — returns clean string
result = (prompt | model | StrOutputParser()).invoke({"topic": "AI"})
print(result)  # "AI is a field of..."
```

### Mistake 4: Not Loading Environment Variables
```python
# ❌ Error: API key not found
model = ChatGroq()  # Fails silently or throws error

# ✅ Always load .env first
from dotenv import load_dotenv
load_dotenv()  # Must be called before creating any model
model = ChatGroq()
```

### Mistake 5: Using Deprecated Chain Classes
```python
# ❌ DeprecationWarning
from langchain.chains import LLMChain, SequentialChain

# ✅ Use LCEL instead
chain = prompt | model | parser  # RunnableSequence
```

---

## Mini Exercise

**Task:** Build a "Language Learning Assistant" chain using LCEL.

Requirements:
1. Create a `ChatPromptTemplate` with a system message: *"You are a language teacher for {language}."*
2. Add a human message: *"Translate the following to {language} and explain the grammar: {sentence}"*
3. Chain it with a `ChatGroq` model and `StrOutputParser`
4. Invoke with: language="Spanish", sentence="I would have gone to the store"
5. Stream the result token by token

---

## Practice Questions

### Conceptual Questions

1. **What is the Runnable protocol?** Explain what interface it defines and why every LangChain component implements it.

2. **What is the difference between LLMs and Chat Models in LangChain?** When would you use each?

3. **What does the pipe operator `|` do in LangChain?** What object does it create?

4. **Explain the difference between `langchain-core`, `langchain`, and provider packages** like `langchain-openai`.

### Coding Questions

5. **Write a complete LCEL chain** that takes a topic and difficulty level, then generates a quiz question. Use `ChatGroq` and `StrOutputParser`.

6. **Modify the chain from Q5** to process 3 different topics in parallel using `.batch()`.

### Debugging Questions

7. **This code throws an error. Fix it:**
```python
from langchain.chat_models import ChatGroq
from langchain.prompts import PromptTemplate

prompt = PromptTemplate(template="Tell me about {topic}")
chain = prompt | ChatGroq()
result = chain.run(topic="Python")
```

8. **Why does this return an AIMessage instead of a string?**
```python
chain = prompt | model
result = chain.invoke({"topic": "AI"})
print(type(result))  # <class 'langchain_core.messages.ai.AIMessage'>
```

---

## Answers and Explanations

### Answer 1
The Runnable protocol is an abstract interface defined in `langchain-core` that every component implements. It defines `.invoke()`, `.batch()`, `.stream()`, `.ainvoke()`, `.abatch()`, `.astream()`. This guarantees that any component can be used interchangeably in chains and supports all execution modes automatically.

### Answer 2
- **LLMs** take a string input and return a string. They are the older pattern for text completion.
- **Chat Models** take a list of messages and return an `AIMessage`. They support roles (system/human/AI), tool calling, and structured outputs.
- **Always use Chat Models** in modern LangChain — LLMs are deprecated.

### Answer 3
The `|` operator calls `__or__()` on a Runnable, creating a `RunnableSequence`. This is a new Runnable where the output of each step flows into the next step's input.

### Answer 4
- `langchain-core`: Base abstractions (Runnable, prompts, messages, parsers). Minimal dependencies.
- `langchain`: Higher-level features built on core (complex chains, some agents).
- Provider packages (e.g., `langchain-openai`): Model-specific integrations with their own release cycles.

### Answer 5
```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert quiz creator."),
    ("human", "Create a {difficulty} quiz question about {topic}. Include 4 options and the answer."),
])

chain = prompt | ChatGroq(model="llama-3.3-70b-versatile") | StrOutputParser()
result = chain.invoke({"topic": "Python decorators", "difficulty": "intermediate"})
print(result)
```

### Answer 6
```python
results = chain.batch([
    {"topic": "Python decorators", "difficulty": "beginner"},
    {"topic": "REST APIs", "difficulty": "intermediate"},
    {"topic": "Database indexing", "difficulty": "advanced"},
])
for r in results:
    print(r[:200], "\n---")
```

### Answer 7 — Fixed Code
```python
# Fix 1: Use provider package import
from langchain_groq import ChatGroq
# Fix 2: Use ChatPromptTemplate (not PromptTemplate for chat models)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("Tell me about {topic}")
# Fix 3: Add StrOutputParser for clean string output
chain = prompt | ChatGroq() | StrOutputParser()
# Fix 4: Use .invoke() instead of .run()
result = chain.invoke({"topic": "Python"})
```

### Answer 8
The chain has no output parser. Add `StrOutputParser()` to extract the string:
```python
from langchain_core.output_parsers import StrOutputParser
chain = prompt | model | StrOutputParser()
result = chain.invoke({"topic": "AI"})
print(type(result))  # <class 'str'>
```

---

## Advanced Challenge

**Build a Multi-Model Comparison Chain**

Create a system that sends the same prompt to **two different models** (e.g., Groq and Ollama) in parallel using `RunnableParallel`, then compares their responses:

Requirements:
1. Define a `ChatPromptTemplate` for code review
2. Use `RunnableParallel` to invoke both models simultaneously
3. Add a final step that formats both responses side-by-side
4. Support streaming
5. Handle the case where one model fails (use `.with_fallbacks()`)

Hint:
```python
from langchain_core.runnables import RunnableParallel

parallel = RunnableParallel(
    groq=prompt | groq_model | parser,
    ollama=prompt | ollama_model | parser,
)
```

---

## Interview Questions

### Recruiter-Style Questions

1. *"What is LangChain and why would you use it over calling the OpenAI API directly?"*
   - **Key points:** Standardization, composability, automatic streaming/batching, provider-agnostic code, built-in retry/fallback patterns.

2. *"How has LangChain's architecture changed over the past two years?"*
   - **Key points:** Monolithic → modular packages, LLMChain → LCEL, `run()` → `invoke()`, legacy memory → RunnableWithMessageHistory.

### AI Engineer Interview Questions

3. *"Explain the Runnable protocol and why it's important for production AI systems."*
   - **Key points:** Uniform interface, automatic concurrency, testability, component swappability.

4. *"What's the difference between `langchain-core` and `langchain`? Why does this separation exist?"*
   - **Key points:** Dependency isolation, stability guarantees, provider packages can release independently.

5. *"Walk me through what happens internally when you call `chain.invoke()` on a 3-component LCEL chain."*
   - **Key points:** Sequential execution through RunnableSequence, input/output type coercion at each step, config propagation.

### Practical Discussion Questions

6. *"You're building a customer support chatbot. Would you use LangChain or call the API directly? Justify your choice."*

7. *"How would you handle a production scenario where your LLM provider has an outage?"*
   - **Key points:** `.with_fallbacks()`, multi-provider setup, graceful degradation.

---

## GitHub Portfolio Tip

### How to Showcase This Section

1. **Repository Structure:** Keep your `LangChain-Mastery/` directory well-organized with clear README navigation. Recruiters scan repos in under 30 seconds.

2. **Commit Messages:** Use descriptive commits like:
   - `feat: add LangChain fundamentals with LCEL examples`
   - `docs: add Runnable protocol architecture diagram`

3. **What Recruiters Look For:**
   - Understanding of modern architecture (not deprecated patterns)
   - Clean, well-commented code examples
   - Evidence of hands-on experimentation
   - Comparison of old vs new approaches (shows awareness of ecosystem evolution)

4. **Notebook Companion:** Create a `01_fundamentals_practice.ipynb` in the same directory where you run the exercises and capture actual outputs. This shows recruiters you actually executed the code.

5. **LinkedIn Post Template:**
   > "🔗 Day 1 of my LangChain Deep Dive: Understanding the Runnable Protocol
   >
   > Key insight: Every LangChain component implements the same interface — invoke(), batch(), stream(). This means you can swap any model provider with zero code changes.
   >
   > Check out my learning notes: [GitHub link]"

---

*Next Section: [02 — Prompt Templates →](../02-Prompt-Templates/02_prompt_templates.md)*

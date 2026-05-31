# Section 03 — Models

---

## What Is This?

Models are the core reasoning engines of any LangChain application. In LangChain, the "Model" component provides a standardized wrapper around various third-party AI APIs (like OpenAI, Groq, Anthropic) or local model servers (like Ollama, HuggingFace).

Instead of learning the specific SDK syntax for every provider (e.g., `openai.ChatCompletion.create()` vs `groq.chat.completions.create()`), LangChain allows you to swap model providers with a single line of code while keeping the rest of your application identical.

---

## Why Is This Important?

1. **Vendor Lock-in Prevention**: You can switch from OpenAI to Groq to a local Ollama model in seconds if API costs rise or if you need to run models on-premise for privacy.
2. **Unified Feature Set**: LangChain standardizes advanced features across all providers:
   - Streaming (`.stream()`)
   - Tool/Function Calling (`.bind_tools()`)
   - Structured Outputs (`.with_structured_output()`)
   - Async Execution (`.ainvoke()`)
3. **Resilience**: You can easily configure fallbacks. If an OpenAI API call fails due to rate limits, LangChain can automatically route the same request to Groq.

---

## Core Concepts

### LLMs vs. Chat Models (The Great Divide)

This is the most critical distinction in modern LangChain:

| Feature | LLMs (e.g., `OpenAI()`) | Chat Models (e.g., `ChatOpenAI()`) |
| :--- | :--- | :--- |
| **Interface** | Text In $\rightarrow$ Text Out | Messages In $\rightarrow$ Message Out |
| **Base Class** | `BaseLLM` | `BaseChatModel` |
| **Tool Calling?**| No | **Yes** |
| **System Prompts?**| No (hard to enforce) | **Yes** (native support) |
| **Status in 2026**| Deprecated / Niche | **The Standard for Everything** |

**Crucial Note:** Even when working with "text completion" models in 2026, providers often wrap them in chat interfaces. **Always default to Chat Models** unless you have a highly specific reason not to.

### Model Parameters

When initializing a model, you configure its behavior:
- `temperature`: Controls randomness. `0.0` is deterministic (best for coding/data extraction). `0.7`+ is creative.
- `max_tokens`: Limits the length of the generated response.
- `model`: The specific string identifier (e.g., `"llama-3.3-70b-versatile"`, `"gpt-4o"`).

### Standard Methods

Because all models implement the `Runnable` protocol, they share these methods:
- `invoke()`: Get a single response.
- `stream()`: Stream the response chunk by chunk.
- `bind_tools()`: Attach external functions the model can call.
- `with_structured_output()`: Force the model to return JSON matching a specific schema.

---

## LangChain Documentation Notes

- Provider integrations live in **partner packages** (e.g., `langchain-openai`, `langchain-groq`, `langchain-ollama`). They do *not* live in the main `langchain` package anymore.
- You must `pip install` the specific partner package for the model you want to use.
- The documentation highlights `.bind_tools()` as the modern way to enable agentic behavior.

---

## Old vs New LangChain Approach

### 1. Import Paths
```python
# ❌ OLD (Deprecated)
from langchain.chat_models import ChatOpenAI
from langchain.llms import Ollama

# ✅ NEW (Modular Architecture)
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
```

### 2. Tool Binding
```python
# ❌ OLD (Complex, provider-specific kwargs)
model.bind(functions=[format_tool_to_openai_function(my_tool)])

# ✅ NEW (Standardized across all major providers)
model_with_tools = model.bind_tools([my_tool])
```

---

## Step-by-Step Example

Let's look at how to instantiate and use the three model providers available in your environment: Groq (Cloud), HuggingFace (Cloud/Local), and Ollama (Local).

### 1. Basic Setup & Initialization

```python
import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

# --- GROQ (Extremely fast cloud inference) ---
# Requires GROQ_API_KEY in .env
from langchain_groq import ChatGroq
groq_model = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# --- OLLAMA (Local, private inference) ---
# Requires Ollama running locally (e.g., `ollama run llama3`)
from langchain_ollama import ChatOllama
ollama_model = ChatOllama(
    model="llama3",
    temperature=0
)

# --- HUGGINGFACE (Serverless Inference API) ---
# Requires HUGGINGFACEHUB_API_TOKEN in .env
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

hf_endpoint = HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    task="text-generation",
    temperature=0.1
)
hf_model = ChatHuggingFace(llm=hf_endpoint)
```

### 2. Standard Invocation (Works identically for all three)

```python
messages = [
    SystemMessage(content="You are a terse assistant."),
    HumanMessage(content="What is the capital of France?")
]

# You can swap `groq_model` with `ollama_model` or `hf_model` without changing this logic
response = groq_model.invoke(messages)
print(response.content) # "Paris."
```

### 3. Streaming (Crucial for UX)

```python
# Stream tokens to the console as they are generated
for chunk in groq_model.stream("Write a short poem about LangChain."):
    print(chunk.content, end="", flush=True)
```

### 4. Advanced: Model Fallbacks

What if the primary API goes down or hits a rate limit? LangChain handles this gracefully.

```python
# If Groq fails, automatically fall back to the local Ollama model!
resilient_model = groq_model.with_fallbacks([ollama_model])

try:
    response = resilient_model.invoke("Explain quantum computing in one sentence.")
    print(response.content)
except Exception as e:
    print(f"Both models failed: {e}")
```

---

## Deep Engineering Explanation

### How `ChatModels` Process Messages

When you call `ChatModel.invoke(messages)`:
1. **Formatting**: LangChain takes the list of `SystemMessage`, `HumanMessage`, etc., and formats them into the specific JSON payload required by the provider's API.
   - For OpenAI, it converts them to `{"role": "system", "content": "..."}`.
   - For Anthropic, it converts them to Anthropic's specific message schema.
2. **Execution**: It makes the HTTP request (or local RPC call for Ollama).
3. **Parsing**: It receives the raw JSON response from the provider, extracts the generated text and token usage statistics.
4. **Wrapping**: It wraps the result in an `AIMessage` object, attaching metadata (like token usage or tool calls) to `AIMessage.response_metadata` and `AIMessage.tool_calls`.

### Why `.bind_tools()` Changed Everything

In the past, giving an LLM a tool meant parsing a string output and hoping the model formatted it correctly.

Modern models are fine-tuned to return a specific "Tool Call" payload when they want to use a tool. `ChatModel.bind_tools([tool1, tool2])` translates LangChain tool schemas into the specific format expected by the model (e.g., OpenAI functions, Anthropic tool use). This made agentic workflows exponentially more reliable.

---

## Real-World Use Cases

### 1. The "Cheap/Expensive" Routing Pattern
In production, use a fast, cheap model (like Llama 3 8B via Groq) for simple classification or routing, and reserve expensive models (like GPT-4o) for complex reasoning tasks.

### 2. Privacy-Preserving Workflows
A company processes standard queries via a cloud provider, but routes queries containing PII (Personally Identifiable Information) to a local, air-gapped Ollama instance. LangChain makes this conditional routing easy.

---

## Best Practices

1. **Always set `temperature=0`** for tasks involving data extraction, coding, or tool calling. Only increase it for creative writing tasks.
2. **Track Token Usage**: Monitor `response.usage_metadata` to keep track of costs in production.
3. **Use `.with_fallbacks()`** for production endpoints. A simple fallback to a slightly smaller model can save your app during API outages.

---

## Common Mistakes

### Mistake 1: Not installing the partner package
```python
# ❌ ModuleNotFoundError
from langchain_openai import ChatOpenAI
# Fix: pip install langchain-openai
```

### Mistake 2: Mixing LLMs and Chat Models in Chains
```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAI # <--- Legacy LLM!

prompt = ChatPromptTemplate.from_messages([("human", "Hi")])
# ❌ This can cause weird formatting issues because OpenAI() expects a string, not messages.
chain = prompt | OpenAI() 
```

### Mistake 3: Trying to stream without a loop
```python
# ❌ This just returns a generator object, it doesn't print the stream!
response = model.stream("Tell me a story")
print(response) # <generator object ...>

# ✅ You must iterate over it
for chunk in model.stream("Tell me a story"):
    print(chunk.content, end="")
```

---

## Mini Exercise

**Task:** Create a resilient chain.
1. Initialize a `ChatGroq` model (primary) and a `ChatOllama` model (fallback).
2. Create a `resilient_model` using `.with_fallbacks()`.
3. Create a simple `ChatPromptTemplate` asking for a joke about a specific `{topic}`.
4. Chain the prompt to the `resilient_model` and invoke it.

---

## Practice Questions

### Conceptual Questions
1. What is the fundamental difference between `BaseLLM` and `BaseChatModel`? Which one should you use for new projects?
2. What does the `.bind_tools()` method do to a model?
3. Why is LangChain's separation of models into "partner packages" (e.g., `langchain-groq`) beneficial?

### Coding Questions
4. Write the code to initialize a Groq model using the `llama-3.3-70b-versatile` model, ensuring its output is as deterministic as possible.
5. Write a short script that invokes the model from Q4 and prints the number of input and output tokens used (hint: check `response_metadata` or `usage_metadata`).

### Debugging Questions
6. **Why does this fail?**
```python
from langchain_openai import ChatOpenAI
model = ChatOpenAI()
response = model.invoke("What is 2+2?")
print(response) 
# I want this to print "4", but it prints: 
# content='4' additional_kwargs={} response_metadata={...} id='...'
```

---

## Answers and Explanations

### Answer 1
`BaseLLM` takes a single string input and outputs a string. `BaseChatModel` takes a list of typed messages (System, Human, AI) and outputs an `AIMessage`. You should always use `BaseChatModel` for new projects, as they support modern features like system prompts and tool calling.

### Answer 2
`.bind_tools()` takes a list of tools (or Pydantic schemas) and converts them into the specific JSON schema required by the model provider. It then binds these schemas as a permanent configuration to the model, so every time the model is invoked, it is aware of the tools it can use.

### Answer 3
It prevents the core LangChain package from becoming bloated with dependencies. It also allows providers (like Groq or OpenAI) to update their integrations independently and rapidly without waiting for a core LangChain release.

### Answer 4
```python
from langchain_groq import ChatGroq
model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.0)
```
*(Setting temperature to 0.0 makes it deterministic).*

### Answer 5
```python
response = model.invoke("What is the capital of Japan?")
print(f"Response: {response.content}")
print(f"Token Usage: {response.usage_metadata}") 
# OR: print(response.response_metadata.get('token_usage'))
```

### Answer 6
`ChatModel.invoke()` returns an `AIMessage` object, not a raw string. Printing the object shows its representation. To get just the text, you must access the `.content` attribute: `print(response.content)`. Alternatively, append `| StrOutputParser()` to your chain.

---

## Advanced Challenge

**Build a Multi-Provider Speed Tester**

Write a script that:
1. Defines a list of inputs (e.g., 3 different complex coding questions).
2. Uses `.batch()` to send all 3 questions to `ChatGroq`. Record the total time taken.
3. Uses `.batch()` to send all 3 questions to `ChatOllama` (local). Record the total time taken.
4. Prints a comparison table showing which provider was faster for batch processing.

---

## Interview Questions

### Recruiter-Style Questions
1. *"Have you worked with local LLMs, or just commercial APIs like OpenAI?"*
   - **Key points:** Highlight your ability to use `ChatOllama` or `ChatHuggingFace` for local, privacy-preserving deployments, and explain how LangChain makes switching between local and cloud models trivial.

### AI Engineer Interview Questions
2. *"How would you design a highly available LLM architecture using LangChain to protect against OpenAI rate limits?"*
   - **Key points:** Discuss using `.with_fallbacks()`. You would configure a primary `ChatOpenAI` model, and if an exception occurs (like a 429 Too Many Requests), LangChain automatically routes the request to a secondary provider like `ChatGroq` or `ChatAnthropic`.

3. *"Explain the lifecycle of a message from a `ChatPromptTemplate` through a `ChatModel`."*
   - **Key points:** The template formats variables into a `PromptValue`. The model coerces the `PromptValue` into provider-specific JSON messages. The provider processes it. The model wraps the JSON response into an `AIMessage`, extracting text to `.content` and token stats to metadata.

---

## GitHub Portfolio Tip

### How to Showcase This Section

1. **Create a "Model Router" utility:** Write a clean Python script (`model_router.py`) that accepts a `--provider` flag (e.g., `openai`, `groq`, `ollama`) and dynamically returns the correct LangChain model instance.
2. **Highlight Fallbacks:** Create a notebook demonstrating a deliberate failure (e.g., initializing a model with an invalid API key) and show how `.with_fallbacks()` seamlessly recovers using a local model.
3. **Readme impact:** In your project README, explicitly mention: *"Designed with provider-agnostic architecture using LangChain, supporting seamless switching between Groq (cloud) and Ollama (local) based on privacy requirements."* This screams "Production Engineer."

---

*Next Section: [04 — Structured Outputs →](../04-Structured-Outputs/04_structured_outputs.md)*

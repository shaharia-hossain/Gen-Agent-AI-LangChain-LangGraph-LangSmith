# Section 06 — Chains

---

## What Is This?

In LangChain, a **Chain** is a sequence of automated steps. It links multiple components (prompts, models, parsers, and external APIs) together to form an end-to-end AI application.

Modern LangChain relies almost entirely on **LCEL (LangChain Expression Language)** to build chains. LCEL uses the pipe operator (`|`) to declare chains in a highly readable, functional way.

---

## Why Is This Important?

Real-world AI applications rarely consist of a single LLM call. A typical RAG (Retrieval-Augmented Generation) application requires:
1. Taking user input
2. Formatting it for a search query
3. Fetching documents from a database
4. Formatting a final prompt with the documents and original question
5. Calling the LLM
6. Parsing the output into a structured format

Chains allow you to define this entire workflow as a single, executable object that handles streaming, batching, and async execution automatically.

---

## Core Concepts

### LangChain Expression Language (LCEL)

LCEL is a declarative way to compose chains. It is based on the Runnable protocol (Section 07).

When you use the `|` operator, you are creating a `RunnableSequence`. The output of the component on the left is automatically passed as the input to the component on the right.

```python
# A simple sequential chain
chain = prompt | model | parser
```

### Routing and Branching

Chains aren't always linear. Sometimes you need to run tasks in parallel, or choose a path based on conditions:
- **`RunnableParallel`**: Executes multiple chains at the same time.
- **`RunnableBranch`** (or modern custom routing functions): Executes a specific sub-chain based on a condition (if-else logic).

---

## LangChain Documentation Notes

- The documentation explicitly states that legacy chain classes (like `LLMChain`, `SequentialChain`, `RouterChain`) are deprecated.
- **Always use LCEL** for new development.
- The conceptual guide on LCEL is the most important page in the documentation for understanding how data flows between components.

---

## Old vs New LangChain Approach

### Sequential Chains

```python
# ❌ OLD (Verbose, hard to debug, deprecated)
from langchain.chains import LLMChain, SimpleSequentialChain

chain1 = LLMChain(llm=model, prompt=prompt1)
chain2 = LLMChain(llm=model, prompt=prompt2)
overall_chain = SimpleSequentialChain(chains=[chain1, chain2])
result = overall_chain.run("input")

# ✅ NEW (LCEL: Clean, declarative, inherently supports streaming)
chain1 = prompt1 | model | StrOutputParser()
chain2 = prompt2 | model | StrOutputParser()
overall_chain = {"input": chain1} | chain2
result = overall_chain.invoke({"topic": "input"})
```

---

## Step-by-Step Example

Let's build a complex "Joke Translator & Explainer" pipeline.

### Step 1: The Basic Sequential Chain

```python
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)

# Chain 1: Write a joke
joke_prompt = ChatPromptTemplate.from_template("Tell me a joke about {topic}.")
joke_chain = joke_prompt | model | StrOutputParser()

print(joke_chain.invoke({"topic": "programmers"}))
```

### Step 2: Passing Data Between Chains

Let's take the output of `joke_chain` and translate it to Spanish.

```python
from langchain_core.runnables import RunnablePassthrough

# Chain 2: Translate text
translate_prompt = ChatPromptTemplate.from_template("Translate the following to Spanish:\n\n{text}")
translate_chain = translate_prompt | model | StrOutputParser()

# The Dictionary approach routes data!
# We assign the output of joke_chain to the key "text", which is what translate_prompt expects.
combined_chain = {"text": joke_chain} | translate_chain

print(combined_chain.invoke({"topic": "programmers"}))
```

### Step 3: Parallel Execution (`RunnableParallel`)

What if we want to translate the joke AND explain why it's funny, at the same time?

```python
from langchain_core.runnables import RunnableParallel

explain_prompt = ChatPromptTemplate.from_template("Explain why this joke is funny:\n\n{text}")
explain_chain = explain_prompt | model | StrOutputParser()

# Execute both translation and explanation in parallel!
parallel_analysis = RunnableParallel(
    spanish_translation=translate_chain,
    explanation=explain_chain
)

# Build the master chain
master_chain = {"text": joke_chain} | parallel_analysis

result = master_chain.invoke({"topic": "programmers"})

print(f"Translation: {result['spanish_translation']}\n")
print(f"Explanation: {result['explanation']}")
```

---

## Deep Engineering Explanation

### How Data Flows in LCEL

Understanding LCEL requires understanding dictionary routing.

Look at this syntax:
```python
{"text": joke_chain} | translate_chain
```

1. You pass `{"topic": "cats"}` into the start of the chain.
2. The dictionary `{"text": joke_chain}` receives it.
3. `joke_chain` executes using `{"topic": "cats"}`. Let's say it outputs `"Meow"`.
4. The dictionary evaluates to `{"text": "Meow"}`.
5. This dictionary is passed to `translate_chain`.
6. `translate_prompt` expects a `{text}` variable. It finds it in the dictionary!

### `RunnablePassthrough`

Sometimes you want to pass the original input straight through to a downstream prompt alongside new data.

```python
from langchain_core.runnables import RunnablePassthrough

# Assume retriever fetches documents based on a query
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)
```
If you invoke this with `"What is LCEL?"` (a string):
- `retriever` takes `"What is LCEL?"` and outputs a list of docs.
- `RunnablePassthrough()` takes `"What is LCEL?"` and outputs exactly `"What is LCEL?"`.
- The prompt receives: `{"context": [docs], "question": "What is LCEL?"}`.

---

## Real-World Use Cases

### 1. RAG Pipelines
The classic RAG chain (as shown above) runs the retrieval and passthrough in parallel, then feeds them into the prompt.

### 2. Multi-Step Reasoning
Chain 1 summarizes a long document. Chain 2 extracts action items from the summary. Chain 3 formats the action items into an email.

### 3. Conditional Routing
A customer service bot uses an LLM to classify intent ("Refund", "Tech Support"). Based on the intent, a router chain sends the request to a specific sub-chain optimized for that exact problem.

---

## Best Practices

1. **Keep Chains Small and Modular**: Don't build a massive 10-step chain. Build 3 small chains and combine them into a larger chain. This makes testing and debugging infinitely easier.
2. **Use Dictionary Unpacking for Complex Prompts**: If your prompt requires 5 variables, build a dictionary step right before it to explicitly map where those 5 variables come from.
3. **Use `.ainvoke()` for Parallel Workloads**: When deploying to production (e.g., FastAPI), always use the asynchronous methods so you don't block the server thread.

---

## Common Mistakes

### Mistake 1: Variable Name Mismatches
```python
prompt2 = ChatPromptTemplate.from_template("Translate {input_text}")
# ❌ Fails because chain1 outputs a string, not a dictionary with "input_text"
chain = chain1 | prompt2

# ✅ Map the output of chain1 to the expected variable name
chain = {"input_text": chain1} | prompt2
```

### Mistake 2: Missing `StrOutputParser` between LLMs
If Chain A generates an `AIMessage` and you pipe it into Chain B's prompt, the prompt might stringify the whole `AIMessage` object (including metadata). Always put `StrOutputParser()` at the end of sub-chains.

---

## Mini Exercise

**Task:** Build a "Startup Idea Evaluator" chain.
1. `chain1`: Takes an `{industry}` and generates a crazy startup idea (string).
2. `chain2`: Takes the idea (mapped as `{idea}`) and lists 3 potential risks.
3. Build a master chain that runs `chain1` then passes the result to `chain2`.
4. Invoke it with industry `"Space Tourism"`.

---

## Practice Questions

### Conceptual Questions
1. Why did LangChain deprecate `LLMChain` in favor of LCEL?
2. What does `RunnableParallel` do, and what type of object does it return?
3. Explain the purpose of `RunnablePassthrough`.

### Coding Questions
4. Write the LCEL syntax to take an input string, pass it to `chain_A`, map the output to a key called `"summary"`, and pass that dictionary to `chain_B`.
5. How do you stream the output of a multi-step LCEL chain? (Hint: it's a built-in method).

### Debugging Questions
6. **Why does this RAG chain fail with a KeyError?**
```python
rag_chain = (
    {"context": retriever} 
    | ChatPromptTemplate.from_template("Context: {context}\n\nQuestion: {question}") 
    | model
)
rag_chain.invoke("What is the capital of France?")
```

---

## Answers and Explanations

### Answer 1
`LLMChain` was rigid, verbose, and difficult to extend. LCEL uses standard Python composition (the `|` operator), provides unified interfaces (sync/async/stream/batch automatically), and makes parallel execution and routing much easier to read and maintain.

### Answer 2
`RunnableParallel` executes multiple runnables concurrently using a thread pool (or asyncio). It takes a dictionary of runnables and returns a dictionary with the exact same keys, where the values are the executed results.

### Answer 3
`RunnablePassthrough` takes whatever input is passed to it and outputs it completely unchanged. It is essential when building dictionary payloads where one key requires processing (like a retriever) and another key just needs the original user input.

### Answer 4
```python
master_chain = {"summary": chain_A} | chain_B
```

### Answer 5
You just call `.stream()` on the master chain. LCEL automatically handles streaming the final output.
```python
for chunk in master_chain.stream("input"):
    print(chunk, end="")
```

### Answer 6
The prompt expects `{context}` and `{question}`. The dictionary step before the prompt only provides `{"context": retriever}`. When the prompt tries to format, `{question}` is missing. 
Fix: Use `{"context": retriever, "question": RunnablePassthrough()}`.

---

## Advanced Challenge

**Build an LLM Router with `RunnableBranch`**

1. Create a `classifier_chain` that takes a user `{query}` and outputs exactly one word: `"MATH"` or `"POETRY"`.
2. Create a `math_chain` that solves math problems.
3. Create a `poetry_chain` that writes poems.
4. Look up `RunnableBranch` in the LangChain documentation.
5. Create a master chain that routes the query to `math_chain` if the classification is `"MATH"`, otherwise routes to `poetry_chain`.

---

## Interview Questions

### Recruiter-Style Questions
1. *"Can you explain what LCEL is in LangChain?"*
   - **Key points:** LangChain Expression Language. It's a declarative way to build AI pipelines using the pipe operator, replacing the old sequential chain classes.

### AI Engineer Interview Questions
2. *"How does streaming work in a multi-step LCEL chain? Does the entire chain need to finish before I see tokens?"*
   - **Key points:** No. In LCEL, if the final component supports streaming (like a ChatModel or StrOutputParser), LCEL streams the output chunks as they are generated by that final component, minimizing time-to-first-token for the user.
3. *"Walk me through how `{"context": retriever, "question": RunnablePassthrough()}` works."*
   - **Key points:** This creates a `RunnableParallel`. It receives a string input. The `retriever` executes a similarity search using the string. `RunnablePassthrough` just forwards the string. It outputs a dictionary containing both, which perfectly matches a prompt requiring those two variables.

---

## GitHub Portfolio Tip

### How to Showcase This Section

1. **The "Multi-Agent" Architecture**: Build a small python file that defines a `Researcher` chain, an `Editor` chain, and a `Publisher` chain. Link them together using LCEL dictionaries and `RunnableParallel`.
2. **Visualize the DAG**: In your README, draw an ASCII art or Mermaid diagram showing how data flows through your LCEL pipeline. Recruiters love visual architecture.
3. **LinkedIn Hook**: "Goodbye clunky nested classes, hello LCEL! I just refactored a complex AI pipeline using LangChain Expression Language. The code is 50% shorter, automatically supports async, and streams perfectly."

---

*Next Section: [07 — Runnables →](../07-Runnables/07_runnables.md)*

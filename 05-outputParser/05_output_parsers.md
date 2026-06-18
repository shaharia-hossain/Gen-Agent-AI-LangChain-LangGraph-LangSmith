# Section 05 — Output Parsers

---

## What Is This?

Output Parsers are LangChain components that take the raw output of an LLM (usually a string or an `AIMessage` object) and transform it into a more usable format (like a Python string, a list, a dictionary, or a datetime object).

While `.with_structured_output()` (covered in Section 04) is the preferred method for complex JSON extraction, **Output Parsers** remain essential for simpler transformations and for models that do not natively support structured outputs.

---

## Why Is This Important?

When you invoke a `ChatModel`, the return type is an `AIMessage` object containing metadata, token usage, and the text content. 

If you pass an `AIMessage` directly to the next step in a pipeline (like a database insertion or an API call), it will crash because the next step usually expects a standard Python data type (like a string or a list). Output Parsers act as the bridge that cleans, formats, and types the LLM's raw response.

---

## Core Concepts

An Output Parser typically implements two main methods:
1. `get_format_instructions()`: Returns a string of instructions (e.g., "Return a comma-separated list") that you inject into your prompt so the LLM knows how to format its answer.
2. `parse()`: Takes the string output from the LLM and converts it into the final Python object.

### Common Parsers in `langchain-core`

- **`StrOutputParser`**: The most common. Simply extracts the string content from an `AIMessage`.
- **`CommaSeparatedListOutputParser`**: Converts `"apple, banana, cherry"` into `["apple", "banana", "cherry"]`.
- **`JsonOutputParser`**: Converts a JSON string into a Python dictionary.
- **`DatetimeOutputParser`**: Converts a date string into a Python `datetime` object.
- **`PydanticOutputParser`**: Converts a JSON string into a Pydantic object (the older alternative to `.with_structured_output()`).

---

## LangChain Documentation Notes

- Output parsers live in `langchain_core.output_parsers`.
- The documentation highlights `StrOutputParser` as a nearly mandatory component at the end of basic LCEL chains.
- For complex data extraction, the docs now redirect users to `.with_structured_output()`, but `PydanticOutputParser` remains heavily documented for legacy support and non-native models.

---

## Old vs New LangChain Approach

### The Evolution of Parsing

```python
# ❌ OLD (Pre-LCEL)
from langchain.chains import LLMChain
from langchain.output_parsers import CommaSeparatedListOutputParser

parser = CommaSeparatedListOutputParser()
chain = LLMChain(llm=model, prompt=prompt, output_parser=parser) # Hardcoded tightly

# ✅ NEW (LCEL)
from langchain_core.output_parsers import CommaSeparatedListOutputParser

parser = CommaSeparatedListOutputParser()
# Modular, easy to read, easy to swap
chain = prompt | model | parser 
```

---

## Step-by-Step Example

Let's look at the three most common parsers you will use in production.

### 1. The Standard `StrOutputParser`

You will use this in 90% of your chains. It strips away the `AIMessage` wrapper.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser

model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
prompt = ChatPromptTemplate.from_template("What is the capital of {country}?")

# Without Parser
chain_no_parser = prompt | model
res1 = chain_no_parser.invoke({"country": "France"})
print(type(res1)) # <class 'langchain_core.messages.ai.AIMessage'>
print(res1)       # content='Paris' response_metadata={...} id='...'

# With Parser
chain_with_parser = prompt | model | StrOutputParser()
res2 = chain_with_parser.invoke({"country": "France"})
print(type(res2)) # <class 'str'>
print(res2)       # "Paris"
```

### 2. The `CommaSeparatedListOutputParser`

Useful for generating tags, keywords, or lists of names.

```python
from langchain_core.output_parsers import CommaSeparatedListOutputParser

list_parser = CommaSeparatedListOutputParser()

# 1. We must inject the parser's instructions into the prompt!
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. {format_instructions}"),
    ("human", "List 3 {subject}.")
])

# 2. We use partial() to inject the instructions permanently
partial_prompt = prompt.partial(format_instructions=list_parser.get_format_instructions())

# 3. Create the chain
list_chain = partial_prompt | model | list_parser

# 4. Invoke
result = list_chain.invoke({"subject": "types of fruit"})
print(type(result)) # <class 'list'>
print(result)       # ['apples', 'bananas', 'oranges']
```

### 3. The `JsonOutputParser`

When you want a Python dictionary but don't want the strictness of a Pydantic object.

```python
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

# Define schema (optional, but helps generate format instructions)
class Joke(BaseModel):
    setup: str = Field(description="The setup of the joke")
    punchline: str = Field(description="The punchline of the joke")

json_parser = JsonOutputParser(pydantic_object=Joke)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer the user's request. {format_instructions}"),
    ("human", "{request}")
])

chain = prompt.partial(format_instructions=json_parser.get_format_instructions()) | model | json_parser

result = chain.invoke({"request": "Tell me a joke about AI."})
print(type(result)) # <class 'dict'>
print(result['setup'])
print(result['punchline'])
```

---

## Deep Engineering Explanation

### How `StrOutputParser` handles Streaming

Output parsers in LangChain are designed to support streaming natively. 

If you use `StrOutputParser()` in a streaming chain, it doesn't wait for the whole message to finish. Instead, it implements a `.transform()` method that intercepts chunks of `AIMessageChunk`, extracts the `.content` string, and immediately yields that string chunk downstream.

### Output Fixing and Retries

LLMs are non-deterministic; sometimes they fail to follow the format instructions (e.g., returning markdown ```json ... ``` tags instead of raw JSON). 

LangChain provides an `OutputFixingParser`. If the primary parser fails, this component takes the bad output, creates a *new* prompt containing the error and the bad output, and asks the LLM to fix its own mistake.

```python
from langchain.output_parsers import OutputFixingParser

# Wrap your existing parser
fixing_parser = OutputFixingParser.from_llm(
    parser=json_parser, 
    llm=model
)
```

---

## Real-World Use Cases

### 1. Keyword Extraction Pipeline
A document summarizing system uses the `CommaSeparatedListOutputParser` to generate 5 tags for an article, which are then used directly in an SQL `INSERT` statement as a Python list.

### 2. Guardrails / Formatting
Using custom `BaseOutputParser` classes to sanitize outputs (e.g., stripping profanity, removing markdown backticks, or coercing date strings into strict ISO 8601 formats).

---

## Best Practices

1. **End Chains with `StrOutputParser`**: Unless you need an `AIMessage` for something specific, almost all your standard LCEL chains should end with `| StrOutputParser()`.
2. **Always Inject `get_format_instructions()`**: If you use a list, JSON, or datetime parser, you *must* inject its instructions into the system prompt. If you don't, the LLM won't know how to format the data, and the `parse()` step will crash.
3. **Prefer Structured Outputs for JSON**: If you need complex JSON, prefer `.with_structured_output()` (Section 04) over `JsonOutputParser` or `PydanticOutputParser`, as it is much more reliable.

---

## Common Mistakes

### Mistake 1: Forgetting the Format Instructions
```python
# ❌ The model will probably just answer conversationally. The parser will fail.
prompt = ChatPromptTemplate.from_template("List 3 animals.")
chain = prompt | model | CommaSeparatedListOutputParser()

# ✅ You MUST inject the format instructions!
prompt = ChatPromptTemplate.from_template("List 3 animals.\n{format_instructions}")
```

### Mistake 2: Using JSON Parsers without JSON Mode
If you use `JsonOutputParser` with a model that is heavily tuned for chat (like Llama-3), it might output:
`"Here is your JSON: \n { ... }"`
This will crash the standard parser. You must explicitly prompt the model to "Output ONLY JSON without markdown tags."

---

## Mini Exercise

**Task:** Build a "Date Extractor".
1. Import `DatetimeOutputParser`.
2. Create a `ChatPromptTemplate` that asks the LLM to read a historical event and return the exact date it happened.
3. Inject the `format_instructions` from the Datetime parser.
4. Chain it with a `ChatGroq` model.
5. Pass the text: *"The Apollo 11 moon landing happened on July 20, 1969."*
6. Print the resulting object and its type (it should be a Python `datetime` object).

---

## Practice Questions

### Conceptual Questions
1. What is the difference between `.with_structured_output()` and `PydanticOutputParser`?
2. Why is `StrOutputParser` used so frequently in LCEL?
3. What is the purpose of `parser.get_format_instructions()`?

### Coding Questions
4. Write the LCEL chain to connect a prompt, a model, and a `StrOutputParser`.
5. How do you inject format instructions into a `ChatPromptTemplate` permanently so you don't have to pass them every time you call `.invoke()`?

### Debugging Questions
6. **Why does this chain throw a parsing error?**
```python
list_parser = CommaSeparatedListOutputParser()
prompt = ChatPromptTemplate.from_messages([
    ("system", "List 5 {topic}."),
])
chain = prompt | model | list_parser
chain.invoke({"topic": "colors"})
```

---

## Answers and Explanations

### Answer 1
`.with_structured_output()` relies on native model features (like tool calling) to generate JSON at the API level. `PydanticOutputParser` relies on prompting the model to generate a JSON string and parsing it after the fact. The former is modern and robust; the latter is for legacy models.

### Answer 2
Because `ChatModels` return `AIMessage` objects. `StrOutputParser` is the easiest way to extract just the text content so it can be printed or passed to non-LangChain Python functions.

### Answer 3
It generates a string explaining exactly how the LLM should format its answer (e.g., "Return a JSON object with keys X and Y"). If you don't inject this into the prompt, the parser will fail because the LLM will output conversational text.

### Answer 4
```python
chain = prompt | model | StrOutputParser()
```

### Answer 5
Use the `.partial()` method on the prompt:
```python
prompt = prompt.partial(format_instructions=parser.get_format_instructions())
```

### Answer 6
The format instructions were never injected into the prompt. The LLM likely responded with "Here are 5 colors: 1. Red, 2. Blue...", which the `CommaSeparatedListOutputParser` cannot parse. You must add `{format_instructions}` to the system prompt and bind it.

---

## Advanced Challenge

**Build a Custom Output Parser**

Write a custom parser called `BooleanOutputParser` that inherits from `BaseOutputParser[bool]`.
1. It should implement `parse(self, text: str) -> bool`.
2. It should return `True` if the LLM's text starts with "YES", and `False` if it starts with "NO".
3. It should raise an `OutputParserException` if it starts with anything else.
4. Test it in a chain that asks the LLM: *"Is the sky blue? Answer YES or NO."*

*Hint: Check the `langchain_core.output_parsers` documentation for how to subclass `BaseOutputParser`.*

---

## Interview Questions

### Recruiter-Style Questions
1. *"How do you handle situations where an LLM returns data in the wrong format?"*
   - **Key points:** Mention injecting clear format instructions, using specific Output Parsers, and utilizing `OutputFixingParser` or retry logic to correct bad outputs.

### AI Engineer Interview Questions
2. *"If a model doesn't support native tool calling, walk me through the architecture of how you would extract a JSON object."*
   - **Key points:** 1. Define Pydantic schema. 2. Init `JsonOutputParser`. 3. Call `get_format_instructions()`. 4. Inject into the system prompt. 5. Pipe model output into the parser. 6. Catch parsing exceptions.
3. *"How does LCEL handle streaming when an Output Parser is involved?"*
   - **Key points:** LCEL components support the `transform` interface. Instead of waiting for the full string, the parser processes `AIMessageChunks` and yields parsed chunks as they arrive.

---

## GitHub Portfolio Tip

### How to Showcase This Section

1. **The "Formatting Toolkit"**: Create a Jupyter notebook demonstrating the same prompt passed through three different parsers (`Str`, `List`, `JSON`). This visually proves you understand how to manipulate LLM outputs.
2. **Self-Correcting Demo**: Write a script demonstrating the `OutputFixingParser` in action. Purposely feed it bad JSON and show how LangChain automatically calls the LLM again to fix it.
3. **LinkedIn Hook**: "LLMs are great at chatting, but software needs structure. Today I mastered LangChain Output Parsers — bridging the gap between conversational AI and strict Python data types."

---

*Next Section: [06 — Chains →](../06-Chains/06_chains.md)*

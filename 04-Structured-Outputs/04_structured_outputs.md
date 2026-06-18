# Section 04 — Structured Outputs

---

## What Is This?

Structured Outputs refer to the process of forcing a Large Language Model to return data in a strictly defined format (typically JSON) that matches a specific schema. Instead of getting a conversational string back from the model, you get a highly predictable, strongly-typed object.

In modern LangChain, this is achieved natively using the `.with_structured_output()` method on Chat Models.

---

## Why Is This Important?

LLMs naturally produce unstructured text. However, software systems require structure. If you want to:
1. Save extracted entities (names, dates, prices) to a database
2. Parse a user's intent into a specific API payload
3. Ensure the model returns an exact list of items

...you *must* use structured outputs. Without them, you are forced to use brittle Regex parsing on the model's text, which breaks constantly.

---

## Core Concepts

### Pydantic Schemas

LangChain relies heavily on **Pydantic** (specifically v2 in modern versions) to define schemas. A Pydantic schema is a Python class that defines fields, their types (string, int, list), and descriptions.

LangChain uses these Pydantic schemas in two ways:
1. It translates the schema into the JSON schema format required by the provider (e.g., OpenAI, Groq).
2. It parses and validates the raw JSON returned by the model back into the Pydantic Python object.

### The Two Underlying Mechanisms

When you call `.with_structured_output()`, LangChain chooses the best mechanism supported by the underlying model:

1. **Tool Calling (Default for most models):** LangChain binds your schema as a "tool" and forces the model to call that tool. The arguments the model passes to the tool become your structured output.
2. **JSON Mode:** For models that don't support tool calling but do support a strict JSON mode, LangChain injects the schema into the system prompt and enforces JSON generation.

---

## LangChain Documentation Notes

- The official documentation strongly recommends `.with_structured_output()` as the primary method for extracting data, deprecating the older, prompt-heavy parsing methods.
- Not all models support this natively. Models like GPT-4o, Claude 3.5, and Llama-3 (via Groq) excel at it. Local, smaller models (via Ollama) might struggle with complex nested schemas unless explicitly fine-tuned for JSON.
- You can pass either a `Pydantic BaseModel` class or a simple `TypedDict`.

---

## Old vs New LangChain Approach

### How We Used to Extract Data

```python
# ❌ OLD (Brittle, uses lots of prompt tokens)
from langchain.output_parsers import PydanticOutputParser

parser = PydanticOutputParser(pydantic_object=MySchema)
# We had to manually inject format instructions into the prompt!
prompt = PromptTemplate(
    template="Extract data.\n{format_instructions}\nText: {text}",
    input_variables=["text"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)
chain = prompt | model | parser
```

### How We Extract Data Now

```python
# ✅ NEW (Robust, native model integration)
# No prompt injection needed! The model handles the schema natively.
structured_model = model.with_structured_output(MySchema)
chain = prompt | structured_model
```

---

## Step-by-Step Example

Let's build a system that extracts user profile information from a messy, conversational text.

### Step 1: Define the Schema

```python
from pydantic import BaseModel, Field
from typing import Optional, List

class UserProfile(BaseModel):
    """Information about a user."""
    # Descriptions are CRITICAL. The LLM reads these to understand what to extract.
    name: str = Field(description="The user's full name")
    age: Optional[int] = Field(default=None, description="The user's age if mentioned")
    hobbies: List[str] = Field(default_factory=list, description="A list of the user's hobbies")
    is_premium: bool = Field(description="True if they mention having a premium or pro account")
```

### Step 2: Bind Schema to the Model

```python
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# Initialize model (always use temperature=0 for structured outputs)
model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# Create the structured model
# strict=True (where supported) forces the model to adhere perfectly to the schema
structured_model = model.with_structured_output(UserProfile)
```

### Step 3: Execute the Chain

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a data extraction expert. Extract the user profile from the text."),
    ("human", "{text}")
])

chain = prompt | structured_model

messy_text = "Hi, I'm Johnathon Doe. I just turned 32. I love playing guitar and hiking on weekends. By the way, I upgraded to the pro plan yesterday!"

result = chain.invoke({"text": messy_text})

# The result is NOT a string. It is a validated Pydantic object!
print(type(result)) # <class '__main__.UserProfile'>
print(f"Name: {result.name}")
print(f"Hobbies: {result.hobbies}")
print(f"Premium: {result.is_premium}")
```

### Using `TypedDict` Instead of Pydantic

If you prefer dictionaries over objects, you can use Python's `TypedDict`:

```python
from typing_extensions import TypedDict, Annotated

class SimpleProfile(TypedDict):
    name: Annotated[str, ..., "The user's full name"]
    age: Annotated[int, ..., "The user's age"]

dict_model = model.with_structured_output(SimpleProfile)
result = dict_model.invoke("I am Sarah, 25 years old.")
print(result) # {'name': 'Sarah', 'age': 25}
```

---

## Deep Engineering Explanation

### How `.with_structured_output()` works under the hood

When you call `model.with_structured_output(Schema)`:

1. **Schema Translation**: LangChain inspects your Pydantic `BaseModel` and converts it into a JSON Schema definition.
2. **Model Binding**: It takes that JSON Schema and passes it to the provider's API. For Groq/OpenAI, it wraps the schema in a "Tool" definition (e.g., `{"type": "function", "function": {"name": "SchemaName", "parameters": { ... }}}`) and forces the model to call this specific tool using the `tool_choice` parameter.
3. **Execution**: The model generates a JSON string representing the tool arguments.
4. **Parsing & Validation**: LangChain intercepts this JSON string, feeds it into `Schema.model_validate_json()`, and returns the instantiated Python object. If the JSON is malformed, Pydantic throws a validation error.

---

## Real-World Use Cases

### 1. Invoice Processing
Extracting line items, totals, dates, and vendor names from raw OCR text of scanned invoices to insert directly into an accounting SQL database.

### 2. Intent Classification
In a chatbot, instead of letting the model reply freely, you force an output schema:
```python
class Intent(BaseModel):
    action: Literal["search", "book_flight", "escalate_to_human"]
    confidence: float
```
The router logic then uses `result.action` to trigger the correct downstream system.

---

## Best Practices

1. **Write Excellent Descriptions in `Field()`**: The LLM doesn't just read the field name; it reads the description. `"age: int"` is okay, but `"age: int = Field(description='Calculate the age based on birth year if necessary')"` is much better.
2. **Always Use `temperature=0`**: You want the model to be deterministic and precise when adhering to a strict schema.
3. **Use Optional/Defaults**: If a piece of data might not exist in the text, mark it as `Optional` and give it a default value, otherwise Pydantic will throw a validation error when the LLM omits it.

---

## Common Mistakes

### Mistake 1: Forgetting `temperature=0`
If you leave the temperature at 0.7, the model might try to get "creative" with the JSON keys or inject conversational text before the JSON payload, breaking the parser.

### Mistake 2: Missing Field Descriptions
```python
# ❌ The model has to guess what "id" means (Database ID? SSN?)
class User(BaseModel):
    id: str 

# ✅ Explicit instructions
class User(BaseModel):
    id: str = Field(description="The 6-digit employee badge number")
```

### Mistake 3: Overloading the Schema
If you create a massive, deeply nested schema with 50 fields, smaller models will fail to populate it correctly. Break large extractions into sequential, smaller structured outputs.

---

## Mini Exercise

**Task:** Build a "Sentiment and Tags Extractor".
1. Define a Pydantic schema called `ReviewAnalysis`.
2. It should have a `sentiment` field (restricted to "Positive", "Neutral", "Negative" using `typing.Literal`).
3. It should have a `tags` field (a list of strings representing key topics like "Food", "Service", "Price").
4. Initialize a `ChatGroq` model, apply `.with_structured_output()`, and analyze the following text: *"The steak was cooked perfectly, but the waiter was incredibly rude and the bill was way too high."*

---

## Practice Questions

### Conceptual Questions
1. What is the difference between parsing unstructured text manually and using `.with_structured_output()`?
2. Why is Pydantic used heavily in LangChain's structured outputs?
3. How does LangChain force the model to adhere to the schema under the hood?

### Coding Questions
4. Write a Pydantic schema for a `Recipe` that includes a title, prep time (integer in minutes), and a list of ingredients (strings).
5. Given a `ChatOllama` model instance, write the single line of code to bind the `Recipe` schema to it.

### Debugging Questions
6. **Why does this code throw a validation error when processing "Hi, I am Bob."?**
```python
class Person(BaseModel):
    name: str
    profession: str

model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
structured_model = model.with_structured_output(Person)
result = structured_model.invoke("Hi, I am Bob.")
```

---

## Answers and Explanations

### Answer 1
Manual parsing relies on regex or string splitting, which breaks if the model changes its output format slightly. `.with_structured_output()` leverages native API features (like Tool Calling) to guarantee a specific JSON structure, which is then strictly validated into Python objects.

### Answer 2
Pydantic provides runtime type validation. It ensures that the JSON returned by the model actually matches the expected types (e.g., ensuring `age` is an integer, not the string "thirty"). It also easily converts to standard JSON Schema.

### Answer 3
It converts the Pydantic schema into a JSON Schema, binds it to the model API request as a mandatory "Tool Call" (or via JSON mode strictness), and then intercepts the tool arguments returned by the model.

### Answer 4
```python
from pydantic import BaseModel, Field
from typing import List

class Recipe(BaseModel):
    title: str = Field(description="The name of the recipe")
    prep_time: int = Field(description="Preparation time in minutes")
    ingredients: List[str] = Field(description="List of required ingredients")
```

### Answer 5
```python
structured_model = ollama_model.with_structured_output(Recipe)
```

### Answer 6
The text "Hi, I am Bob." does not contain a profession. Because `profession: str` is not marked as `Optional[str] = None`, Pydantic throws a `ValidationError` when the LLM fails to provide that field in the JSON payload.

---

## Advanced Challenge

**Build a Resilient Extraction Pipeline with Fallbacks**

Sometimes an LLM fails to generate valid JSON that matches your schema.
1. Create a `CompanyExtraction` schema (name, ticker_symbol, industry).
2. Set up a primary model (`ChatGroq` with `llama-3.3-70b-versatile`).
3. Set up a fallback model (`ChatGroq` with `mixtral-8x7b-32768`).
4. Apply `.with_structured_output()` to BOTH models.
5. Create a chain that tries the primary model, and if a parsing/validation error occurs, automatically falls back to the secondary model.

---

## Interview Questions

### Recruiter-Style Questions
1. *"How do you guarantee that an LLM returns data your database can accept?"*
   - **Key points:** Mention Structured Outputs, Pydantic for validation, and native tool-calling features of modern APIs.

### AI Engineer Interview Questions
2. *"If a model doesn't support native tool calling, how else can you force a structured output?"*
   - **Key points:** You must use JSON mode (if available), or fall back to injecting the JSON schema directly into the system prompt and using a custom `OutputParser` (like `PydanticOutputParser`) to clean and validate the string.

3. *"What is the significance of the `Field(description='...')` in Pydantic models when used with LangChain?"*
   - **Key points:** Pydantic descriptions are converted directly into the JSON Schema properties description. This is the primary way you "prompt" the model on *how* to extract that specific field.

---

## GitHub Portfolio Tip

### How to Showcase This Section

1. **The "Data Extractor" Project**: Create a standalone script called `resume_parser.py` that takes raw resume text and extracts it into a strict `CandidateProfile` Pydantic object (skills, work history, education).
2. **Visual Proof**: In your README, show the "Before" (a block of messy text) and the "After" (a pretty-printed JSON object or Python dictionary).
3. **LinkedIn Hook**: "Extracting unstructured data into databases used to require complex Regex. Today, I built a LangChain pipeline using `.with_structured_output()` and Pydantic that turns messy emails directly into validated SQL records with 100% type safety."

---

*Next Section: [05 — Output Parsers →](../05-Output-Parsers/05_output_parsers.md)*

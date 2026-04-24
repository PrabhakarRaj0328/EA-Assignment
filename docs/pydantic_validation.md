# Pydantic Data Validation

Pydantic is the most widely used data validation library for Python, powering FastAPI, LangChain, and many other tools. It uses Python type hints to define models that automatically validate, serialize, and document data.

## Why Pydantic?

- **Type Safety**: Catches invalid data at runtime with clear error messages.
- **Performance**: Built on Rust (pydantic-core) for speed.
- **Integration**: First-class support in FastAPI for request bodies, query params, and responses.
- **JSON Schema**: Auto-generates OpenAPI docs and JSON Schema.
- **Extensibility**: Custom validators, root validators, computed fields, and model inheritance.

## Basic Model Example

```python
from pydantic import BaseModel, Field, validator
from typing import List, Optional
from datetime import datetime

class User(BaseModel):
    id: int
    name: str = Field(..., min_length=2, max_length=50)
    email: str = Field(..., pattern=r"[^@]+@[^@]+\.[^@]+")
    age: Optional[int] = Field(None, ge=0, le=120)
    tags: List[str] = []
    created_at: datetime = Field(default_factory=datetime.now)

    @validator('name')
    def name_must_be_capitalized(cls, v):
        if not v[0].isupper():
            raise ValueError('Name must start with uppercase letter')
        return v
```

## Advanced Features (v2)

- **Field constraints**: `gt`, `lt`, `min_length`, `max_length`, `pattern`, `examples`
- **Computed fields**: `@computed_field`
- **Model validation**: `model_validator(mode='before'/'after')`
- **Discriminated unions**: For polymorphic data
- **Settings management**: `BaseSettings` with env var loading (pydantic-settings)

## Usage in FastAPI

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class Item(BaseModel):
    name: str
    price: float = Field(..., gt=0)

@app.post("/items/")
async def create_item(item: Item):
    return {"item": item}
```

FastAPI automatically validates incoming JSON against the model and returns 422 Unprocessable Entity on failure.

## Common Patterns in RAG/LLM Apps

- Define structured output schemas for LLM responses (e.g., `with_structured_output` in LangChain).
- Validate user queries, API responses, and tool calls.
- Use `RootModel` or `TypeAdapter` for flexible parsing.

## Installation

```bash
pip install pydantic pydantic-settings
```

Pydantic v2 is recommended (pydantic>=2.0). It is a core dependency for this RAG assistant's state management and API models.

For full reference: https://docs.pydantic.dev/latest/

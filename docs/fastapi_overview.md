# FastAPI Overview

FastAPI is a modern, fast (high-performance), web framework for building APIs with Python 3.7+ based on standard Python type hints.

## Key Features

- **Fast**: Very high performance, on par with NodeJS and Go (thanks to Starlette and Pydantic). One of the fastest Python frameworks available.
- **Fast to code**: Increase the speed to develop features by about 200% to 300%.
- **Fewer bugs**: Reduce about 40% of human (developer) induced errors.
- **Intuitive**: Great editor support. Completion everywhere. Less time debugging.
- **Easy**: Designed to be easy to use and learn. Less time reading docs.
- **Short**: Minimize code duplication. Multiple features from each parameter declaration.
- **Robust**: Get production-ready code. With automatic interactive documentation.
- **Standards-based**: Based on (and fully compatible with) the open standards for APIs: OpenAPI (previously known as Swagger) and JSON Schema.

## Installation

```bash
pip install fastapi uvicorn
```

## Basic Example

```python
from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.get("/items/{item_id}")
def read_item(item_id: int, q: str = None):
    return {"item_id": item_id, "q": q}
```

## Running

Use Uvicorn:

```bash
uvicorn main:app --reload
```

## Automatic Docs

FastAPI automatically generates interactive API documentation using Swagger UI at `/docs` and ReDoc at `/redoc`.

## Dependencies

FastAPI uses Pydantic for data validation and Starlette for the web parts. This allows for powerful dependency injection and type safety.

## Best Practices

- Use Pydantic models for request/response bodies.
- Leverage path parameters, query parameters, and request bodies with type hints.
- Use dependency injection for reusable components like DB sessions, auth.
- Handle errors with HTTPException.
- Use middleware for CORS, logging, etc.

For more, see the official docs at https://fastapi.tiangolo.com/

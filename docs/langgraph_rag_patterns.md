# LangGraph for Agentic RAG Patterns

LangGraph is a library for building stateful, multi-actor applications with LLMs, used to create agentic workflows. It extends LangChain with graph-based orchestration, cycles, and persistence.

## Core Concepts

- **StateGraph**: The main class for defining workflows. Nodes are functions that transform state, edges define flow.
- **State**: A TypedDict or Pydantic model that holds data flowing through the graph (e.g., question, documents, answer).
- **Nodes**: Python functions (or LangChain runnables) that take current state and return updates to state.
- **Edges**: Connect nodes. Can be normal or conditional (based on state values or LLM decisions).
- **Cycles**: Support loops for self-correction, reflection, or retries (key for self-corrective RAG).
- **Checkpointers**: For persistence and memory across runs (e.g., conversation history).

## Agentic RAG Architecture

A common pattern for Retrieval-Augmented Generation with self-correction:

1. **Query Analysis / Rewriting**: LLM rewrites the user question to be more precise for retrieval (add context, synonyms, decompose). Optionally classify query type (e.g., factual, procedural).

2. **Retrieval**: Use vector store (Chroma, FAISS, Pinecone) to fetch top-k chunks. Often with metadata filtering.

3. **Document Grading (Self-Corrective)**: LLM evaluates each retrieved document: "relevant" or "irrelevant" to the question. 
   - If all irrelevant: Trigger query rewrite + re-retrieve (with retry counter to prevent infinite loops).
   - If some relevant: Filter to only relevant ones.

4. **Generation**: LLM generates final answer using filtered context. Include citations (e.g., source filenames or chunk IDs).

5. **Optional Hallucination Check (Self-RAG inspired)**: After generation, LLM verifies if answer is fully supported by context. If not, regenerate or fallback.

## Conditional Routing Example

```python
def grade_documents(state):
    # LLM grades...
    if has_relevant:
        return "generate"
    else:
        return "rewrite" if state["retries"] < MAX else "fallback"
```

## Why LangGraph for RAG?

- **Self-corrective loops**: Unlike simple chains, graphs allow dynamic routing based on intermediate results (e.g., CRAG - Corrective RAG).
- **Transparency**: Visualize the flow, debug easily.
- **Extensibility**: Add web search fallback, multi-agent collaboration, human-in-loop.
- **Production**: Built-in support for streaming, persistence, deployment.

## Adaptive RAG vs CRAG

- **Adaptive RAG**: Routes query to different strategies (e.g., vector search, web search, or direct LLM) based on query classification.
- **CRAG (Corrective RAG)**: Focuses on grading retrieved docs and correcting via rewrite/re-retrieve or knowledge refinement.

This assignment implements a hybrid self-corrective workflow inspired by both.

## Getting Started with LangGraph

```bash
pip install langgraph langchain langchain-community
```

Define your graph with `StateGraph(GraphState).add_node(...).add_edge(...).compile()`

For full tutorials, see LangChain docs on Agentic RAG and Adaptive RAG.

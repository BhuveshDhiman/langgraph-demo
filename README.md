# LangGraph Demo

A minimal TypeScript project to understand how [LangGraph](https://langchain-ai.github.io/langgraphjs/) works.

## Examples

### `01-simple-graph.ts` — Core concepts, no LLM
Demonstrates state, nodes, edges, reducers, and conditional routing using plain functions.
```bash
npm run simple
```

### `02-agent.ts` — LLM agent with tool calling
Demonstrates the ReAct loop: LLM decides when to call tools, tools run, LLM gets results, repeat.
```bash
npm run agent
```

## Setup

```bash
npm install

cp .envrc.example .envrc
# Add your OpenAI API key to .envrc

direnv allow
```

## Key Concepts

- **State** — a typed object that flows through the graph (`Annotation.Root`)
- **Nodes** — functions that receive state and return partial updates
- **Edges** — fixed (`addEdge`) or conditional (`addConditionalEdges`) connections between nodes
- **Reducers** — control how state fields merge (overwrite vs. accumulate)
- **ToolNode** — prebuilt node that executes LLM tool calls

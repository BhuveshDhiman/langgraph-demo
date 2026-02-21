/**
 * Example 2: LLM Agent with Tool Calling
 *
 * This demonstrates the classic "ReAct" agent loop in LangGraph:
 *
 *   START → llmCall → (does it want a tool?) → tools → llmCall → … → END
 *
 * Core concepts covered:
 *  - MessagesAnnotation : built-in state for message-passing graphs
 *  - Tool               : a function the LLM can decide to call
 *  - ToolNode           : a prebuilt node that executes tool calls
 *  - Conditional edges  : route to tools or END based on LLM output
 *  - graph.stream()     : observe each step as it happens
 */

import { ChatOpenAI } from "@langchain/openai";
import { tool } from "@langchain/core/tools";
import { AIMessage, SystemMessage } from "@langchain/core/messages";
import { z } from "zod";
import { END, MessagesAnnotation, START, StateGraph } from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";

// ─── 1. TOOLS ─────────────────────────────────────────────────────────────────
//
// Tools are functions the LLM can call. Each tool has:
//   - A function body (the actual logic)
//   - A name + description (tells the LLM when to use it)
//   - A Zod schema (validates the arguments the LLM passes)

const add = tool(
  ({ a, b }: { a: number; b: number }) => {
    const result = a + b;
    console.log(`  [tool:add] ${a} + ${b} = ${result}`);
    return String(result);
  },
  {
    name: "add",
    description: "Add two numbers together.",
    schema: z.object({
      a: z.number().describe("First number"),
      b: z.number().describe("Second number"),
    }),
  }
);

const multiply = tool(
  ({ a, b }: { a: number; b: number }) => {
    const result = a * b;
    console.log(`  [tool:multiply] ${a} × ${b} = ${result}`);
    return String(result);
  },
  {
    name: "multiply",
    description: "Multiply two numbers together.",
    schema: z.object({
      a: z.number().describe("First number"),
      b: z.number().describe("Second number"),
    }),
  }
);

const getWeather = tool(
  ({ city }: { city: string }) => {
    // Fake weather data — in real life this would hit an API
    const forecasts: Record<string, string> = {
      london: "13°C, cloudy with a chance of rain",
      paris: "18°C, sunny",
      tokyo: "22°C, partly cloudy",
    };
    const weather = forecasts[city.toLowerCase()] ?? "25°C, clear skies";
    console.log(`  [tool:getWeather] city=${city} → ${weather}`);
    return weather;
  },
  {
    name: "getWeather",
    description: "Get the current weather for a city.",
    schema: z.object({
      city: z.string().describe("The city name"),
    }),
  }
);

const tools = [add, multiply, getWeather];

// ─── 2. LLM ───────────────────────────────────────────────────────────────────
//
// bindTools() tells the model which tools exist and how to call them.
// The model will emit tool_calls in its response when it wants to use one.

const llm = new ChatOpenAI({
  model: "gpt-4o-mini",
  temperature: 0,
}).bindTools(tools);

// ─── 3. NODES ─────────────────────────────────────────────────────────────────
//
// MessagesAnnotation.State = { messages: BaseMessage[] }
// New messages are *appended* to the array (it has a built-in array reducer).

async function llmCall(state: typeof MessagesAnnotation.State) {
  console.log("  [node:llmCall] calling LLM…");

  const response = await llm.invoke([
    new SystemMessage(
      "You are a helpful assistant. Use the provided tools whenever relevant. " +
      "Be concise in your final answer."
    ),
    ...state.messages,
  ]);

  // Return the AI response — it gets appended to state.messages
  return { messages: [response] };
}

// ToolNode is a prebuilt node that:
//  1. Reads tool_calls from the last message
//  2. Calls each tool with its arguments
//  3. Appends ToolMessage results back to state.messages
const toolNode = new ToolNode(tools);

// ─── 4. ROUTING FUNCTION ──────────────────────────────────────────────────────
//
// After the LLM responds, we check if it requested any tool calls.
// If yes → route to "tools" node to execute them.
// If no  → route to END (we have a final answer).

function shouldContinue(state: typeof MessagesAnnotation.State): "tools" | typeof END {
  const lastMessage = state.messages.at(-1) as AIMessage;

  if (lastMessage.tool_calls && lastMessage.tool_calls.length > 0) {
    console.log(`  [route] LLM requested ${lastMessage.tool_calls.length} tool call(s) → going to tools`);
    return "tools";
  }

  console.log("  [route] LLM gave final answer → ending");
  return END;
}

// ─── 5. BUILD THE GRAPH ───────────────────────────────────────────────────────
//
// The loop:  llmCall → (needs tools?) → tools → llmCall → …
//
//   START ──► llmCall ──► [conditional] ──► tools ──┐
//                    └──► END                        │
//                    ◄────────────────────────────────┘

const agentGraph = new StateGraph(MessagesAnnotation)
  .addNode("llmCall", llmCall)
  .addNode("tools", toolNode)
  .addEdge(START, "llmCall")
  .addConditionalEdges("llmCall", shouldContinue, {
    tools: "tools",
    [END]: END,
  })
  .addEdge("tools", "llmCall") // after running tools, go back to LLM
  .compile();

// ─── 6. RUN IT ───────────────────────────────────────────────────────────────

async function runQuery(question: string) {
  console.log(`\n${"─".repeat(50)}`);
  console.log(`Question: ${question}`);
  console.log("─".repeat(50));

  // graph.stream() yields each step as it completes, so you can watch the loop
  const stream = await agentGraph.stream({
    messages: [{ role: "user", content: question }],
  });

  let finalAnswer = "";

  for await (const step of stream) {
    const [nodeName, nodeOutput] = Object.entries(step)[0];

    if (nodeName === "llmCall") {
      const lastMsg = (nodeOutput as typeof MessagesAnnotation.State).messages.at(-1) as AIMessage;
      if (!lastMsg.tool_calls?.length) {
        finalAnswer = String(lastMsg.content);
      }
    }
  }

  console.log(`\nAnswer: ${finalAnswer}`);
}

async function main() {
  await runQuery("What is 42 + 58?");
  await runQuery("If I buy 7 items at $12 each, what's the total? (hint: use multiply)");
  await runQuery("What's the weather like in Tokyo?");
  await runQuery("What is the capital of France?"); // no tool needed
}

main().catch(console.error);

/**
 * Example 1: Simple Graph (no LLM)
 *
 * This demonstrates the core LangGraph concepts using plain functions,
 * so you can see how the plumbing works without worrying about AI calls.
 *
 * Core concepts covered:
 *  - State  : a typed object that flows through the graph
 *  - Nodes  : functions that read state and return updates
 *  - Edges  : connections between nodes (fixed or conditional)
 *  - Reducer: how state fields merge when a node updates them
 */

import { Annotation, END, START, StateGraph } from "@langchain/langgraph";

// ─── 1. STATE ────────────────────────────────────────────────────────────────
//
// State is defined with Annotation.Root(). Every key is a "channel".
// A channel without a reducer simply overwrites the previous value.
// A channel WITH a reducer decides how new values are merged in.

const OrderAnnotation = Annotation.Root({
  // Plain channel — new value replaces old
  item: Annotation<string>,
  quantity: Annotation<number>,

  // Accumulator channel — each update ADDS to the running total
  totalPrice: Annotation<number>({
    reducer: (current, update) => current + update,
    default: () => 0,
  }),

  // Log channel — each update APPENDS a new entry to the array
  log: Annotation<string[]>({
    reducer: (current, update) => [...current, ...update],
    default: () => [],
  }),

  // Final summary string
  summary: Annotation<string>,
});

// Convenience type alias so we don't have to type the long form everywhere
type OrderState = typeof OrderAnnotation.State;

// ─── 2. NODES ────────────────────────────────────────────────────────────────
//
// Nodes are plain (async) functions.
// They receive the *full* current state and return a *partial* update.
// You only return the fields you want to change.

function validateOrder(state: OrderState) {
  console.log(`[validateOrder] item="${state.item}", qty=${state.quantity}`);

  if (state.quantity <= 0) {
    throw new Error("Quantity must be positive");
  }

  return {
    log: [`✓ Order validated: ${state.quantity}x ${state.item}`],
  };
}

function calculatePrice(state: OrderState) {
  const pricePerUnit = 9.99;
  const lineTotal = state.quantity * pricePerUnit;

  console.log(`[calculatePrice] ${state.quantity} × $${pricePerUnit} = $${lineTotal}`);

  return {
    totalPrice: lineTotal, // reducer adds this to the running total
    log: [`✓ Price calculated: $${lineTotal.toFixed(2)}`],
  };
}

function applyDiscount(state: OrderState) {
  const discount = state.quantity >= 5 ? 0.1 : 0; // 10% discount for 5+

  if (discount > 0) {
    const discountAmount = state.totalPrice * discount;
    console.log(`[applyDiscount] Applying ${discount * 100}% discount: -$${discountAmount.toFixed(2)}`);

    return {
      totalPrice: -discountAmount, // reducer SUBTRACTS by adding a negative
      log: [`✓ Discount applied: -$${discountAmount.toFixed(2)} (10% for qty ≥ 5)`],
    };
  }

  console.log("[applyDiscount] No discount applicable");
  return { log: ["✓ No discount applicable"] };
}

function buildSummary(state: OrderState) {
  const summary = [
    `Order Summary`,
    `  Item    : ${state.item}`,
    `  Qty     : ${state.quantity}`,
    `  Total   : $${state.totalPrice.toFixed(2)}`,
  ].join("\n");

  return { summary };
}

// ─── 3. ROUTING FUNCTION (for conditional edges) ─────────────────────────────
//
// Returns a string that maps to the name of the next node.
// This is how you create if/else branching in a graph.

function routeAfterValidation(state: OrderState): "calculatePrice" | "buildSummary" {
  // If the item name contains "gift" we skip pricing (it's free!)
  if (state.item.toLowerCase().includes("gift")) {
    console.log("[route] Gift item detected → skipping price calculation");
    return "buildSummary";
  }
  return "calculatePrice";
}

// ─── 4. BUILD THE GRAPH ───────────────────────────────────────────────────────
//
//  START → validateOrder → (conditional) → calculatePrice → applyDiscount → buildSummary → END
//                                      ↘ buildSummary (for gifts)          ↗

const orderGraph = new StateGraph(OrderAnnotation)
  .addNode("validateOrder", validateOrder)
  .addNode("calculatePrice", calculatePrice)
  .addNode("applyDiscount", applyDiscount)
  .addNode("buildSummary", buildSummary)

  // Fixed edge: always go from START to validateOrder
  .addEdge(START, "validateOrder")

  // Conditional edge: routing function decides what comes after validateOrder
  .addConditionalEdges("validateOrder", routeAfterValidation, {
    calculatePrice: "calculatePrice",
    buildSummary: "buildSummary",
  })

  // Fixed edges for the normal pricing path
  .addEdge("calculatePrice", "applyDiscount")
  .addEdge("applyDiscount", "buildSummary")

  // Always end after summary
  .addEdge("buildSummary", END)

  // compile() locks the graph and makes it executable
  .compile();

// ─── 5. RUN IT ───────────────────────────────────────────────────────────────

async function main() {
  console.log("═══════════════════════════════════════");
  console.log(" Run 1: Normal order (3 units)");
  console.log("═══════════════════════════════════════");

  const result1 = await orderGraph.invoke({
    item: "Widget",
    quantity: 3,
  });

  console.log("\nFinal state:");
  console.log(result1.summary);
  console.log("\nAudit log:", result1.log);

  console.log("\n═══════════════════════════════════════");
  console.log(" Run 2: Bulk order (10 units) → discount");
  console.log("═══════════════════════════════════════");

  const result2 = await orderGraph.invoke({
    item: "Gadget",
    quantity: 10,
  });

  console.log("\nFinal state:");
  console.log(result2.summary);
  console.log("\nAudit log:", result2.log);

  console.log("\n═══════════════════════════════════════");
  console.log(" Run 3: Gift item → skips pricing node");
  console.log("═══════════════════════════════════════");

  const result3 = await orderGraph.invoke({
    item: "Gift Card",
    quantity: 1,
  });

  console.log("\nFinal state:");
  console.log(result3.summary);
  console.log("\nAudit log:", result3.log);
}

main().catch(console.error);

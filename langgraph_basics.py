from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage
from typing import TypedDict, List
from dotenv import load_dotenv
import os

load_dotenv()

# Connect to Groq LLM
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)

# ─────────────────────────────────────────
# WHAT IS STATE?
# State is the shared notebook that travels
# through every node in the graph.
# Every node reads from it and writes to it.
# ─────────────────────────────────────────

class State(TypedDict):
    # This is our state — like a form with fields
    user_input: str        # the user's original question
    llm_response: str      # the LLM's reply
    is_good: bool          # is the response good enough?
    retry_count: int       # how many times have we retried?
    final_answer: str      # the final answer we return
"""

# ─────────────────────────────────────────
# EXPERIMENT 1: Simple 2-Node Graph
# Node 1: Takes input
# Node 2: Generates response
# ─────────────────────────────────────────

print("=== EXPERIMENT 1: Simple 2-Node Graph ===\n")

# --- Define Nodes ---

def node_take_input(state: State) -> State:
    # This node just prints what it received
    # In a real app this might clean or validate input
    print(f"  [Node 1] Received question: {state['user_input']}")
    return state  # pass state forward unchanged

def node_generate_response(state: State) -> State:
    print(f"  [Node 2] Generating response...")

    # Call the LLM
    messages = [HumanMessage(content=state["user_input"])]
    response = llm.invoke(messages)

    # Save the response into state
    state["llm_response"] = response.content
    print(f"  [Node 2] Got response!")
    return state

# --- Build the Graph ---

# Step 1: Create a graph that uses our State
graph1 = StateGraph(State)

# Step 2: Add nodes to the graph
graph1.add_node("take_input", node_take_input)
graph1.add_node("generate_response", node_generate_response)

# Step 3: Add edges — define the flow
graph1.set_entry_point("take_input")           # start here
graph1.add_edge("take_input", "generate_response")  # then go here
graph1.add_edge("generate_response", END)      # then finish

# Step 4: Compile the graph — makes it ready to run
app1 = graph1.compile()

# --- Run the Graph ---

# Initial state — we fill in what we know at the start
initial_state = {
    "user_input": "What is Python programming language? Answer in 2 sentences.",
    "llm_response": "",
    "is_good": False,
    "retry_count": 0,
    "final_answer": ""
}

result1 = app1.invoke(initial_state)
print(f"\nFinal Response: {result1['llm_response']}")

# ─────────────────────────────────────────
# EXPERIMENT 2: Conditional Edge
# Node 1: Generate response
# Node 2: Check if response is long enough
# If yes → End
# If no  → Regenerate (loop back)
# ─────────────────────────────────────────

print("\n=== EXPERIMENT 2: Conditional Edge + Loop ===\n")

def node_generate(state: State) -> State:
    print(f"  [Generate Node] Attempt number: {state['retry_count'] + 1}")

    messages = [HumanMessage(content=state["user_input"])]
    response = llm.invoke(messages)

    state["llm_response"] = response.content
    state["retry_count"] += 1  # count how many times we tried
    return state

def node_check_quality(state: State) -> State:
    # Simple quality check — is the response longer than 100 characters?
    response_length = len(state["llm_response"])
    print(f"  [Check Node] Response length: {response_length} characters")

    if response_length > 500:
        state["is_good"] = True
        state["final_answer"] = state["llm_response"]
        print(f"  [Check Node] Quality check PASSED ✅")
    else:
        state["is_good"] = False
        print(f"  [Check Node] Quality check FAILED ❌ — will retry")

    return state

def decide_next_step(state: State) -> str:
    # This function decides which node to go to next
    # It returns the NAME of the next node as a string

    if state["is_good"]:
        return "end"               # go to END
    elif state["retry_count"] >= 3:
        # safety net — don't loop forever
        print("  [Decision] Max retries reached. Stopping.")
        return "end"
    else:
        return "generate"          # loop back to generate node

# --- Build the Graph ---

graph2 = StateGraph(State)

graph2.add_node("generate", node_generate)
graph2.add_node("check_quality", node_check_quality)

graph2.set_entry_point("generate")
graph2.add_edge("generate", "check_quality")

# Conditional edge — goes to different nodes based on decide_next_step
graph2.add_conditional_edges(
    "check_quality",       # from this node
    decide_next_step,      # call this function to decide
    {
        "generate": "generate",   # if function returns "generate" → go to generate node
        "end": END                # if function returns "end" → finish
    }
)

app2 = graph2.compile()

initial_state2 = {
    "user_input": "Explain what artificial intelligence is in detail.",
    "llm_response": "",
    "is_good": False,
    "retry_count": 0,
    "final_answer": ""
}

result2 = app2.invoke(initial_state2)
print(f"\nFinal Answer (first 200 chars): {result2['final_answer'][:200]}...")
print(f"Total attempts: {result2['retry_count']}")

"""

# ─────────────────────────────────────────
# EXPERIMENT 3: 3-Node Pipeline
# A simple research assistant
# Node 1: Understand the question
# Node 2: Generate a detailed answer
# Node 3: Summarize the answer simply
# ─────────────────────────────────────────

print("\n=== EXPERIMENT 3: 3-Node Research Assistant ===\n")

def node_understand(state: State) -> State:
    print("  [Node 1: Understand] Analyzing the question...")

    messages = [HumanMessage(
        content=f"Rewrite this question in a clearer, more detailed way: {state['user_input']}"
    )]
    response = llm.invoke(messages)
    state["user_input"] = response.content  # update question in state
    print(f"  [Node 1] Refined question ready")
    return state

def node_answer(state: State) -> State:
    print("  [Node 2: Answer] Generating detailed answer...")

    messages = [HumanMessage(content=state["user_input"])]
    response = llm.invoke(messages)
    state["llm_response"] = response.content
    print(f"  [Node 2] Detailed answer ready")
    return state

def node_summarize(state: State) -> State:
    print("  [Node 3: Summarize] Creating simple summary...")

    messages = [HumanMessage(
        content=f"Summarize this in 2 simple sentences a beginner can understand:\n\n{state['llm_response']}"
    )]
    response = llm.invoke(messages)
    state["final_answer"] = response.content
    print(f"  [Node 3] Summary ready")
    return state

# --- Build the Graph ---

graph3 = StateGraph(State)

graph3.add_node("understand", node_understand)
graph3.add_node("answer", node_answer)
graph3.add_node("summarize", node_summarize)

graph3.set_entry_point("understand")
graph3.add_edge("understand", "answer")
graph3.add_edge("answer", "summarize")
graph3.add_edge("summarize", END)

app3 = graph3.compile()

initial_state3 = {
    "user_input": "What is machine learning?",
    "llm_response": "",
    "is_good": False,
    "retry_count": 0,
    "final_answer": ""
}

result3 = app3.invoke(initial_state3)
print(f"\nFinal Simple Answer: {result3['final_answer']}")



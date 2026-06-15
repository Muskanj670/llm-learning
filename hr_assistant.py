from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from sentence_transformers import SentenceTransformer
from typing import TypedDict
from groq import Groq
import chromadb
import fitz  # pymupdf
from dotenv import load_dotenv
import os

load_dotenv()

# ─────────────────────────────────────────
# SETUP
# ─────────────────────────────────────────

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)

print("Loading embedding model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model ready!\n")

chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="moptra_docs")

# ─────────────────────────────────────────
# PDF READING AND CHUNKING
# ─────────────────────────────────────────

def load_pdf(file_path: str) -> str:
    """Read all text from a PDF file"""
    doc = fitz.open(file_path)
    full_text = ""
    for page_num in range(len(doc)):
        page = doc[page_num]
        full_text += page.get_text()
    doc.close()
    return full_text

def chunk_text(text: str, chunk_size: int = 300) -> list:
    """Split text into small chunks"""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    chunks = []
    current_chunk = ""

    for line in lines:
        if len(current_chunk) + len(line) < chunk_size:
            current_chunk += " " + line
        else:
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
            current_chunk = line

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks

def index_pdf(file_path: str, source_name: str, start_id: int) -> int:
    """Read PDF, chunk it, embed it, store in vector db"""
    print(f"Reading: {file_path}")
    raw_text = load_pdf(file_path)
    chunks = chunk_text(raw_text)
    print(f"  Created {len(chunks)} chunks")

    doc_vectors = embedding_model.encode(chunks)

    for i, (chunk, vector) in enumerate(zip(chunks, doc_vectors)):
        collection.add(
            ids=[str(start_id + i)],
            embeddings=[vector.tolist()],
            documents=[chunk],
            metadatas=[{"source": source_name}]  # track which file each chunk came from
        )

    print(f"  Indexed {len(chunks)} chunks from {source_name}\n")
    return start_id + len(chunks)  # return next available id

# ─────────────────────────────────────────
# INDEX ALL 3 COMPANY PDFs
# ─────────────────────────────────────────

print("=" * 50)
print("INDEXING MOPTRA COMPANY DOCUMENTS")
print("=" * 50 + "\n")

next_id = 0
next_id = index_pdf("Leave_Policy_2026.pdf", "Leave Policy", next_id)
next_id = index_pdf("Moptra holiday calendar 2026 (1).pdf", "Holiday Calendar", next_id)
next_id = index_pdf("Insurance details of coverage.pdf", "Insurance Coverage", next_id)

print(f"Total chunks indexed: {next_id}")
print("All documents ready!\n")

# ─────────────────────────────────────────
# STATE
# ─────────────────────────────────────────

class State(TypedDict):
    user_question: str
    question_type: str
    retrieved_chunks: list
    sources_used: list
    draft_answer: str
    is_answer_good: bool
    retry_count: int
    final_answer: str

# ─────────────────────────────────────────
# NODES
# ─────────────────────────────────────────

def node_classify(state: State) -> State:
    print("\n[Node 1: Classify] Checking question type...")

    response = llm.invoke([HumanMessage(
        content=f"""Is this question related to HR topics like leaves, holidays, 
        insurance, attendance, salary, or company policies?
        Answer with ONLY one word: 'hr_related' or 'not_hr_related'
        
        Question: {state['user_question']}"""
    )])

    answer = response.content.strip().lower()
    state["question_type"] = "not_hr_related" if "not_hr" in answer else "hr_related"
    print(f"[Node 1: Classify] Type: {state['question_type']}")
    return state

def node_retrieve(state: State) -> State:
    print("[Node 2: Retrieve] Searching company documents...")

    query_vector = embedding_model.encode(state["user_question"])

    results = collection.query(
        query_embeddings=[query_vector.tolist()],
        n_results=4
    )

    state["retrieved_chunks"] = results["documents"][0]

    # track which documents were used
    sources = list(set([m["source"] for m in results["metadatas"][0]]))
    state["sources_used"] = sources

    print(f"[Node 2: Retrieve] Found {len(state['retrieved_chunks'])} chunks")
    print(f"[Node 2: Retrieve] Sources: {sources}")
    return state

def node_generate(state: State) -> State:
    print("[Node 3: Generate] Generating answer...")

    context = "\n".join([f"- {chunk}" for chunk in state["retrieved_chunks"]])

    prompt = f"""You are a helpful HR assistant for Moptra Infotech.
Answer the employee's question based ONLY on the company document context below.
Be clear, friendly, and specific. Include relevant numbers and dates when available.
If the answer is not in the context, say exactly: "I don't have that information in our company documents."

Company Document Context:
{context}

Employee Question: {state['user_question']}

Answer:"""

    response = llm.invoke([HumanMessage(content=prompt)])
    state["draft_answer"] = response.content
    state["retry_count"] += 1
    print(f"[Node 3: Generate] Done (attempt {state['retry_count']})")
    return state

def node_validate(state: State) -> State:
    print("[Node 4: Validate] Checking answer quality...")

    answer = state["draft_answer"]

    if len(answer.strip()) < 20:
        state["is_answer_good"] = False
        print("[Node 4: Validate] Too short — retrying ❌")
    else:
        state["is_answer_good"] = True
        state["final_answer"] = answer
        print("[Node 4: Validate] Quality passed ✅")

    return state

def node_not_hr(state: State) -> State:
    state["final_answer"] = "I'm Moptra's HR assistant and can only answer questions about leaves, holidays, insurance, and company policies. Please ask an HR related question!"
    print("[Node: Not HR] Question not HR related")
    return state

# ─────────────────────────────────────────
# CONDITIONAL EDGES
# ─────────────────────────────────────────

def decide_after_classify(state: State) -> str:
    return "retrieve" if state["question_type"] == "hr_related" else "not_hr"

def decide_after_validate(state: State) -> str:
    if state["is_answer_good"]:
        return "end"
    elif state["retry_count"] >= 3:
        state["final_answer"] = "I'm sorry, I couldn't generate a proper answer. Please contact HR directly."
        return "end"
    else:
        return "generate"

# ─────────────────────────────────────────
# BUILD THE GRAPH
# ─────────────────────────────────────────

graph = StateGraph(State)

graph.add_node("classify", node_classify)
graph.add_node("retrieve", node_retrieve)
graph.add_node("generate", node_generate)
graph.add_node("validate", node_validate)
graph.add_node("not_hr", node_not_hr)

graph.set_entry_point("classify")

graph.add_conditional_edges("classify", decide_after_classify,
    {"retrieve": "retrieve", "not_hr": "not_hr"})

graph.add_edge("retrieve", "generate")
graph.add_edge("generate", "validate")

graph.add_conditional_edges("validate", decide_after_validate,
    {"end": END, "generate": "generate"})

graph.add_edge("not_hr", END)

app = graph.compile()

# ─────────────────────────────────────────
# STREAMING RESPONSE
# ─────────────────────────────────────────

def stream_answer(state: dict):
    print("\n" + "=" * 50)
    print("MOPTRA HR ASSISTANT:")
    print("=" * 50)

    words = state["final_answer"].split(" ")
    import time
    for word in words:
        print(word, end=" ", flush=True)
        time.sleep(0.04)

    # show sources used
    if state.get("sources_used"):
        print(f"\n\n📄 Source documents: {', '.join(state['sources_used'])}")

    print("\n" + "=" * 50)

# ─────────────────────────────────────────
# ASK FUNCTION
# ─────────────────────────────────────────

def ask(question: str):
    print(f"\n{'=' * 50}")
    print(f"QUESTION: {question}")
    print("=" * 50)

    result = app.invoke({
        "user_question": question,
        "question_type": "",
        "retrieved_chunks": [],
        "sources_used": [],
        "draft_answer": "",
        "is_answer_good": False,
        "retry_count": 0,
        "final_answer": ""
    })

    stream_answer(result)

# ─────────────────────────────────────────
# TEST WITH REAL COMPANY QUESTIONS
# ─────────────────────────────────────────

print("\n\n" + "=" * 50)
print("TESTING WITH REAL MOPTRA QUESTIONS")
print("=" * 50)

while True:
    question = input("Ask Your Question: ")
    ask(question)
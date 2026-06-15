from groq import Groq
from sentence_transformers import SentenceTransformer
from Custom_db import VectorDB          # Our custom DB
from dotenv import load_dotenv
import os

load_dotenv()

# ─────────────────────────────────────────
# SETUP
# ─────────────────────────────────────────

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "llama-3.3-70b-versatile"
DB_FILE = "mydb.json"

print("Loading embedding model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model loaded!\n")

# Initializing DB
db = VectorDB()

# ─────────────────────────────────────────
# STEP 1: INDEXING
# Documents → Vectors → Custom DB Store
# ─────────────────────────────────────────

def index_documents():
    if db.load(DB_FILE):
        print("DB already exists! Re-indexing skip kar rahe hain.\n")
        db.info()
        return

    print("=== INDEXING DOCUMENTS ===\n")

    documents = [
        "Employees are entitled to 12 sick leaves per year. Sick leaves cannot be carried forward.",
        "The office working hours are 9am to 6pm Monday to Friday. Saturday and Sunday are holidays.",
        "Salary is credited on the 1st of every month. If 1st is a holiday, it is credited on the previous working day.",
        "All employees must complete a mandatory safety training within their first 30 days of joining.",
        "Work from home is allowed for a maximum of 2 days per week with manager approval.",
        "Python is a popular programming language known for its simple and readable syntax.",
        "Machine learning is a subset of artificial intelligence that learns patterns from data.",
        "The company headquarters is located in Bangalore. There are branch offices in Mumbai and Delhi.",
    ]

    print(f"Total documents: {len(documents)}")
    print("Converting documents to vectors...\n")

    doc_vectors = embedding_model.encode(documents, show_progress_bar=True)

    print("\nStoring in VectorDB...")
    for i, (doc, vector) in enumerate(zip(documents, doc_vectors)):
        db.add(
            id=str(i),
            text=doc,
            vector=vector.tolist()
        )
        print(f"  [{i+1}/{len(documents)}] {doc[:60]}...")

    db.save(DB_FILE)
    db.info()


# ─────────────────────────────────────────
# STEP 2: RETRIEVAL
# Query → Embed → DB Search → Top-k chunks
# ─────────────────────────────────────────

def retrieve(query: str, top_k: int = 2) -> list[str]:
   
    query_vector = embedding_model.encode(query).tolist()
    results = db.search(query_vector, top_k=top_k)
    return [r["text"] for r in results]


# ─────────────────────────────────────────
# STEP 3: GENERATION
# Context + Question → LLM → Answer
# ─────────────────────────────────────────

def generate_answer(question: str, context_chunks: list[str]) -> str:
    context = "\n".join([f"- {chunk}" for chunk in context_chunks])

    prompt = f"""You are a helpful HR assistant for a company.
Answer the question based ONLY on the context provided below.
If the answer is not in the context, say "I don't have that information."
Keep the answer concise and clear.

Context:
{context}

Question: {question}

Answer:"""

    response = groq_client.chat.completions.create(
        model=MODEL,
        max_tokens=200,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content.strip()


# ─────────────────────────────────────────
# FULL RAG PIPELINE
# ─────────────────────────────────────────

def ask(question: str):
    """
    Complete RAG pipeline:
    Question → Retrieve → Generate → Print Answer
    """
    print(f"\n{'─'*50}")
    print(f"❓ Question: {question}")

    # Step 1: Retrieve
    relevant_chunks = retrieve(question, top_k=2)
    print(f"\n📄 Retrieved {len(relevant_chunks)} relevant chunk(s):")
    for i, chunk in enumerate(relevant_chunks, 1):
        print(f"   {i}. {chunk[:70]}...")

    # Step 2: Generate
    answer = generate_answer(question, relevant_chunks)
    print(f"\n✅ Answer: {answer}")
    print(f"{'─'*50}")

    return answer


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

if __name__ == "__main__":
    index_documents()

    print("\n=== RAG CHATBOT READY ===")
    print("Type 'quit' to exit | Type 'info' to see DB status\n")

    while True:
        user_question = input("Ask your question: ").strip()

        if not user_question:
            continue

        if user_question.lower() == "quit":
            print("Goodbye!")
            break

        if user_question.lower() == "info":
            db.info()
            continue

        ask(user_question)
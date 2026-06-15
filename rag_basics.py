from groq import Groq
from sentence_transformers import SentenceTransformer
import chromadb
from dotenv import load_dotenv
import os

load_dotenv()

# ─────────────────────────────────────────
# SETUP
# ─────────────────────────────────────────

# Groq LLM client
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "llama-3.3-70b-versatile"

# Embedding model — runs locally, no API key needed
# This converts text into vectors
print("Loading embedding model... (first time may take a minute)")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model loaded!\n")

# Chroma vector database — runs locally on your laptop
chroma_client = chromadb.Client()


# A collection is like a table in a normal database
# It stores our chunks and their vectors
collection = chroma_client.create_collection(name="company_docs")

# ─────────────────────────────────────────
# EXPERIMENT 1: Understanding Embeddings
# Let's see what a vector actually looks like
# ─────────────────────────────────────────

"""
print("=== EXPERIMENT 1: See What an Embedding Looks Like ===\n")

sample_texts = [
    "dog",
    "puppy",
    "car"
]

for text in sample_texts:
    vector = embedding_model.encode(text)
    print(f"Text: '{text}'")
    print(f"Vector length: {len(vector)} dimensions")
    print(f"First 5 numbers: {vector[:5]}")
    print()
"""
# ─────────────────────────────────────────
# EXPERIMENT 2: Similarity Between Texts
# dog vs puppy should be more similar
# than dog vs car
# ─────────────────────────────────────────

"""
print("=== EXPERIMENT 2: Similarity Scores ===\n")

from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

texts = ["dog", "puppy", "car", "automobile"]

# get embeddings for all texts
vectors = embedding_model.encode(texts)

# compare each pair
pairs = [
    ("dog", "puppy", 0, 1),
    ("dog", "car", 0, 2),
    ("car", "automobile", 2, 3),
]

for text1, text2, idx1, idx2 in pairs:
    score = cosine_similarity([vectors[idx1]], [vectors[idx2]])[0][0]
    print(f"Similarity between '{text1}' and '{text2}': {round(score, 4)}")

print("\nNotice: dog-puppy score is HIGH, dog-car score is LOW, car-automobile is HIGH!")"""

# ─────────────────────────────────────────
# EXPERIMENT 3: Store Documents in Vector DB
# This is the INDEXING phase of RAG
# ─────────────────────────────────────────

print("\n=== EXPERIMENT 3: Indexing Documents into Vector DB ===\n")

# These are our "company documents"
# In a real project these would come from PDF files, Word docs etc.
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

# print(f"Total documents to index: {len(documents)}\n")

# Embed all documents
# print("Converting documents to vectors...")
doc_vectors = embedding_model.encode(documents)

# Store in Chroma
for i, (doc, vector) in enumerate(zip(documents, doc_vectors)):
    collection.add(
        ids=[str(i)],                    # unique id for each chunk
        embeddings=[vector.tolist()],    # the vector
        documents=[doc]                  # the original text
    )
    # print(f"  Stored chunk {i+1}: {doc[:50]}...")

print(f"\nAll {len(documents)} documents stored in vector database!")

# ─────────────────────────────────────────
# EXPERIMENT 4: Search the Vector DB
# This is the RETRIEVAL phase of RAG
# ─────────────────────────────────────────

print("\n=== EXPERIMENT 4: Searching Vector DB ===\n")

def search_documents(query, top_k=3):
    # convert query to vector
    query_vector = embedding_model.encode(query)

    # search vector db for most similar chunks
    results = collection.query(
        query_embeddings=[query_vector.tolist()],
        n_results=top_k  # return top 3 most similar chunks
    )

    return results["documents"][0]  # return the text of matching chunks

# Test some searches
# queries = [
#     "How many sick leaves do I get?",
#     "What are the office timings?",
#     "Can I work from home?",
# ]

# for query in queries:
#     print(f"Query: '{query}'")
#     results = search_documents(query)
#     print("Top matching chunks:")
#     for i, chunk in enumerate(results):
#         print(f"  {i+1}. {chunk}")
#     print()

# ─────────────────────────────────────────
# EXPERIMENT 5: Full RAG Pipeline
# Retrieval + Generation together
# This is the complete RAG system!
# ─────────────────────────────────────────

print("\n=== EXPERIMENT 5: Full RAG Pipeline ===\n")

def ask_question(user_question):
    print(f"Question: {user_question}")

    # STEP 1: Retrieve relevant chunks
    relevant_chunks = search_documents(user_question, top_k=1)
    # print(f"Retrieved {len(relevant_chunks)} relevant chunks")

    # STEP 2: Build the prompt with context
    context = "\n".join([f"- {chunk}" for chunk in relevant_chunks])

    prompt = f"""You are a helpful HR assistant. 
    Answer the question based ONLY on the context provided below.
    If the answer is not in the context, say "I don't have that information."

    Context:{context}

    Question: {user_question}

    Answer:"""

    # STEP 3: Send to LLM and get answer
    response = groq_client.chat.completions.create(
        model=MODEL,
        max_tokens=200,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    answer = response.choices[0].message.content
    print(f"Answer: {answer}")
    print()
    return answer

# Ask questions about our documents
# ask_question("How many sick leaves do I get per year?")
# ask_question("When does salary get credited?")
# ask_question("How many days can I work from home?")
# ask_question("What is the capital of France?")  # not in documents — should say "I don't have that information"

while (True):
    user_question = input("Ask your question: ")
    ask_question(user_question)
    cont = input("Type y/Y to continue else n/N: ")
    if cont != "Y" or cont != "y":
        break
    
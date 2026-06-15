from groq import Groq
from dotenv import load_dotenv
import os

# Load API key from .env file
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

# Create client
client = Groq(api_key=api_key)

# Free model on Groq
MODEL = "llama-3.3-70b-versatile"

# ─────────────────────────────────────────
# EXPERIMENT 1: Basic API Call
# ─────────────────────────────────────────

print("=== EXPERIMENT 1: Basic API Call ===\n")

response = client.chat.completions.create(
    model=MODEL,
    max_tokens=200,
    messages=[
        {"role": "user", "content": "What is photosynthesis? Answer in 2 sentences."}
    ]
)

print("Reply:", response.choices[0].message.content)
print("Stop Reason:", response.choices[0].finish_reason)
print("Input Tokens:", response.usage.prompt_tokens)
print("Output Tokens:", response.usage.completion_tokens)

# ─────────────────────────────────────────
# EXPERIMENT 2: System Prompt
# ─────────────────────────────────────────

print("\n=== EXPERIMENT 2: System Prompt ===\n")

response2 = client.chat.completions.create(
    model=MODEL,
    max_tokens=200,
    messages=[
        {
            "role": "system",
            "content": "You are a teacher who explains everything using a cricket analogy."
        },
        {
            "role": "user",
            "content": "What is an API?"
        }
    ]
)

print("Reply:", response2.choices[0].message.content)

# ─────────────────────────────────────────
# EXPERIMENT 3: Temperature Effect
# ─────────────────────────────────────────

print("\n=== EXPERIMENT 3: Temperature Effect ===\n")

question = "Give me a creative name for a tea shop. Just the name, nothing else."

for temp in [0.0, 0.7, 1.5]:
    response3 = client.chat.completions.create(
        model=MODEL,
        max_tokens=50,
        temperature=temp,
        messages=[
            {"role": "user", "content": question}
        ]
    )
    print(f"Temperature {temp}: {response3.choices[0].message.content.strip()}")

# ─────────────────────────────────────────
# EXPERIMENT 4: Multi-turn Conversation
# ─────────────────────────────────────────

print("\n=== EXPERIMENT 4: Multi-turn Conversation ===\n")

conversation_history = []

def chat_with_groq(user_message):
    conversation_history.append({
        "role": "user",
        "content": user_message
    })

    response4 = client.chat.completions.create(
        model=MODEL,
        max_tokens=200,
        messages=conversation_history
    )

    assistant_reply = response4.choices[0].message.content

    conversation_history.append({
        "role": "assistant",
        "content": assistant_reply
    })

    return assistant_reply

reply1 = chat_with_groq("My name is Muskan and I am learning Python.")
print(f"Turn 1 - LLM: {reply1}")

reply2 = chat_with_groq("What is my name?")
print(f"Turn 2 - LLM: {reply2}")

reply3 = chat_with_groq("What am I learning?")
print(f"Turn 3 - LLM: {reply3}")

# ─────────────────────────────────────────
# EXPERIMENT 5: max_tokens cutoff
# ─────────────────────────────────────────

print("\n=== EXPERIMENT 5: max_tokens Cutoff ===\n")

response5 = client.chat.completions.create(
    model=MODEL,
    max_tokens=10,
    messages=[
        {"role": "user", "content": "Explain the history of India in detail."}
    ]
)

print("Reply (cut off):", response5.choices[0].message.content)
print("Stop Reason:", response5.choices[0].finish_reason)
# "stop" = finished naturally
# "length" = hit max_tokens limit and was cut off
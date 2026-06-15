from groq import Groq
from dotenv import load_dotenv
import os
import time

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=api_key)

MODEL = "llama-3.3-70b-versatile"

# ─────────────────────────────────────────
# EXPERIMENT 1: Normal Response (No Streaming)
# See how it feels — waits then dumps everything
# ─────────────────────────────────────────

print("=== EXPERIMENT 1: Without Streaming ===\n")

start_time = time.time()  # record start time

response = client.chat.completions.create(
    model=MODEL,
    max_tokens=200,
    messages=[
        {"role": "user", "content": "Explain what the internet is in simple words."}
    ]
    # notice: no stream=True here
)

end_time = time.time()  # record end time

print(response.choices[0].message.content)
print(f"\n--- Waited {round(end_time - start_time, 2)} seconds for full response ---")

# ─────────────────────────────────────────
# EXPERIMENT 2: With Streaming
# Watch words appear one by one in real time
# ─────────────────────────────────────────

print("\n=== EXPERIMENT 2: With Streaming ===\n")

# stream=True is the only change needed
stream = client.chat.completions.create(
    model=MODEL,
    max_tokens=200,
    stream=True,  # this turns on streaming
    messages=[
        {"role": "user", "content": "Explain what the internet is in simple words."}
    ]
)

# loop through each chunk as it arrives
for chunk in stream:

    # each chunk has a delta — delta means "the new piece"
    # delta.content is the actual text in this chunk
    # it can sometimes be None so we check first
    if chunk.choices[0].delta.content is not None:
        print(chunk.choices[0].delta.content, end="", flush=True)
        # end=""  means don't add a new line after each chunk
        # flush=True means print immediately without waiting

print("\n\n--- Streaming complete ---")

# ─────────────────────────────────────────
# EXPERIMENT 3: Streaming a longer response
# More visible effect with longer text
# ─────────────────────────────────────────

print("\n=== EXPERIMENT 3: Streaming a Longer Response ===\n")

stream2 = client.chat.completions.create(
    model=MODEL,
    max_tokens=400,
    stream=True,
    messages=[
        {"role": "user", "content": "Tell me a short story about a robot who learns to cook."}
    ]
)

full_response = ""  # we will collect all chunks into this

for chunk in stream2:
    if chunk.choices[0].delta.content is not None:
        piece = chunk.choices[0].delta.content

        # print each piece immediately as it arrives
        print(piece, end="", flush=True)

        # also collect it so we can use the full text later
        full_response += piece

print("\n\n--- Story complete ---")
print(f"Total characters received: {len(full_response)}")

# ─────────────────────────────────────────
# EXPERIMENT 4: Streaming with conversation history
# ─────────────────────────────────────────

print("\n=== EXPERIMENT 4: Streaming with Multi-turn Chat ===\n")

conversation_history = []

def stream_chat(user_message):
    # add user message to history
    conversation_history.append({
        "role": "user",
        "content": user_message
    })

    print(f"You: {user_message}")
    print("LLM: ", end="", flush=True)

    # create streaming request with full history
    stream3 = client.chat.completions.create(
        model=MODEL,
        max_tokens=200,
        stream=True,
        messages=conversation_history
    )

    full_reply = ""

    for chunk in stream3:
        if chunk.choices[0].delta.content is not None:
            piece = chunk.choices[0].delta.content
            print(piece, end="", flush=True)
            full_reply += piece

    print("\n")  # new line after response

    # add full reply to history for next turn
    conversation_history.append({
        "role": "assistant",
        "content": full_reply
    })

    return full_reply

# simulate a conversation with streaming
stream_chat("My name is Muskan and I love Anime.")
stream_chat("What is my name and what do I love?")
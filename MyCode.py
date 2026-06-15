from groq import Groq
from dotenv import load_dotenv
import os
import time

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=api_key)

MODEL = "llama-3.3-70b-versatile"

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

reply1 = chat_with_groq("My name is Aryan and I am learning Python.")
print(f"Turn 1 - LLM: {reply1}")
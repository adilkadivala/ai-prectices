import os
from groq import Groq
from dotenv import load_dotenv


# Mission 1 — System prompts with stream output

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

chat_completion = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    temperature=1.5,
    messages=[
        {
            "role": "system",
            "content": "You are a chatbot for verifying and generating best startup ideas."
        },
        {
            "role": "user",
            "content": input("Hey ! what are you looking for? ")
        },        
    ]
)

data = chat_completion.choices[0].message.content

#stream output

for chunk in data:
    print(chunk, end="", flush=True)    

print("\n\nDone!")


# Mission 2 — Conversation memory
# messages = [
#     {"role": "system", "content": "You are a helpful assistant."}
# ]

# while True:
#     user_input = input("User: ")
#     messages.append({"role": "user", "content": user_input})

#     chat_completion = client.chat.completions.create(
#         model="llama-3.3-70b-versatile",
#         temperature=1.5,
#         messages=messages
#     )

#     assistant_response = chat_completion.choices[0].message.content
#     print(f"Assistant: {assistant_response}")
#     messages.append({"role": "assistant", "content": assistant_response})
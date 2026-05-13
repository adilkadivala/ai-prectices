from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

import os
import chromadb

load_dotenv()
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

### importing files and splitting into chunks

with open("knowledge.txt", "r") as f:
    text = f.read()

chunk = text.split("\n\n")

chunk = [chunk.strip() for chunk in chunk if chunk.strip()]

print(f"total chunks : {len(chunk)}")
print(chunk[0])


# embadding the chunks and storing in chromadb

model = SentenceTransformer("all-MiniLM-L6-v2")
client_db = chromadb.Client()

collection = client_db.create_collection(name="knowledge")

# generating embeddings for each chunk and storing in chromadb

for i, c in enumerate(chunk):
    embedding = model.encode(c).tolist()
    collection.add(
        documents=[c],
        embeddings=[embedding],
        ids=[str(i)],
    )


# query function to retrieve relevant chunks based on user query
def query(q):
    q_embedding = model.encode(q).tolist()
    results = collection.query(
        query_embeddings=[q_embedding],
        n_results=3,
    )
    print("Retrieved chunks:", results["documents"][0])  # ←
    return results["documents"][0]

# Step 4 — Connect to LLM

while True:
    user_question = input("You: ")
    if user_question.lower() == "quit":
        break

    # retrieve relevant chunks
    retrieved = query(user_question)
    context = "\n".join(retrieved)

    # build prompt
    prompt = f"""Context from documents:
{context}

Question: {user_question}

Answer based only on the context above. If the answer is not in the context, say "I don't have that information."
"""

    # call groq — you know this pattern already
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        temperature=0,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    print(f"Assistant: {response.choices[0].message.content}\n")
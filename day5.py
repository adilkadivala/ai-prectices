# job extractor

import os
from groq import Groq
from dotenv import load_dotenv
import json

# Mission 1 — System prompts with stream output

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# chat_completion = client.chat.completions.create(
#     model="llama-3.3-70b-versatile",
#     temperature=0,
#     messages=[
#         {
#             "role": "system",
#             "content": "Looking for a senior Python developer, at least 5 years exp, must know FastAPI and PostgreSQL, on-site in Bangalore, salary up to 120k, Return ONLY valid JSON, no explanation, no markdown, no code blocks, no text, and return me a response including columns (role, experience, remote, budget) only in JSON."
#         },
#         {
#             "role": "user",
#             "content": input("we're hiring for a senior Python developer, at least 5 years exp, must know FastAPI and PostgreSQL, on-site in Bangalore, salary up to 120k ( enter about your experience ):  ")
#         }
#     ]
# )

# try:
#     response = json.loads(chat_completion.choices[0].message.content)
#     print(response)
# except json.JSONDecodeError:
#     print("Invalid JSON response")

tools = [
    {
        "type":"function",
        "function":{
            "name": "get_city_weather",
            "description": "Get weather information for a specific city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The name of the city"
                    },
                    "unit": {
                        "type": "string",
                        "description": "The unit for temperature (celsius or fahrenheit)"
                    }
                },
                "required": ["city", "unit"]
            }
        }
    }
]


response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    temperature=1.5,
    messages=[
        {
            "role": "system",
            "content": "You are a helpful assistant that provides weather information."
        },
        {
            "role": "user",
            "content": input("What's the weather like in New York? : ")
        }
    ],
    tools=tools,
    
    
)



message = response.choices[0].message

if message.tool_calls:
    tool_call = message.tool_calls[0]
    
    function_name = tool_call.function.name
    arguments = json.loads(tool_call.function.arguments)

    print("Function to call:", function_name)
    print("Arguments:", arguments)
else:
    print("Normal response:", message.content)

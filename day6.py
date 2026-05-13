import os
from groq import Groq
import json
from dotenv import load_dotenv



load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))



def calculator(expression:str) -> str:
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return "Invalid expression"



def get_city_weather(city:str) -> str:
    city = city.lower()
    weather_data = {
        "mumbai": "32°C, humid, partly cloudy",
        "delhi": "28°C, clear skies",
        "bangalore": "24°C, light rain",
        "palanpur": "38°C, sunny and dry"
    }
    return weather_data.get(city, "City not found")


def search(query:str) -> str:

    return f"Search results for '{query}': Found 10 relevant articles about {query}. Top result: A comprehensive guide to {query} published recently."


tools = [    {
        "type":"function",
        "function":{
            "name": "calculator",
            "description": "Evaluate a mathematical expression and return the result",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression to evaluate"
                    }  
                },
                "required": ["expression"]
            }
        }
    },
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
                    }  
                },  
                "required": ["city"]
            }
        }
    },
    {
        "type":"function",  
        "function":{
            "name": "search",
            "description": "Search for information on the web based on a query",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to look up information about"
                    }  
                },  
                "required": ["query"]
            }
        }
    }
]

message = [{"role":"system", "content": """You are a helpful AI assistant.

Use tools ONLY when necessary.

- Use calculator ONLY for math
- Use get_city_weather ONLY for weather
- Use search ONLY for complex or unknown queries

For simple/general knowledge questions, answer directly without using tools.
"""}]

while True:
    user_input = input("User: ")
    if user_input.lower() == "quit":
        break
    message.append({"role": "user", "content": user_input})

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        temperature=0.7,  
        messages=message,
        tools=tools,
        tool_choice="auto"
    )

    assistant_message = response.choices[0].message

    if assistant_message.tool_calls:
        message.append(assistant_message)

        tool_call = assistant_message.tool_calls[0]
        tool_name = tool_call.function.name
        tool_args = json.loads(tool_call.function.arguments)

        if tool_name == "calculator":
            result = calculator(**tool_args)
        elif tool_name == "get_city_weather":
            result = get_city_weather(**tool_args)
        elif tool_name == "search":
            result = search(**tool_args)

        message.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": result
        })

        # second call
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            temperature=0.7,
            messages=message,
        )

        assistant_message = response.choices[0].message

    print(f"Assistant: {assistant_message.content}")
    message.append({
            "role": "assistant",
            "content": assistant_message.content })  
    

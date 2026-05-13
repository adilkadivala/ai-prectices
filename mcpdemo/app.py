"""
Simple chat example using MCPAgent's built-in conversational memory.

This Example demonstrates how to use MCPAgent with its built-in conversational
history capabilities for better contextual interactions. 

"""


import asyncio
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from mcp_use import MCPAgent, MCPClient
import os

async def run_memory_chat():
    """
        Run a chat using MCPAgent's built-in conversational memory. 
    """

    load_dotenv()
    os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

    config_file = "browser_mcp.json"

    print("Initializing chat ...")

    client = MCPClient.from_config_file(config_file)
    llm = ChatOpenAI(model="gpt-4o")

    agent = MCPAgent(client=client, llm=llm, max_steps=15, memory_enabled=True)
    
    print("\n ==== Interactive MCP Chat ====")
    print("Type 'exit' or 'quit' to end the chat.\n")
    print("Type 'clear' to clear conversational history.\n")
    print("================================\n")


    try:
        while True:
            user_input = input("\nYou: ")

            if user_input.lower() in ['exit', 'quit']:
                print("Exiting chat. Goodbye!")
                break

            if user_input.lower() == 'clear':
                agent.clear_memory()
                print("Conversational history cleared.")
                continue

            print("\n Assistant: ", end="", flush=True)

            try:
                response = await agent.run(user_input)
                print(response)
            except Exception as e:
                print(f"Error during agent execution: {e}")
    except KeyboardInterrupt:
        print("\nChat interrupted. Goodbye!")

    finally:
        if client and client.session:
            await client.close_all_sessions()
if __name__ == "__main__":
    asyncio.run(run_memory_chat())
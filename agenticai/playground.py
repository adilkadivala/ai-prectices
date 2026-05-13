import openai
import phi.api
from phi.agent import Agent
from phi.model.groq import Groq
from phi.model.openai import OpenAIChat
from phi.tools.yfinance import YFinanceTools
from phi.tools.duckduckgo import DuckDuckGo
from dotenv import load_dotenv

import os
import phi
from phi.playground import Playground, serve_playground_app

load_dotenv()

phi.api = os.getenv("PHI_API_KEY")
print()

# Web search agent
websearch_agent = Agent(
    name="Web Search Agent",
    role="Search the web for information",
    model=Groq(
        id="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY")
    ),
    tools=[DuckDuckGo()],
    instructions=["Always include sources in your answer."],
    show_tool_calls=True,
    markdown=True,
)

# Financial agent
finance_agent = Agent(
    name="Financial AI Agent",
    model=Groq(
        id="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY")
    ),
    tools=[
        YFinanceTools(
            stock_price=True,
            stock_fundamentals=True,
            analyst_recommendations=True,
            company_news=True
        )
    ],
    instructions=["Use table format to present the data."],
    show_tool_calls=True,
    markdown=True,
)


app = Playground(
    agents=[websearch_agent, finance_agent],
).get_app(use_async=False)

if __name__ == "__main__":
    serve_playground_app("playground:app", reload=True)
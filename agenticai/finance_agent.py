from phi.agent import Agent
from phi.model.groq import Groq
from phi.tools.yfinance import YFinanceTools
from phi.tools.duckduckgo import DuckDuckGo

import os
from dotenv import load_dotenv

# Load env first
load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

# Web search agent
websearch_agent = Agent(
    name="Web Search Agent",
    role="Search the web for information",
    model=Groq(
        id="llama-3.3-70b-versatile",
        api_key=groq_api_key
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
        api_key=groq_api_key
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

# Multi agent
multi_ai_agent = Agent(
    model=Groq(
        id="llama-3.3-70b-versatile",
        api_key=groq_api_key
    ),
    team=[websearch_agent, finance_agent],
    instructions=[
        "Always include sources in your answer",
        "Use table format to present the data"
    ],
    show_tool_calls=True,
    markdown=True,
)

multi_ai_agent.print_response(
    "Summarize the current stock price and recent news for Apple Inc. (AAPL).",
    stream=True
)


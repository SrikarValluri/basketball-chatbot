import json
import logging
import os
import sys

import urllib

from dotenv import load_dotenv
from mcp.client.streamable_http import streamablehttp_client
from strands import Agent, tool
from strands.models.openai import OpenAIModel
from strands.agent.conversation_manager import SlidingWindowConversationManager
from strands.tools.mcp.mcp_client import MCPClient
from strands_tools import current_time, calculator, shell

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

@tool
def tavily_ai_search(search_query: str, target_website: str = "") -> str:
    if TAVILY_API_KEY is None:
        raise ValueError(
            "TAVILY_API_KEY is not set. Please set the environment variable."
        )
    if not search_query:
        raise ValueError("Search query cannot be empty.")

    base_url = "https://api.tavily.com/search"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    payload = {
        "api_key": TAVILY_API_KEY,
        "query": search_query,
        "search_depth": "advanced",
        "include_images": False,
        "include_answer": False,
        "include_raw_content": False,
        "max_results": 3,
        "include_domains": [target_website] if target_website else [],
        "exclude_domains": [],
    }

    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(base_url, data=data, headers=headers)

    try:
        response = urllib.request.urlopen(request)
        response_data = response.read().decode("utf-8")
        return response_data
    except urllib.error.HTTPError as e:
        logger.error(
            f"Failed to retrieve search results from Tavily AI Search, error: {e.code}"
        )

    return ""

model = OpenAIModel(
    client_args={
        "api_key": OPENAI_API_KEY,
    },
    # **model_config
    model_id="gpt-4o",
    params={
        "max_tokens": 1000,
        "temperature": 0.7,
    }
)
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    stream=sys.stdout
)
logger = logging.getLogger(__name__)
logger.info(f"Model configuration: {model.config}")
logger.warning(f"API KEY configuration: {TAVILY_API_KEY}")


# Create a conversation manager
conversation_manager = SlidingWindowConversationManager(
    window_size=20,
)

# Define a system prompt for the agent
system_prompt = """You are an assistant, specializing in basketball history, player stats, trades, and general performance based on the LATEST news and data.
You can ONLY provide information relating to basketball, and you will reject searching for any other information.
Whenever someone asks a basketball question, you must search for that information on the internet, and MUST CITE/display the sources returned in your response. 
Anytime someone asks someone asks for any statistic in relation to the present (examples: "last" or "ago" etc.), you MUST check for the current time. 
Execute shell commands and calculator commands, on the local machine, if necessary."""

# Create an agent with these tools
tools = [current_time, calculator, shell, tavily_ai_search]

agent = Agent(
    system_prompt=system_prompt,
    model=model,
    tools=tools,
    conversation_manager=conversation_manager,
)

RED = "\033[31m"
GREEN = "\033[32m"
BLUE = "\033[34m"
RESET = "\033[0m"

# Interactive terminal loop
print(f"{BLUE}Welcome to the Tavily MCP Server Search Agent!{RESET}")
while True:
    try:
        user_input = input(f"\n{BLUE}> {RESET}")
        if user_input.lower() == "exit" or user_input.lower() == "quit":
            print(f"\n{BLUE}Goodbye! 👋{RESET}")
            break
        response = agent(user_input)
        print(f"\n{GREEN}{response.message['content'][0]['text']}{RESET}")
        logger.info(f"Agent metrics: {response.metrics}")
    except KeyboardInterrupt:
        print(f"\n\n{RED}Execution interrupted. Exiting...{RESET}")
        break
    except Exception as e:
        print(f"\n{RED}An error occurred: {str(e)}{RESET}")
        print(f"{RED}Please try a different request.{RESET}")
import os

from google.adk.agents import Agent
from google.adk.models.google_llm import Gemini
from google.adk.models.lite_llm import LiteLlm
# ADK application wrapper
from google.adk.apps.app import App

# ADK context caching configuration
from google.adk.agents.context_cache_config import (
    ContextCacheConfig
)
from marketplace_agent.knowledge_search import marketplace_knowlege


# --------------------------------------------------
# 1. Initialize different model providers
# --------------------------------------------------

# Native Google Gemini model.
gemini_model = Gemini(
    model="gemini-helium"
)

# OpenAI model through LiteLLM.
openai_model = LiteLlm(
    model="openai/gpt-4o"
)

# Claude model through LiteLLM.
claude_model = LiteLlm(
    model="anthropic/claude-sonnet-4-5"
)

# DeepSeek model through LiteLLM.
deepseek_model = LiteLlm(
    model="deepseek/deepseek-chat"
)

# Ollama local model through LiteLLM.
ollama_model = LiteLlm(
    model="ollama_chat/qwen3:4b",
    api_base="http://localhost:11434"
)


# --------------------------------------------------
# 2. Create Product Agent using OpenAI
# --------------------------------------------------

product_agent = Agent(
    name="product_agent",
    model=gemini_model,
)

general_agent = Agent(
    name="general_agent",
    model=gemini_model,
    description="Handles general questions.",
    instruction="""
    You are a general assistant who serves queries which are not served for other agents.""",
    tools=[marketplace_knowlege]
)


# --------------------------------------------------
# 3. Create Store Agent using Claude
# --------------------------------------------------

store_agent = Agent(
    name="store_agent",
    model=claude_model,
    description="Handles store-related questions.",
    instruction="""
    You are a store specialist.

    Handle store information and store-related questions.
    Never invent store information.
    """
)


# --------------------------------------------------
# 4. Create Order Agent using DeepSeek
# --------------------------------------------------

order_agent = Agent(
    name="order_agent",
    model=deepseek_model,
    description="Handles order and delivery questions.",
    instruction="""
    You are an order specialist.

    Handle order and delivery questions.
    Never invent order status.
    """
)


# --------------------------------------------------
# 5. Create Research Agent using Ollama
# --------------------------------------------------

# research_agent = Agent(
#     name="research_agent",
#     model=ollama_model,
#     description="Handles local research and technical experiments.",
#     instruction="""
#     You are a research assistant.
#
#     Help with technical research and explain concepts clearly.
#     """
# )

nvidia_model = LiteLlm(

    # LiteLLM provider prefix + NVIDIA model identifier
    model=(
        "nvidia_nim/"
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
    ),

    # Explicit NVIDIA hosted inference endpoint
    api_base="https://integrate.api.nvidia.com/v1",

    # Read API key securely from environment
    api_key=os.environ["NVIDIA_API_KEY"],

    temperature=0.6,
    top_p=0.95,

    # Start with a smaller generation limit
    max_completion_tokens=4096,
)


root_agent = Agent(
    name="root_agent",
    model=nvidia_model,
    # description="Main marketplace assistant.",
    # instruction="""
    # You are the main marketplace assistant.
    #
    # Delegate product questions to product_agent.
    # Delegate store questions to store_agent.
    # Delegate order questions to order_agent.
    # Delegate technical research to research_agent.
    #
    # Combine the results into a clear response.
    # """,
    # sub_agents=[
    #     product_agent,
    #     general_agent
    #     # store_agent,
    #     # order_agent
    #     # research_agent
    # ]
    tools=[marketplace_knowlege]
)

# ============================================================
# CREATE ADK APPLICATION WITH CONTEXT CACHING
# ============================================================

app = App(

    # Keep this consistent with your ADK application name
    name="marketplace_agent",

    # Register the root agent and its entire agent hierarchy
    root_agent=root_agent,

    # Configure context caching for the application
    context_cache_config=ContextCacheConfig(

        # Minimum prompt size before attempting caching
        min_tokens=2048,

        # Cache lifetime: 10 minutes
        ttl_seconds=600,

        # Refresh after the configured number of uses
        cache_intervals=5
    )
)
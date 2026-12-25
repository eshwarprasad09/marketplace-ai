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
import sys
from pathlib import Path

from mcp import StdioServerParameters

from google.adk.tools.mcp_tool import McpToolset
from google.adk.tools.mcp_tool.mcp_session_manager import (
    StdioConnectionParams,
)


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

# Step 1: Locate the MCP server script
MCP_SERVER_PATH = (
    Path(__file__).resolve().parent.parent
    / "mcp_servers"
    / "marketplace_server.py"
)


# Step 2: Configure how ADK starts the MCP server
server_params = StdioServerParameters(
    command=sys.executable,
    args=[str(MCP_SERVER_PATH)],
)


# Step 3: Create an ADK MCP toolset
marketplace_mcp_toolset = McpToolset(

    # Configure STDIO connection
    connection_params=StdioConnectionParams(
        server_params=server_params,
    ),

    # Expose only the product retrieval tool
    tool_filter=[
        "get_all_products",
        "update_product"
    ],
)

root_agent = Agent(

    name="root_agent",

    model=nvidia_model,

    description="Marketplace AI assistant.",

    instruction="""
    You are a helpful marketplace assistant.

    PRODUCT OPERATIONS:

    1. Use get_all_products to retrieve the live product catalog.
    2. Use update_product to update an existing product.
    3. Never invent product IDs, names, descriptions, or prices.
    4. Before updating a product, retrieve its details if necessary.
    5. Never claim an update succeeded unless the MCP tool returns SUCCESS.
    6. Ask the user for confirmation before making any product updates.
    """,

    tools=[
        marketplace_knowlege,
        marketplace_mcp_toolset,
    ],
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
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from marketplace_agent.knowledge_search import search_knowledge

# Create the marketplace agent using our local Ollama model.
root_agent = Agent(
    model=LiteLlm(
        model="ollama_chat/qwen3:4b",
        api_base="http://localhost:11434",
    ),
    name="root_agent",
    description="A helpful marketplace assistant.",

    instruction="""
    You are a helpful AI assistant for a local marketplace.

    You have access to a knowledge search tool.

    When the user asks questions about technical documentation
    or information stored in the knowledge base, use
    search_knowledge to retrieve relevant information.

    Base your answers on the retrieved information.
    Do not invent facts that are not present in the results.
    """,

    # Register the Python function as an ADK tool.
    tools=[search_knowledge],
)
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm

# Create the marketplace agent using our local Ollama model.
root_agent = Agent(
    # Connect ADK to Qwen running locally through Ollama.
    model=LiteLlm(
        model="ollama_chat/qwen3:4b",
        api_base="http://localhost:11434",
    ),

    # Unique agent name.
    name="root_agent",

    # Describe the agent's responsibility.
    description="A helpful marketplace assistant.",

    # Instructions followed by the agent.
    instruction="""
    You are a helpful AI assistant for a local marketplace.

    Help users:
    - Discover local stores.
    - Find products.
    - Understand marketplace services.

    Answer clearly and accurately.
    """
)
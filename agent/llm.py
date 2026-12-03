"""
LLM setup for the Student Performance Advisor agent  (Member 5 - Rowayda)

get_llm() returns the chat model used by the agent. Two providers are supported, chosen with
LLM_PROVIDER in the .env file, so the team can compare them and switch in seconds:

  gemini  (default)  Google Gemini through langchain-google-genai. Needs a FREE API key
                     from Google AI Studio. Default model: gemini-2.5-flash
  ollama             A model running on your own computer through langchain-ollama.
                     No key, no internet needed. Default model: llama3.1:8b

Both support TOOL CALLING, which the agent needs.

Settings in .env (never committed):
    LLM_PROVIDER=gemini                 "gemini" or "ollama"
    GOOGLE_API_KEY=<your key>           only for gemini
    LLM_MODEL=                          optional: overrides the default model of the provider
    GEMINI_MODEL=                       optional: overrides the default Gemini model
    OLLAMA_MODEL=                       optional: overrides the default Ollama model
    OLLAMA_BASE_URL=http://localhost:11434   optional, only for ollama

temperature=0 makes the model as deterministic as possible, so the same question gives
(almost) the same tool choices - important for reproducible test logs.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_PROVIDER = "gemini"
DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "ollama": "llama3.1:8b",
}
# Ollama's default context window is small. The system prompt + three tool schemas + tool
# results need more, otherwise Ollama silently cuts off the start of the prompt.
OLLAMA_NUM_CTX = 8192


def _gemini(model_name: str):
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key or api_key.startswith("your-"):
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. Create a free key in Google AI Studio, then copy "
            ".env.example to .env and put the key in .env (never commit .env). "
            "Or set LLM_PROVIDER=ollama to use a local model."
        )
    # Imported here (not at the top) so that machines without this package still work
    # when they use the other provider.
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=model_name, temperature=0, google_api_key=api_key)


def _ollama(model_name: str):
    from langchain_ollama import ChatOllama

    base_url = os.getenv("OLLAMA_BASE_URL", "").strip() or "http://localhost:11434"
    return ChatOllama(
        model=model_name, temperature=0, num_ctx=OLLAMA_NUM_CTX, base_url=base_url
    )


def get_llm():
    """Return the chat model (supports tool calling, temperature 0).

    The model is NOT bound to the tools here: the LangGraph agent does
    get_llm().bind_tools(TOOLS). If you want that in one call, use get_llm_with_tools().
    """
    # Read the .env file from the repo root, wherever Python was started.
    load_dotenv(REPO_ROOT / ".env")

    provider = (os.getenv("LLM_PROVIDER", "").strip() or DEFAULT_PROVIDER).lower()
    if provider not in DEFAULT_MODELS:
        raise RuntimeError(
            f"Unknown LLM_PROVIDER {provider!r}. Use one of: {', '.join(DEFAULT_MODELS)}."
        )
    # model_name = os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODELS[provider]
    model_name = os.getenv(f"{provider.upper()}_MODEL", "").strip() or DEFAULT_MODELS[provider]

    if provider == "ollama":
        return _ollama(model_name)
    return _gemini(model_name)


def get_llm_with_tools():
    """Convenience: the chat model with the three tools already bound to it.

    bind_tools sends each tool's name, description and argument schema to the model with
    every request - this is how the LLM knows which tools exist and how to call them.
    """
    from agent.tools import TOOLS

    return get_llm().bind_tools(TOOLS)
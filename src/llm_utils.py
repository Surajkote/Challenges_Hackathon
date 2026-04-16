"""
llm_utils.py — Mandated Langfuse + OpenRouter LLM integration for the Reply Mirror challenge.
Includes session-ID generation, callback handler setup, retry logic, and a single invoke function.
"""
import os
import time
import ulid
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler

load_dotenv()

# ─────────────────────────────────────────────
# Free model fallback chain (tried in order until one works)
# ─────────────────────────────────────────────
FREE_MODEL_CHAIN = [
    "google/gemma-3-27b-it:free",
    "google/gemma-3-12b-it:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "nousresearch/hermes-3-llama-3.1-405b:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
]

# How many seconds to wait between rate-limit retries
RETRY_DELAYS = [10, 20, 40]  # 3 attempts per model, increasing backoff


# ─────────────────────────────────────────────
# Challenge-mandated LLM configuration (lazy init)
# ─────────────────────────────────────────────
_models: dict = {}          # model_id → ChatOpenAI instance
_langfuse_client = None


def _get_model(model_id: str = None):
    """Lazily initialize an LLM based on LLM_PROVIDER."""
    global _models

    provider = os.getenv("LLM_PROVIDER", "openrouter").lower()

    if provider == "groq":
        if "groq" not in _models:
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise EnvironmentError("GROQ_API_KEY is not set.")
            _models["groq"] = ChatGroq(
                api_key=api_key,
                model_name="llama-3.3-70b-versatile", # Groq model
                temperature=0.2,
            )
        return _models["groq"]

    # OpenRouter fallback chain
    if model_id is None:
        model_id = FREE_MODEL_CHAIN[0]

    if model_id not in _models:
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENROUTER_API_KEY is not set. Please create a .env file from .env.example."
            )
        _models[model_id] = ChatOpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            model=model_id,
            temperature=0.2,
        )
    return _models[model_id]


def _get_langfuse_client() -> Langfuse:
    """Lazily initialize the Langfuse client."""
    global _langfuse_client
    if _langfuse_client is None:
        _langfuse_client = Langfuse(
            public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
            secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
            host=os.getenv("LANGFUSE_HOST", "https://challenges.reply.com/langfuse"),
        )
    return _langfuse_client


# Module-level alias for backward compatibility
def get_model():
    return _get_model()


langfuse_client = None  # Resolved lazily via _get_langfuse_client()


def generate_session_id() -> str:
    """Generate a unique session ID prefixed by team name for tracing."""
    team = os.getenv("TEAM_NAME", "tutorial").replace(" ", "-")
    return f"{team}-{ulid.new().str}"


def invoke_langchain(model, prompt: str, langfuse_handler: CallbackHandler, session_id: str) -> str:
    """Invoke the LLM with Langfuse tracing callbacks."""
    messages = [HumanMessage(content=prompt)]
    response = model.invoke(messages, config={
        "callbacks": [langfuse_handler],
        "metadata": {"langfuse_session_id": session_id},
    })
    return response.content


def run_llm_call(session_id: str, prompt: str) -> str:
    """
    Primary entry point for all agent LLM calls.
    Implements a fallback chain across free models with retry on rate-limit (429).
    Each model is attempted up to 3 times with exponential backoff before falling
    back to the next model in FREE_MODEL_CHAIN.
    """
    langfuse_handler = CallbackHandler()
    provider = os.getenv("LLM_PROVIDER", "openrouter").lower()

    if provider == "groq":
        model = _get_model()
        return invoke_langchain(model, prompt, langfuse_handler, session_id)

    # OpenRouter Logic
    for model_id in FREE_MODEL_CHAIN:
        model = _get_model(model_id)
        for attempt, delay in enumerate(RETRY_DELAYS, start=1):
            try:
                result = invoke_langchain(model, prompt, langfuse_handler, session_id)
                if attempt > 1 or model_id != FREE_MODEL_CHAIN[0]:
                    print(f"      [LLM] Used {model_id} (attempt {attempt})")
                return result
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "rate" in err_str.lower() or "rate-limited" in err_str.lower():
                    if attempt < len(RETRY_DELAYS):
                        print(f"      [LLM] {model_id} rate-limited, retrying in {delay}s...")
                        time.sleep(delay)
                    else:
                        print(f"      [LLM] {model_id} exhausted retries, trying next model...")
                        break  # try next model
                else:
                    raise  # non-rate-limit errors bubble up

    raise RuntimeError(
        f"All models in the fallback chain failed. "
        f"Models tried: {FREE_MODEL_CHAIN}. "
        f"Please check your OpenRouter key or add credits."
    )

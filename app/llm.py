import logging
from functools import lru_cache
from typing import TypeVar

import groq
from langchain_core.exceptions import OutputParserException
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_groq import ChatGroq
from pydantic import BaseModel, ValidationError

from app.config import get_settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Raised when every model failed to give a usable answer."""


@lru_cache
def get_llm(model: str) -> ChatGroq:
    """Create one client (and one rate limiter) per model."""
    settings = get_settings()
    return ChatGroq(
        model=model,
        api_key=settings.groq_api_key,
        temperature=0,
        max_tokens=2500,
        reasoning_effort="low",
        timeout=60,
        max_retries=2,
        rate_limiter=InMemoryRateLimiter(
            requests_per_second=settings.requests_per_minute / 60,
            max_bucket_size=2,
        ),
    )


async def ask(schema: type[T], system: str, user: str, *, smart: bool = False) -> T:
    """Ask the LLM and get back a validated Pydantic object.

    If the first model is rate limited or returns bad output, try the other one.
    Every agent in this project calls the LLM through this function.
    """
    settings = get_settings()
    models = [settings.fast_model, settings.smart_model]
    if smart:
        models.reverse()

    last_error: Exception | None = None
    for model in models:
        chain = get_llm(model).with_structured_output(
            schema, method="json_schema", strict=True
        )
        try:
            result = await chain.ainvoke([("system", system), ("human", user)])
            if result is not None:
                return result
            last_error = ValueError("model returned an empty answer")
        except groq.AuthenticationError as exc:
            raise LLMError("Groq rejected the API key. Check GROQ_API_KEY.") from exc
        except (groq.APIError, OutputParserException, ValidationError) as exc:
            last_error = exc
        logger.warning("Model %s failed: %s", model, last_error)

    raise LLMError(f"All models failed. Last error: {last_error}") from last_error
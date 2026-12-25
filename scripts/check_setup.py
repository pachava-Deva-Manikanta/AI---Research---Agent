import asyncio

from pydantic import BaseModel
from tavily import AsyncTavilyClient

from app.config import get_settings
from app.llm import ask


class Check(BaseModel):
    capital: str
    country: str


async def main() -> None:
    settings = get_settings()
    print("1. Config loaded")

    for smart in (False, True):
        answer = await ask(
            Check, "Answer the question.", "What is the capital of India?", smart=smart
        )
        name = settings.smart_model if smart else settings.fast_model
        print(f"2. Groq works ({name}): {answer}")

    tavily = AsyncTavilyClient(api_key=settings.tavily_api_key)
    response = await tavily.search("What is LangGraph?", max_results=2)
    for item in response["results"]:
        print(f"3. Tavily works: {item['title']} -> {item['url']}")

    print("\nSetup is complete.")


if __name__ == "__main__":
    asyncio.run(main())
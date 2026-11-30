import logging
from functools import lru_cache
from typing import Any

from llama_index.core.llms import LLM, ChatMessage, MessageRole, MockLLM
from llama_index.llms.openai_like import OpenAILike

from src.config.settings import settings
from src.schemas.chat import Message

logger = logging.getLogger(__name__)


@lru_cache
def get_llm() -> LLM:
    if settings.is_llm_mock:
        logger.warning("Using mock LLM model")
        return MockLLM(settings.llm.max_tokens)

    llm_params = settings.llm.model_dump(exclude={"url"})
    return OpenAILike(
        api_base=settings.llm.url,
        is_chat_model=True,
        **llm_params,
    )


def _format_to_llama_message(
    message: Message,
) -> ChatMessage:
    return ChatMessage(
        role=MessageRole.USER if message.role == "user" else MessageRole.ASSISTANT,
        content=message.content,
    )


async def generate_response(
    prompt: str,
    history: list[Message] | None = None,
    system_prompt: str | None = None,
    **kwargs: Any,
) -> str:
    model = get_llm()
    messages = []

    if system_prompt:
        messages.append(ChatMessage(role=MessageRole.SYSTEM, content=system_prompt))
    if history:
        messages.extend(_format_to_llama_message(message) for message in history)
    messages.append(ChatMessage(role=MessageRole.USER, content=prompt))

    response = await model.achat(messages, **kwargs)
    return str(response.message.content).strip()

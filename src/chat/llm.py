import warnings

from langchain_openai import ChatOpenAI

from config.settings import Settings, get_settings

# langchain-openai's structured output serialises the parsed pydantic object into a field typed
# as None, which makes pydantic warn on every call. The output itself is correct.
warnings.filterwarnings("ignore", message="Pydantic serializer warnings", category=UserWarning)


def chat_model(settings: Settings | None = None, fast: bool = False) -> ChatOpenAI:
    settings = settings or get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    kwargs = {}
    if settings.chat_temperature is not None:
        kwargs["temperature"] = 0.0 if fast else settings.chat_temperature
    return ChatOpenAI(
        model=settings.chat_fast_model if fast else settings.chat_model,
        api_key=settings.openai_api_key,
        max_retries=3,
        timeout=60,
        **kwargs,
    )

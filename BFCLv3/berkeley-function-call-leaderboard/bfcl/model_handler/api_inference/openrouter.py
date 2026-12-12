import os

from bfcl.model_handler.api_inference.openai import OpenAIHandler
from bfcl.model_handler.base_handler import BaseHandler
from bfcl.model_handler.model_style import ModelStyle
from openai import OpenAI


class OpenRouterHandler(OpenAIHandler):
    """Any model served by OpenRouter's OpenAI-compatible API.

    The model name is the OpenRouter model id (e.g. ``qwen/qwen3-235b-a22b-2507``).
    Needs ``OPENROUTER_API_KEY``; ``OPENROUTER_BASE_URL`` is optional.
    """

    def __init__(self, model_name, temperature) -> None:
        # Skip OpenAIHandler.__init__: it builds a client that requires OPENAI_API_KEY.
        BaseHandler.__init__(self, model_name, temperature)
        self.model_style = ModelStyle.OpenAI
        self.client = OpenAI(
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            api_key=os.getenv("OPENROUTER_API_KEY"),
        )

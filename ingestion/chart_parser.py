"""Chart/table understanding via vision model (GPT-4o or Claude)."""

import base64
from pathlib import Path

from config import get_settings
from config.constants import CHART_MAX_TOKENS, MEDIA_TYPES
from extraction.prompts import CHART_PROMPT


class ChartParser:
    """Send chart/figure images to a vision LLM for textual description."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def parse(self, image_path: str | Path) -> str:
        """Return a textual description of the chart data in the image."""
        path = Path(image_path)
        image_b64 = base64.b64encode(path.read_bytes()).decode("utf-8")

        if self.settings.llm_provider == "anthropic":
            return self._parse_anthropic(image_b64, path)
        return self._parse_openai(image_b64)

    def _parse_openai(self, image_b64: str) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self.settings.openai_api_key)
        response = client.chat.completions.create(
            model=self.settings.openai_model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": CHART_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_b64}"
                            },
                        },
                    ],
                }
            ],
            max_tokens=CHART_MAX_TOKENS,
        )
        return response.choices[0].message.content

    def _parse_anthropic(self, image_b64: str, path: Path) -> str:
        import anthropic

        client = anthropic.Anthropic(api_key=self.settings.anthropic_api_key)
        media_type = MEDIA_TYPES.get(path.suffix.lower(), "image/png")
        response = client.messages.create(
            model=self.settings.anthropic_model,
            max_tokens=CHART_MAX_TOKENS,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": image_b64,
                            },
                        },
                        {"type": "text", "text": CHART_PROMPT},
                    ],
                }
            ],
        )
        return response.content[0].text

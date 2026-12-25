import os
from copy import deepcopy

import openai
from dotenv import load_dotenv

from backends.backend_base import BackendBase
from utils.data_utils import read_image_to_openai_format


class BackendOpenAICompatible(BackendBase):
    """Backend for providers exposing an OpenAI-compatible Chat API."""

    backend_type = "openai_compatible"
    supported_parser_type = [
        "compatible_format",
        "text_only",
        "gradio_compatible",
        "json_schema",
        "raw",
    ]

    def __init__(
        self,
        *,
        model_name,
        api_key_env,
        base_url,
        supports_vision=True,
        max_tokens=None,
        extra_body=None,
        timeout=120,
        **settings,
    ):
        load_dotenv()
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(f"{api_key_env} is not set")

        settings.update(
            model_name=model_name,
            api_key_env=api_key_env,
            base_url=base_url,
            supports_vision=supports_vision,
            max_tokens=max_tokens,
            extra_body=extra_body,
            timeout=timeout,
        )
        super().__init__(**settings)
        self.client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=float(timeout),
            max_retries=2,
        )

    def _request_kwargs(self, messages, response_format=None):
        kwargs = {
            "model": self.settings["model_name"],
            "messages": self._translate_messages_format(messages),
        }
        if self.settings.get("max_tokens") is not None:
            kwargs["max_tokens"] = int(self.settings["max_tokens"])
        if self.settings.get("extra_body"):
            kwargs["extra_body"] = self.settings["extra_body"]
        if response_format is not None:
            kwargs["response_format"] = response_format
        return kwargs

    def send_request(self, messages):
        return self.client.chat.completions.create(**self._request_kwargs(messages))

    def send_request_with_response_format(self, messages, response_format):
        return self.client.chat.completions.create(
            **self._request_kwargs(messages, response_format=response_format)
        )

    def parse_response(self, response, parser_type):
        assert parser_type in self.supported_parser_type, (
            f"parser_type must be one of {self.supported_parser_type}"
        )
        if parser_type == "raw":
            return response

        text = response.choices[0].message.content or ""
        text = text.strip()
        if parser_type in ("text_only", "json_schema"):
            return text
        if parser_type == "compatible_format":
            return [{"type": "text", "text": text}]
        if parser_type == "gradio_compatible":
            return [{"content": text}]
        raise ValueError(f"Unknown parser_type: {parser_type}")

    def _translate_messages_format(self, messages):
        messages_copy = deepcopy(messages)
        supports_vision = bool(self.settings.get("supports_vision", True))

        for msg in messages_copy:
            content = msg.get("content")
            if not isinstance(content, list):
                continue

            translated = []
            omitted_images = 0
            for item in content:
                item = deepcopy(item)
                item_type = item.get("type")
                if item_type not in ("input_image", "image_url"):
                    translated.append(item)
                    continue

                if not supports_vision:
                    omitted_images += 1
                    continue

                if item_type == "input_image":
                    image_path = item.get("image_path")
                    if not image_path:
                        continue
                    item = {
                        "type": "image_url",
                        "image_url": {"url": read_image_to_openai_format(image_path)},
                    }
                translated.append(item)

            if omitted_images:
                translated.append(
                    {
                        "type": "text",
                        "text": (
                            f"[{omitted_images} image input(s) omitted because this "
                            "provider is text-only; use the accompanying report text.]"
                        ),
                    }
                )
            msg["content"] = translated or ""

        return messages_copy

import os
import base64
from typing import Iterable, Union
from contextlib import ExitStack
from io import BytesIO
from copy import deepcopy
from pathlib import Path
import openai
from PIL import Image
from backends.backend_base import BackendBase
from utils.data_utils import read_image_to_openai_format

def set_openai_kwargs():
    openai_kwargs = {}
    if api_key := os.getenv("OPENAI_API_KEY"):
        openai_kwargs["api_key"] = api_key
    if base_url := os.getenv("OPENAI_BASE_URL"):
        openai_kwargs["base_url"] = base_url
    return openai_kwargs

class BackendGPT(BackendBase):
    backend_type = 'gpt'
    supported_parser_type = ['compatible_format', 'text_only', 'gradio_compatible', 'json_schema', 'raw']
    
    def __init__(self, **settings):
        super().__init__(**settings)
        self.client = self.create_client(settings)

    def create_client(self, settings):
        assert 'openai_kwargs' in settings, "OpenAI kwargs are required to create OpenAI client"
        assert 'gpt_model' in settings, "gpt_model must be specified"
        return openai.OpenAI(**settings['openai_kwargs'])
    
    def send_request(self, messages):
        formatted_msgs = self._translate_messages_format(messages)
        response = self.client.chat.completions.create(
            model=self.settings['gpt_model'],
            messages=formatted_msgs,
        )
        return response
    
    def send_request_with_response_format(self, messages, response_format):
        formatted_msgs = self._translate_messages_format(messages)
        response = self.client.chat.completions.create(
            model=self.settings['gpt_model'],
            messages=formatted_msgs,
            response_format=response_format
        )
        return response

    def parse_response(self, response, parser_type):
        assert parser_type in self.supported_parser_type, f"parser_type must be one of {self.supported_parser_type}"
        if parser_type == 'text_only':
            return response.choices[0].message.content.strip()
        elif parser_type == 'compatible_format':
            return [{'type':'text', 'text': response.choices[0].message.content.strip()}]
        elif parser_type == 'gradio_compatible':
            return [{'content': response.choices[0].message.content.strip()}]
        elif parser_type == 'json_schema':
            return response.choices[0].message.content
        elif parser_type == 'raw':
            return response
        else:
            raise ValueError(f"Unknown parser_type: {parser_type}")
    
    def _translate_messages_format(self, messages):
        """Translate a message dictionary to the format expected by the GPT backend."""
        messages_copy = deepcopy(messages)
        for msg in messages_copy:
            content = msg['content']
            if isinstance(content, list):
                for item in content:
                    if item['type'] == 'input_image':
                        image_path = item.get('image_path')
                        if image_path:
                            image_openai_fmt = read_image_to_openai_format(image_path)
                            item['image_url'] = {'url': image_openai_fmt}
                            item['type'] = 'image_url'
                            del item['image_path']
        return messages_copy
    
    def edit_image_with_gpt(
        self,
        image_paths: Union[Path, str, Iterable[Union[Path, str]]],
        prompt: str,
        *,
        model: str = "gpt-image-1.5",
    ) -> Image.Image:
        """
        Edit one or more images with OpenAI's Image API.
        Uses /v1/images/edits with GPT Image models.
        Returns the first output image.
        """

        # Normalize to list[Path]
        if isinstance(image_paths, (str, Path)):
            image_paths = [image_paths]

        image_paths = [Path(p) for p in image_paths]

        for p in image_paths:
            if not p.is_file():
                raise FileNotFoundError(f"Input image not found: {p}")

        with ExitStack() as stack:
            files = [stack.enter_context(p.open("rb")) for p in image_paths]

            try:
                result = self.client.images.edit(
                    model=model,
                    image=files,              # <-- multiple images
                    prompt=prompt,
                    size="auto",
                    quality="high",
                    input_fidelity="high",
                )
            except Exception as e:
                msg = str(e)
                should_retry = (
                    isinstance(e, TypeError)
                    or "input_fidelity" in msg
                    or "unknown parameter" in msg.lower()
                )
                if not should_retry:
                    raise

                # Reset file pointers before retry
                for f in files:
                    f.seek(0)

                result = self.client.images.edit(
                    model=model,
                    image=files,
                    prompt=prompt,
                    size="auto",
                    quality="high",
                )

        # --- Decode first returned image ---
        data0 = (getattr(result, "data", None) or [None])[0]
        if data0 is None:
            raise RuntimeError("No image data returned by the API.")

        b64_json = getattr(data0, "b64_json", None)
        if b64_json:
            img_bytes = base64.b64decode(b64_json)
            img = Image.open(BytesIO(img_bytes))
            img.load()
            return img

        # Fallback: URL-based response
        url = getattr(data0, "url", None)
        if url:
            import httpx

            resp = httpx.get(url, timeout=60)
            resp.raise_for_status()
            img = Image.open(BytesIO(resp.content))
            img.load()
            return img

        raise RuntimeError("No image data returned by the API (missing b64_json/url).")
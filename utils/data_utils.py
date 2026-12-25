import os
import io
import json
from pathlib import Path
import re
import base64
from typing import Any, Union
from PIL import Image

def read_image_to_openai_format(
    image_source: Union[str, Path, Image.Image],
    fmt: str | None = None
) -> str:
    """
    Converts an image (file path or PIL.Image) to a base64 data URL
    formatted for OpenAI's image input ("data:image/...;base64,...").
    
    Args:
        image_source: Path to image file (str or Path) or PIL.Image.Image object.
        fmt: Optional format override ('JPEG', 'PNG', etc.). 
             If None, inferred from file or image info.

    Returns:
        str: Data URL string ready for OpenAI (e.g. "data:image/jpeg;base64,...")
    """

    # Load image if a file path is provided
    if isinstance(image_source, Path):
        image_source = str(image_source)
    if isinstance(image_source, str):
        image = Image.open(image_source)
        # Infer format from file extension if not given
        if fmt is None:
            ext = os.path.splitext(image_source)[1].lower()
            fmt = "JPEG" if ext in [".jpg", ".jpeg"] else "PNG"
    elif isinstance(image_source, Image.Image):
        image = image_source
        if fmt is None:
            fmt = image.format or "PNG"  # default to PNG if not known
    else:
        raise TypeError("image_source must be a file path or PIL.Image.Image")

    # Ensure RGB for JPEGs
    if fmt.upper() == "JPEG" and image.mode in ("RGBA", "P"):
        image = image.convert("RGB")

    # Encode to base64
    buffer = io.BytesIO()
    image.save(buffer, format=fmt.upper())
    img_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    # Return full data URL
    mime = "jpeg" if fmt.upper() == "JPEG" else fmt.lower()
    return f"data:image/{mime};base64,{img_base64}"

def extract_json(text: str) -> Any:
    """
    Extract the first valid JSON object/array from a string and return it as a Python value.
    Handles common LLM wrappers like ```json ... ``` and extra text before/after.

    Raises ValueError if no valid JSON can be found.
    """
    if not isinstance(text, str):
        raise TypeError("extract_json expects a string")

    s = text.strip()

    # 1) Remove Markdown code fences (```json ... ``` or ``` ... ```)
    # Keeps the content inside fences.
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", s, flags=re.IGNORECASE)
    if fence_match:
        s = fence_match.group(1).strip()

    # 2) Fast path: whole string is JSON
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass

    # 3) Try to locate a JSON object/array inside the string
    # Find the earliest start of either '{' or '['
    starts = [i for i in (s.find("{"), s.find("[")) if i != -1]
    if not starts:
        raise ValueError("No JSON start token '{' or '[' found")

    start = min(starts)

    # Find a plausible end token: last '}' or last ']'
    end_obj = s.rfind("}")
    end_arr = s.rfind("]")
    end = max(end_obj, end_arr)

    if end == -1 or end <= start:
        raise ValueError("No JSON end token '}' or ']' found")

    candidate = s[start:end + 1].strip()

    # 4) Parse candidate; if it fails, try a small shrinking strategy
    # (helps when there's trailing junk after the real JSON end).
    for cut in range(len(candidate), 1, -1):
        try:
            return json.loads(candidate[:cut])
        except json.JSONDecodeError:
            continue

    raise ValueError(f"Found JSON-like text but couldn't parse valid JSON: {text}")

def convert_gradio_compatible_to_gradio_format(role, gradio_compatible_message):
    assert role in ['user', 'assistant'], "Role must be either 'user' or 'assistant'."
    return [{'role': role, **r} for r in gradio_compatible_message]

def convert_compatible_format(compatible_response, target_format):
    '''
    Convert a response in compatible format to the target format.
    compatible_format: [{'type': 'text', 'text': '...'}, {'type': 'input_image', 'image_path': '...'}, {'type': 'content', 'content': '...', 'metadata': ...}, ...]
    type "content" is a special type that can hold content that can be directly sent to gradio. For other target formats, it should be extracted out properly.
    '''
    assert target_format in ['compatible_format', 'text_only', 'image_path_list', 'gradio_compatible'], "Invalid target_format."
    assert compatible_response is not None, "compatible_response cannot be None."

    if target_format == 'compatible_format':
        return compatible_response
    elif target_format == 'text_only':
        texts = []
        for item in compatible_response:
            if item['type'] == 'text':
                texts.append(item['text'])
            elif item['type'] == 'content' and isinstance(item['content'], str):
                texts.append(item['content'])
        return '\n'.join(texts).strip()
    elif target_format == 'image_path_list':
        image_paths = []
        for item in compatible_response:
            if item['type'] == 'input_image':
                image_paths.append(item['image_path'])
            elif item['type'] == 'content' and isinstance(item['content'], dict):
                if 'path' in item['content']:
                    image_paths.append(item['content']['path'])
        return image_paths
    elif target_format == 'gradio_compatible':
        gradio_response = []
        for item in compatible_response:
            if item['type'] == 'content':
                gradio_response.append({'content': item['content']})
            elif item['type'] == 'text':
                gradio_response.append({'content': item['text']})
            elif item['type'] == 'input_image':
                gradio_response.append({'content': {'path': item['image_path']}})
            else:
                raise ValueError(f"Unknown item type in compatible_format: {item['type']}")
                
            if 'metadata' in item:
                gradio_response[-1]['metadata'] = item['metadata']
        
        return gradio_response
    else:
        raise ValueError(f"Conversion to target_format '{target_format}' is not implemented.")
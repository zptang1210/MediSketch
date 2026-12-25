from copy import deepcopy
import openai
from backends.backend_base import BackendBase
from utils.data_utils import read_image_to_openai_format

class BackendQwen(BackendBase):
    backend_type = 'qwen'
    supported_parser_type = ['compatible_format', 'text_only', 'json_schema', 'raw']

    def __init__(self, **settings):
        super().__init__(**settings)
        self.client = self.create_client(settings)

    def create_client(self, settings):
        assert 'model_name' in settings, "Model name must be specified"
        assert 'base_url' in settings, "Base URL is required to create Qwen client"
        return openai.OpenAI(
            base_url=settings['base_url'],
            api_key=settings.get('api_key', 'EMPTY'),
            timeout=float(settings.get('timeout', 300)),
        )

    def _request_kwargs(self, messages, response_format=None):
        kwargs = {
            'model': self.settings['model_name'],
            'messages': self._translate_messages_format(messages),
            'max_tokens': int(self.settings.get('max_tokens', 4096)),
            'extra_body': {
                'chat_template_kwargs': {
                    'enable_thinking': bool(self.settings.get('enable_thinking', False))
                }
            },
        }
        if response_format is not None:
            kwargs['response_format'] = response_format
        return kwargs
    
    def send_request(self, messages):
        return self.client.chat.completions.create(**self._request_kwargs(messages))
    
    def send_request_with_response_format(self, messages, response_format):
        return self.client.chat.completions.create(
            **self._request_kwargs(messages, response_format=response_format)
        )
    
    def parse_response(self, response, parser_type):
        assert parser_type in self.supported_parser_type, f"parser_type must be one of {self.supported_parser_type}"
        if parser_type == 'text_only':
            return response.choices[0].message.content.strip()
        elif parser_type == 'compatible_format':
            return [{'type': 'text', 'text': response.choices[0].message.content.strip()}]
        elif parser_type == 'json_schema':
            return response.choices[0].message.content
        elif parser_type == 'raw':
            return response
        else:
            raise ValueError(f"Unknown parser_type: {parser_type}")
        
    def _translate_messages_format(self, messages):
        """Translate a message dictionary to the format expected by the Qwen backend."""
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

from abc import ABC, abstractmethod
class BackendBase(ABC):
    backend_type = None  # placeholder for backend type, to be set by subclasses
    supported_parser_type = None # placeholder for supported parser types, to be set by subclasses

    def __init__(self, **settings):
        self.settings = settings

    @abstractmethod
    def send_request(self, input_data):
        pass

    @abstractmethod
    def parse_response(self, response, parser_type):
        pass

    @abstractmethod
    def _translate_messages_format(self, messages):
        pass

    @classmethod
    def support_structured_response(cls):
        return hasattr(cls, 'send_request_with_response_format') and cls.supported_parser_type is not None and 'json_schema' in cls.supported_parser_type

    def translate_message_content_format(self, content):
        """Translate the content of a message to the format expected by the backend.
           Can be used to translate a report from the compatible format to the backend specific format."""
        messages = [{'role': None, 'content': content}]
        translated_messages = self._translate_messages_format(messages)
        return translated_messages[0]['content']
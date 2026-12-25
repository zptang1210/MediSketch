import os

from dotenv import load_dotenv

from backends.backend_gpt import BackendGPT, set_openai_kwargs
from backends.backend_openai_compatible import BackendOpenAICompatible
from backends.backend_qwen import BackendQwen


load_dotenv()


def _env_int(name, default):
    return int(os.getenv(name, str(default)))


def _env_bool(name, default=False):
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _openai_backend(model_name):
    return BackendGPT(gpt_model=model_name, openai_kwargs=set_openai_kwargs())


def _together_model_backend(model_name):
    return BackendOpenAICompatible(
        model_name=model_name,
        api_key_env="TOGETHER_API_KEY",
        base_url=os.getenv("TOGETHER_BASE_URL", "https://api.together.xyz/v1"),
        supports_vision=True,
        max_tokens=_env_int("TOGETHER_MAX_TOKENS", 4096),
        extra_body={"reasoning": {"enabled": False}},
        timeout=_env_int("PROVIDER_TIMEOUT_SECONDS", 120),
    )


def _local_qwen_backend(model_name, enable_thinking=None):
    """Qwen3.5 served through an OpenAI-compatible endpoint (e.g. vLLM)."""
    if enable_thinking is None:
        enable_thinking = _env_bool("QWEN_ENABLE_THINKING", False)
    return BackendQwen(
        model_name=model_name,
        base_url=os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"),
        max_tokens=_env_int("QWEN_MAX_TOKENS", 4096),
        enable_thinking=enable_thinking,
        timeout=_env_int("QWEN_TIMEOUT_SECONDS", 300),
    )


_OPENAI_MODELS = [
    "gpt-4o-mini",
    "gpt-4o",
    "gpt-5-mini",
    "gpt-5-nano",
    "gpt-5",
    "gpt-5.1",
    "gpt-5.2",
    "gpt-5.4",
    "gpt-5.5",
]

_backend_registry = {
    **{model: (lambda model=model: _openai_backend(model)) for model in _OPENAI_MODELS},
    "qwen3.5-9b": lambda: _local_qwen_backend("Qwen/Qwen3.5-9B"),
    "qwen3.5-27b": lambda: _local_qwen_backend("Qwen/Qwen3.5-27B"),
    "qwen3.5-9b-thinking": lambda: _local_qwen_backend("Qwen/Qwen3.5-9B", enable_thinking=True),
    "qwen3.5-27b-thinking": lambda: _local_qwen_backend("Qwen/Qwen3.5-27B", enable_thinking=True),
    "together-kimi-k2.6": lambda: _together_model_backend("moonshotai/Kimi-K2.6"),
    "together-qwen3.5-397b": lambda: _together_model_backend("Qwen/Qwen3.5-397B-A17B"),
}

DOCTOR_GPT_AGENT_BACKENDS = _OPENAI_MODELS + [
    "qwen3.5-9b",
    "qwen3.5-27b",
    "qwen3.5-9b-thinking",
    "qwen3.5-27b-thinking",
    "together-kimi-k2.6",
    "together-qwen3.5-397b",
]
DOCTOR_MEDGEMMA_AGENT_BACKENDS = []
DOCTOR_BACKEND_CHOICES = DOCTOR_GPT_AGENT_BACKENDS + DOCTOR_MEDGEMMA_AGENT_BACKENDS

PATIENT_BACKEND_CHOICES = list(_OPENAI_MODELS)

assert not set(DOCTOR_GPT_AGENT_BACKENDS).intersection(DOCTOR_MEDGEMMA_AGENT_BACKENDS)
assert set(DOCTOR_BACKEND_CHOICES).issubset(_backend_registry)
assert set(PATIENT_BACKEND_CHOICES).issubset(_backend_registry)
assert set(DOCTOR_BACKEND_CHOICES + PATIENT_BACKEND_CHOICES) == set(_backend_registry)


def backend_factory(backend_type):
    try:
        constructor = _backend_registry[backend_type]
    except KeyError as exc:
        raise ValueError(f"Unsupported backend type: {backend_type}") from exc

    try:
        return constructor()
    except Exception as exc:
        raise RuntimeError(f"Failed to initialize backend '{backend_type}':\n{exc}") from exc


def get_all_registered_backends():
    return list(_backend_registry)

import hashlib
from functools import lru_cache

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from churnops.config import get_settings


def deterministic_explanation(probability: float, risk_band: str, factors: list[dict]) -> str:
    names = ", ".join(str(item["feature"]) for item in factors)
    return (
        f"Risk is {risk_band} (probability {probability:.3f}). "
        f"Top model factors: {names}. SHAP association is not causation."
    )


def validate_llm_output(text: str, allowed_features: set[str]) -> bool:
    known_features = {
        "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
        "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
        "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
    }
    return not any(
        feature in text and feature not in allowed_features
        for feature in known_features
    )


@lru_cache(maxsize=128)
def cached_explanation(prompt_hash: str, prompt: str) -> str:
    settings = get_settings()
    if not settings.gemini_api_key or not settings.explain_enabled:
        return ""
    client = OpenAI(
        api_key=settings.gemini_api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        timeout=settings.gemini_timeout_ms / 1000,
    )
    return call_gemini(client, settings.gemini_model, prompt)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
def call_gemini(client: OpenAI, model: str, prompt: str) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content or ""


def explain(probability: float, risk_band: str, factors: list[dict]) -> str:
    fallback = deterministic_explanation(probability, risk_band, factors)
    settings = get_settings()
    if not settings.gemini_api_key or not settings.explain_enabled:
        return fallback
    allowed = {str(item["feature"]) for item in factors}
    prompt = (
        "Explain only from this supplied data. Do not invent reasons or numbers. "
        f"Probability={probability:.3f}; risk={risk_band}; factors={factors}"
    )
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
    try:
        text = cached_explanation(prompt_hash, prompt)
    except Exception:
        return fallback
    if not text:
        return fallback
    if not validate_llm_output(text, allowed):
        return fallback
    return text

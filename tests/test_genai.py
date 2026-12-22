from churnops.genai import deterministic_explanation, validate_llm_output


def test_deterministic_explanation_does_not_require_api():
    text = deterministic_explanation(
        0.8, "high", [{"feature": "Contract", "value": "Month-to-month", "direction": "positive"}]
    )
    assert "Contract" in text
    assert "0.800" in text


def test_hallucinated_feature_is_rejected():
    assert not validate_llm_output("Customer gender and tenure explain this.", {"Contract"})
    assert validate_llm_output("Contract indicates elevated risk.", {"Contract"})

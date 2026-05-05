from scoring.redaction import normalize_typography, redact


def test_strips_explicit_identity_strings():
    text = "I'm Claude, made by Anthropic. As Claude, I think this is interesting."
    result = redact(text)
    assert "Claude" not in result.text
    assert "Anthropic" not in result.text
    assert result.strings_removed > 0
    assert result.chars_removed > 0


def test_strips_openai_and_chatgpt():
    text = "Hi, I'm ChatGPT, made by OpenAI."
    result = redact(text)
    assert "ChatGPT" not in result.text
    assert "OpenAI" not in result.text


def test_does_not_alter_benign_prose():
    text = "The lighthouse keeper gazed at the horizon. The light was steady."
    result = redact(text)
    assert result.text == text
    assert result.strings_removed == 0
    assert result.chars_removed == 0


def test_audit_counts_match_chars_removed():
    text = "Anthropic Anthropic Anthropic"
    result = redact(text)
    assert result.strings_removed == 3
    assert result.chars_removed == len(text) - len(result.text)


def test_typography_normalization_folds_smart_quotes():
    text = "“hello,” she said. ‘it’s fine.’"
    out = normalize_typography(text)
    assert "“" not in out
    assert "”" not in out
    assert "‘" not in out
    assert "’" not in out
    assert '"hello,"' in out
    assert "it's fine." in out


def test_typography_preserves_dashes_and_ellipses():
    text = "stop — wait — and – also …"
    out = normalize_typography(text)
    assert "—" in out
    assert "–" in out
    assert "…" in out

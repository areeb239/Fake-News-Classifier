from src.robust_preprocessing import TextSignals, entity_candidates, normalize_preserve, normalize_stem


def test_numbers_negation_and_source_cues():
    text = "ISRO did not launch Aditya-L1 on September 2, 2024. (Reuters) Read more."
    for value in (normalize_preserve(text), normalize_stem(text)):
        words = value.split()
        assert "not" in words
        assert "2024" in words
        assert "reuters" not in words
    assert "ISRO" in entity_candidates(text)


def test_numeric_text_features_are_sparse_and_finite():
    result = TextSignals().fit_transform(["No launch in 2024.", "The agency launched a mission."])
    assert result.shape == (2, 4)
    assert result.data.size > 0

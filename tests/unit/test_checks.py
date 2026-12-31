import pytest

from llm_eval import checks


@pytest.mark.parametrize(
    ("name", "argument", "answer"),
    [
        ("contains_all", ["Brasilia"], "The capital is Brasília."),
        ("contains_none", ["Rio"], "The capital is Brasília, a serious city."),
        ("final_number", 85, "47 + 38 = 85."),
        ("final_number", 1200, "The total is 1,200"),
        ("language", "pt", "O céu é azul por causa da luz."),
        ("language", "en", "The sky is blue because of the light."),
        ("max_words", 3, "one two three"),
    ],
)
def test_accepts_good_answers(name, argument, answer):
    assert checks.build(name, argument)(answer) is None


@pytest.mark.parametrize(
    ("name", "argument", "answer", "reason"),
    [
        ("contains_all", ["Brasilia"], "It is Rio.", "missing"),
        ("contains_all", ["cat"], "Concatenate the list.", "missing"),
        ("contains_none", ["Rio"], "It is Rio.", "forbidden"),
        ("final_number", 85, "47 + 38 = 86", "expected 85, got 86"),
        ("final_number", 85, "I am not sure", "no number"),
        ("language", "pt", "Hello, how are you?", "not in 'pt'"),
        ("language", "en", "Olá, como você está?", "not in 'en'"),
        ("max_words", 2, "one two three", "3 words"),
    ],
)
def test_explains_bad_answers(name, argument, answer, reason):
    assert reason in checks.build(name, argument)(answer)


def test_rejects_unknown_check():
    with pytest.raises(ValueError, match="Unknown check 'vibes'"):
        checks.build("vibes", True)

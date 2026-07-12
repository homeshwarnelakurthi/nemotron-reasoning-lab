from nemotron_lab.eval.extract import extract_answer, extract_boxed, is_correct


def test_boxed_simple():
    assert extract_boxed(r"reasoning... The final answer is \boxed{42}.") == "42"


def test_boxed_takes_last():
    text = r"first \boxed{1} then corrected to \boxed{2}"
    assert extract_boxed(text) == "2"


def test_boxed_nested_braces():
    assert extract_boxed(r"\boxed{\frac{1}{2}}") == r"\frac{1}{2}"


def test_boxed_unclosed_returns_none():
    assert extract_boxed(r"\boxed{oops") is None


def test_fallback_answer_phrase():
    assert extract_answer("Therefore the final answer is 154.") == "154"


def test_fallback_last_number():
    assert extract_answer("we get 10, then 20, then 30") == "30"


def test_no_answer():
    assert extract_answer("no numbers here") is None


def test_correct_exact_string():
    assert is_correct("154", "154")


def test_correct_with_formatting_noise():
    assert is_correct(" 1,234. ", "1234")
    assert is_correct("$500", "500")


def test_correct_numeric_tolerance():
    assert is_correct("0.3333333334", "0.3333333333", rel_tol=1e-6)
    assert not is_correct("0.34", "0.33", rel_tol=1e-6)


def test_incorrect():
    assert not is_correct("155", "154")
    assert not is_correct(None, "154")

import re
import pytest

from spliter import Spliter


EXAMPLES = [
    {
        "text": "Its consumers and property markets are actually struggling.",
        "chunks": ["Its consumers", "and property markets", "are actually struggling."]
    },
    {
        "text": "On the other hand it is a really risky bet for two reasons.",
        "chunks": ["On the other hand", "it is a really risky bet", "for two reasons."]
    },
    {
        "text": "But now your portfolio is red, red, minus, minus.",
        "chunks": ["But now your portfolio is red, red, minus, minus."]
    },
]

@pytest.mark.integration
@pytest.mark.parametrize("case", EXAMPLES)
def test_split_content_real_llm(case):
    s = Spliter()
    text = case["text"]

    result = s.split_content(text)

    if isinstance(result, dict):
        chunks = result.get("chunks", [])
    else:
        chunks = result

    assert isinstance(chunks, list)
    assert len(chunks) > 0

    assert chunks == case["chunks"]


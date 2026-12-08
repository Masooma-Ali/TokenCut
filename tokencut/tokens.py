"""The ONE place where tokens are counted. Swap the tokenizer here only."""

from functools import lru_cache

import tiktoken

ENCODING_NAME = "o200k_base"  # proxy tokenizer for all providers in Iteration 1


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    # First call downloads the encoding file once, then it is cached on disk.
    return tiktoken.get_encoding(ENCODING_NAME)


def count_tokens(text: str) -> int:
    # [#53] THE ONLY TOKEN COUNTER. tiktoken o200k_base (an OpenAI tokenizer) as a proxy for
    # every provider. It undercounts Claude by ~1.5x, so money is always taken from the
    # provider's billed usage [#36], never from this number.
    if not text:
        return 0
    return len(_encoding().encode(text, disallowed_special=()))

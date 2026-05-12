"""Prompt construction. Loads ShareGPT, trims/pads to exact token lengths.

Each prompt in a cell is distinct (differing prefix tokens) so prefix caching
in vLLM-style engines does not inflate aggregate throughput.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import Iterator, List, Optional

log = logging.getLogger(__name__)

# Fallback corpus if HF dataset is unreachable. ~50 KB of public-domain text.
_FALLBACK_CORPUS = """
The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs.
How vexingly quick daft zebras jump. Sphinx of black quartz judge my vow. The five
boxing wizards jump quickly. We promptly judged antique ivory buckles for the next
prize. A wizard's job is to vex chumps quickly in fog. Bright vixens jump dozy fowl
quack. Crazy Fredrick bought many very exquisite opal jewels. Sixty zippers were
quickly picked from the woven jute bag. The job requires extra pluck and zeal from
every young wage earner. We promptly judged antique ivory buckles for the next
prize at the colonial fair. Many big jackdaws quickly zipped over the fox pen.
""".strip()


@dataclass
class PromptSet:
    """A set of distinct prompts targeting the same length."""

    prompt_tokens: int
    prompts: List[str]

    def __iter__(self) -> Iterator[str]:
        return iter(self.prompts)

    def __len__(self) -> int:
        return len(self.prompts)


def _load_sharegpt_strings(min_chars: int) -> List[str]:
    """Pull a usable text corpus. Tries ShareGPT first, falls back to public text."""
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset(
            "anon8231489123/ShareGPT_Vicuna_unfiltered",
            data_files="ShareGPT_V3_unfiltered_cleaned_split.json",
            split="train",
        )
        strings: List[str] = []
        for row in ds:  # type: ignore[assignment]
            convs = row.get("conversations") or []
            for turn in convs:
                txt = (turn.get("value") or "").strip()
                if txt:
                    strings.append(txt)
            if sum(len(s) for s in strings) >= min_chars * 4:
                break
        if strings:
            return strings
    except Exception as e:
        log.warning("ShareGPT load failed (%s); using fallback corpus", e)
    return [_FALLBACK_CORPUS]


class PromptBuilder:
    """Builds token-exact prompts using a HF tokenizer.

    Prompts are assembled as: <unique_prefix> + <padding_text>, then trimmed/extended
    to exactly `prompt_tokens` ids.
    """

    def __init__(self, tokenizer_id: str, seed: int = 42):
        self.seed = seed
        self.rng = random.Random(seed)
        self._tok = self._load_tokenizer(tokenizer_id)
        self._corpus = _load_sharegpt_strings(min_chars=200_000)
        self.rng.shuffle(self._corpus)
        self._corpus_text = "\n\n".join(self._corpus)

    @staticmethod
    def _load_tokenizer(tokenizer_id: str):
        try:
            from transformers import AutoTokenizer  # type: ignore

            return AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=True)
        except Exception as e:
            log.warning("Tokenizer %s failed to load (%s); using char-length heuristic", tokenizer_id, e)
            return None

    def _encode_len(self, text: str) -> int:
        if self._tok is None:
            # Rough heuristic: ~4 chars/token for English.
            return max(1, len(text) // 4)
        return len(self._tok.encode(text, add_special_tokens=False))

    def _decode(self, ids: list[int]) -> str:
        if self._tok is None:
            raise RuntimeError("decode requires a tokenizer")
        return self._tok.decode(ids, skip_special_tokens=True)

    def _build_one(self, target_tokens: int, unique_seed: str) -> str:
        unique_prefix = f"[Request #{unique_seed}] Please summarize the following text in detail.\n\n"

        if self._tok is None:
            prefix_chars = len(unique_prefix)
            target_chars = max(prefix_chars, target_tokens * 4)
            offset = self.rng.randrange(0, max(1, len(self._corpus_text) - target_chars))
            return unique_prefix + self._corpus_text[offset : offset + (target_chars - prefix_chars)]

        prefix_ids = self._tok.encode(unique_prefix, add_special_tokens=False)
        prefix_len = len(prefix_ids)
        if prefix_len >= target_tokens:
            return self._decode(prefix_ids[:target_tokens])

        offset = self.rng.randrange(0, max(1, len(self._corpus_text) // 2))
        chunk = self._corpus_text[offset:]
        body_ids = self._tok.encode(chunk, add_special_tokens=False)

        need = target_tokens - prefix_len
        while len(body_ids) < need:
            body_ids += body_ids  # double until enough
        body_ids = body_ids[:need]

        return self._decode(prefix_ids + body_ids)

    def build(self, prompt_tokens: int, count: int, cell_tag: str = "") -> PromptSet:
        """Return `count` distinct prompts each ~prompt_tokens long."""
        prompts = []
        for i in range(count):
            seed_tag = f"{cell_tag}-{i}-{self.rng.randrange(10**9)}"
            text = self._build_one(prompt_tokens, seed_tag)
            actual = self._encode_len(text)
            if abs(actual - prompt_tokens) > max(8, prompt_tokens * 0.02):
                log.debug("prompt length drift: target=%d actual=%d", prompt_tokens, actual)
            prompts.append(text)
        return PromptSet(prompt_tokens=prompt_tokens, prompts=prompts)


def token_count_estimator(tokenizer_id: Optional[str] = None):
    """Returns a callable str -> int for output-token counting fallback."""
    tok = None
    if tokenizer_id:
        try:
            from transformers import AutoTokenizer  # type: ignore

            tok = AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=True)
        except Exception:
            tok = None

    def count(text: str) -> int:
        if tok is None:
            return max(1, len(text) // 4)
        return len(tok.encode(text, add_special_tokens=False))

    return count

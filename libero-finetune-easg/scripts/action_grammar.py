"""Qwen BPE prefix constraints for the LIBERO EASG action language."""

from functools import lru_cache
import re

from tcp_action import ACTION_PATTERN


class ActionTokenGrammar:
    def __init__(self, tokenizer, eos_token_ids):
        import regex

        # Two integer digits cover every scaled LIBERO command (< 50 degrees).
        # The bound also guarantees that greedy decoding reaches EOS within 128 tokens.
        self.pattern = regex.compile(ACTION_PATTERN.replace("[0-9]+", "[0-9]{1,2}"))
        self.eos = list(eos_token_ids)
        # Qwen encodes separators and signs together (e.g. ',-'). Accept the
        # actual token pieces used for SFT as well as their single characters.
        self.pieces = {idx: piece for piece, idx in tokenizer.get_vocab().items()
                       if re.fullmatch(r"[0-9+.,|\-]{1,6}", piece)}
        self.allowed = lru_cache(maxsize=1024)(self._allowed)

    def _allowed(self, prefix):
        match = self.pattern.fullmatch(prefix, partial=True)
        if match is None:
            raise ValueError(f"Invalid EASG action prefix {prefix!r}")
        if not match.partial:
            return self.eos
        return [idx for idx, piece in self.pieces.items()
                if self.pattern.fullmatch(prefix + piece, partial=True) is not None]

    def allowed_next_token_ids(self, generated_token_ids):
        return self.allowed("".join(self.pieces[int(idx)] for idx in generated_token_ids))

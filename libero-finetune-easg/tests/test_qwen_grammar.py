import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@unittest.skipUnless(os.environ.get("MODEL_PATH"), "set MODEL_PATH to test the base model tokenizer")
class QwenGrammarTest(unittest.TestCase):
    def test_real_tokenizer_and_weight_masks(self):
        from transformers import AutoTokenizer
        from action_grammar import ActionTokenGrammar
        from finetune import ASSISTANT_START, action_token_annotations

        tok = AutoTokenizer.from_pretrained(os.environ["MODEL_PATH"])
        grammar = ActionTokenGrammar(tok, [tok.eos_token_id])
        answer = "0|+0.40,-0.10,+0.91,+6.00|+0.00,+0.00,+1.00,-45.00|+1.00"
        ids = tok.encode(answer, add_special_tokens=False)
        prefix = []
        for token in ids:
            self.assertIn(token, grammar.allowed_next_token_ids(prefix))
            self.assertNotIn(tok.eos_token_id, grammar.allowed_next_token_ids(prefix))
            prefix.append(token)
        self.assertEqual(grammar.allowed_next_token_ids(prefix), [tok.eos_token_id])
        tags = [{"role": "assistant", "content": answer}]
        full = tok.encode(ASSISTANT_START + answer, add_special_tokens=False)
        signs, digits, gripper = action_token_annotations(tok, full, tags)
        self.assertEqual(sum(signs), 9)
        self.assertEqual(sum(digits), 28)
        self.assertEqual(tok.decode([t for t, weight in zip(full, gripper) if weight]), "+1.00")

"""Count saved output text with each generator's pinned tokenizer."""
from functools import lru_cache
from transformers import AutoTokenizer
from judge_common import load_environment
import os

@lru_cache(maxsize=4)
def tokenizer(model, revision):
    load_environment()
    return AutoTokenizer.from_pretrained(model, revision=revision,
        token=os.environ.get('HF_TOKEN') or None, trust_remote_code=False)

def counter(document):
    tok = tokenizer(document['model'], document['model_revision'])
    def count(text):
        if not isinstance(text, str) or not text:
            return float('nan')
        return len(tok.encode(text, add_special_tokens=False))
    return count

def strategy_tokens(record, count):
    failed_draft = record.get('retry', {}).get('outcome') == 'draft_failed'
    final = 0 if failed_draft else count(record.get('raw_model_output'))
    draft = count(record.get('draft_raw_model_output')) if record['prompt_strategy'] == 'verification' else 0
    return final + draft

"""How much text fits in a prompt."""



# Prompts are sized so prompt + reply fit the model's context window
# (config.llm.context_tokens). Measured on circular pages with gemma4:e4b, one
# token is 3.0-4.6 characters; the low end keeps the estimate on the safe side.
CHARS_PER_TOKEN = 3.0
# Chat template and prompt framing not counted in the texts passed to char_budget.
PROMPT_OVERHEAD_TOKENS = 48


def char_budget(context_tokens: int, *texts: str, reply_tokens: int) -> int:
    """Characters left for the variable part of a prompt after fixed texts and the reply."""
    used = sum(len(text) for text in texts) / CHARS_PER_TOKEN
    tokens = context_tokens - used - reply_tokens - PROMPT_OVERHEAD_TOKENS
    return max(0, int(tokens * CHARS_PER_TOKEN))

"""
Anthropic API pricing per million tokens, as of May 2026.

Source: https://www.anthropic.com/pricing
Update this file when Anthropic changes prices (historically ~2x per year).

Prices are in USD per 1,000,000 tokens.
"""

# Maps model ID (as it appears in JSONL) to per-million-token prices.
PRICING: dict[str, dict[str, float]] = {
    "claude-opus-4-7": {
        "input": 15.00,
        "output": 75.00,
        "cache_write_5m": 18.75,    # 1.25x input
        "cache_write_1h": 30.00,    # 2x input
        "cache_read": 1.50,         # 0.1x input
    },
    "claude-opus-4-6": {
        "input": 15.00,
        "output": 75.00,
        "cache_write_5m": 18.75,
        "cache_write_1h": 30.00,
        "cache_read": 1.50,
    },
    "claude-sonnet-4-6": {
        "input": 3.00,
        "output": 15.00,
        "cache_write_5m": 3.75,
        "cache_write_1h": 6.00,
        "cache_read": 0.30,
    },
    "claude-haiku-4-5": {
        "input": 1.00,
        "output": 5.00,
        "cache_write_5m": 1.25,
        "cache_write_1h": 2.00,
        "cache_read": 0.10,
    },
}


def cost_for_turn(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_creation_tokens: int = 0,
) -> float:
    """
    Calculate the USD cost of a single turn.

    Returns 0.0 if the model isn't in our pricing table — we don't want
    a missing entry to crash receipt generation.
    """
    if model not in PRICING:
        return 0.0

    rates = PRICING[model]
    # We assume cache_creation_tokens are 5m cache writes by default.
    # Claude Code logs distinguish 1h vs 5m in the usage object — we'll
    # refine this when we parse those fields in detail.
    cost = (
        (input_tokens / 1_000_000) * rates["input"]
        + (output_tokens / 1_000_000) * rates["output"]
        + (cache_read_tokens / 1_000_000) * rates["cache_read"]
        + (cache_creation_tokens / 1_000_000) * rates["cache_write_5m"]
    )
    return round(cost, 4)
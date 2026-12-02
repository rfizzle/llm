#!/usr/bin/env python3
"""Regenerate the model-data snapshot the pricing package embeds.

The snapshot is the public LiteLLM table trimmed to the providers the library speaks
and the fields it reads, so a fresh or offline install still knows what a
model costs and how it spells its thinking level. The downloaded table is
overlaid on it at runtime; this file is the floor, not the source of truth.

Usage: scripts/model-data.py [path-to-full-table.json] > pricing/models.json
With no argument the table is fetched from GitHub.
"""

import json
import re
import sys
import urllib.request

URL = "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"

# A model whose provider bills a whole request at a second set of rates once
# its prompt reaches a size carries one key per rate, with the threshold in
# the name: input_cost_per_token_above_272k_tokens. The anchor keeps out the
# service-tier keys (_batches, _flex, _priority) and the cache-retention
# ones (_above_1hr), which are not a context threshold.
TIER_KEY = re.compile(
    r"^(input_cost_per_token|output_cost_per_token|cache_read_input_token_cost"
    r"|cache_creation_input_token_cost)_above_(\d+)k_tokens$"
)

PROVIDERS = {"anthropic", "openai", "gemini", "vertex_ai-language-models", "openrouter"}

FIELDS = [
    "input_cost_per_token",
    "output_cost_per_token",
    # What a cached prefix costs to read back and to write. Without them a
    # session that caches its prompt is billed as though it had not.
    "cache_read_input_token_cost",
    "cache_creation_input_token_cost",
    "max_input_tokens",
    "max_output_tokens",
    "supports_reasoning",
    "supports_adaptive_thinking",
    "supports_legacy_thinking",
    "thinking_always_on",
    "supports_xhigh_reasoning_effort",
    "supports_max_reasoning_effort",
    "supports_minimal_reasoning_effort",
    "supports_none_reasoning_effort",
]


def main():
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            table = json.load(f)
    else:
        with urllib.request.urlopen(URL, timeout=30) as r:
            table = json.load(r)

    out = {}
    for key, entry in sorted(table.items()):
        if not isinstance(entry, dict) or entry.get("mode") != "chat":
            continue
        if entry.get("litellm_provider") not in PROVIDERS:
            continue
        if entry.get("litellm_provider") == "vertex_ai-language-models" and not key.startswith("gemini"):
            continue
        kept = {f: entry[f] for f in FIELDS if f in entry}
        kept.update({k: v for k, v in entry.items() if TIER_KEY.match(k)})
        if not kept:
            continue
        out[key] = kept

    json.dump(out, sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Regenerate the model-data snapshot the pricing package embeds.

The snapshot is the public LiteLLM table trimmed to the providers the library speaks
and the fields it reads, so a fresh or offline install still knows what a
model costs and how it spells its thinking level. The downloaded table is
overlaid on it at runtime; this file is the floor, not the source of truth.

The new snapshot is merged into the old one, never swapped for it. A model
that drops out of the public table would become unpriced, and unpriced spend
is not capped, so:

  - a model the public table lists replaces its old entry whole (new prices,
    tier keys and context sizes win);
  - a model the old snapshot has and the public table no longer lists is kept
    unchanged, though its prices may since have changed upstream;
  - for a model in both, a supports_* flag the old entry had true and the new
    entry omits is kept, since a capability a shipped model had does not
    vanish because a table stopped writing it; a flag the new entry sets to
    false is honoured, and any other field is the new entry's.

A summary goes to stderr, and the script exits 1 if the merge is smaller than
the snapshot it started from.

Usage: scripts/model-data.py [--old pricing/models.json] [path-to-full-table.json] > new.json
The old snapshot defaults to pricing/models.json beside this script. With no
table path the table is fetched from GitHub. `make model-data` writes through
a temporary file, because the old snapshot is read while the new one is made.
"""

import json
import os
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


def trim(table):
    """The entries of the public table the snapshot keeps, trimmed."""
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
    return out


def merge(old, new):
    """Merge new into old. Returns (merged, added, replaced, kept, sticky),
    where sticky is a list of (model, flag) pairs kept from the old entry."""
    merged = {}
    added, replaced, kept, sticky = [], [], [], []
    for key, entry in new.items():
        entry = dict(entry)
        if key in old:
            replaced.append(key)
            for flag, value in old[key].items():
                if flag.startswith("supports_") and value is True and flag not in entry:
                    entry[flag] = True
                    sticky.append((key, flag))
        else:
            added.append(key)
        merged[key] = entry
    for key, entry in old.items():
        if key not in new:
            merged[key] = entry
            kept.append(key)
    return merged, sorted(added), sorted(replaced), sorted(kept), sticky


def names(keys):
    if len(keys) <= 20:
        return ", ".join(keys)
    return ", ".join(keys[:20]) + " and %d more" % (len(keys) - 20)


def main():
    args = sys.argv[1:]
    old_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pricing", "models.json")
    if len(args) >= 2 and args[0] == "--old":
        old_path = args[1]
        args = args[2:]
    if args:
        with open(args[0]) as f:
            table = json.load(f)
    else:
        with urllib.request.urlopen(URL, timeout=30) as r:
            table = json.load(r)

    try:
        with open(old_path) as f:
            old = json.load(f)
    except FileNotFoundError:
        old = {}

    merged, added, replaced, kept, sticky = merge(old, trim(table))
    err = sys.stderr
    err.write("model-data: %d entries added, %d replaced, %d kept because absent upstream\n"
              % (len(added), len(replaced), len(kept)))
    if kept:
        err.write("model-data: kept: %s\n" % names(kept))
    for model, flag in sticky:
        err.write("model-data: kept %s on %s (omitted upstream)\n" % (flag, model))
    if len(merged) < len(old):
        err.write("model-data: merged snapshot is smaller than the old one; refusing\n")
        sys.exit(1)

    json.dump(merged, sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()

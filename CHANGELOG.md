# Changelog

All notable changes to this module are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the module is
versioned by tags.

## [0.8.1] - 2026-12-03

v0.8.1 is v0.8.0 plus the v0.7.1 fix. Use v0.8.1 rather than v0.8.0.

### Added

- A request is priced by its context tier. A model's price entry can carry a
  prompt-token threshold and long-context rates. `Table.PriceTokens` reports
  the tier a request fell in, and `Price` is tier-aware. `Cost` and
  `CostTokens` remain the standard rate card.

### Changed

- The model data is refreshed. The generator now merges, so a model the
  upstream table drops keeps its entry.

## [0.7.1] - 2026-11-15

### Fixed

- `ResolveOpts.HTTPClient` is honoured by every provider constructor, not only
  the ChatGPT plan route. The OpenRouter, OpenAI, OpenAI-compatible, Anthropic,
  Gemini and Responses providers built their own client and ignored it. A given
  client now carries every request (OpenRouter and OpenAI layer their header
  and cache transports over its transport, keeping its timeout and redirect
  policy). With no client given, behaviour is unchanged.

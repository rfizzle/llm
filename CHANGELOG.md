# Changelog

All notable changes to this module are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the module is
versioned by tags.

## [0.11.0] - 2026-12-09

### Added

- `failure.ClassDeclined` and `failure.ErrDeclined`, the class of a reply the
  provider declined. Every backend sets it on a refusal, a blocked prompt or
  a content filter, so an application can tell one from an unknown failure
  with `errors.Is`. It is not recoverable, and words that streamed before it
  are not a reply to continue.

### Changed

- A reply the provider declined ends the turn in a failure that says why, on
  every backend. The Anthropic backend already did this. The Gemini backend
  now does for a prompt the API blocked and for a reply it ended on a safety,
  recitation, blocklist, prohibited-content or protected-identifier reason;
  the chat-completions backends and the Responses backend now do for a
  content filter. The message is "request was declined by the model's safety
  system" followed by the reason. Words that streamed before it are still
  delivered. These turns used to end as a finished reply with the
  `StopRefusal` stop reason, which no backend delivers any more; the constant
  stays.

### Removed

- `ResolveOpts.DropThoughtSignatures`, added in 0.10.0. The gateway it was
  meant for carries the signature inside the tool-call id on the
  chat-completions wire, which the option never touched. Thought signatures
  are carried and replayed as before, `ContentSignature` included.

## [0.10.0] - 2026-12-09

### Added

- `Message.ContentSignature` and `StreamEvent.ContentSignature`. The Gemini
  backend now keeps a thought signature that arrives on a reply's text, which
  it used to drop, delivers it on the terminal event and replays it on that
  message's text in the next request. An application carries it by copying
  the event's value onto the assistant message it keeps. No other backend
  reads or writes the field.
- `ResolveOpts.DropThoughtSignatures`, off by default and read only by the
  Gemini backend, for an endpoint that mishandles thought signatures. With it
  on, no signature or reasoning block is taken from a reply and none from the
  history is sent. The one signature still sent is Google's documented
  placeholder on a function call, for a model that is not Gemini 1.x or 2.x,
  because those models refuse a call without one. The placeholder's form on
  the wire has not been confirmed against the live API.
- `failure.APIError.Class`. A reader that already knows what a failure is can
  fix its class, and the classifier takes it over the status and the message.

### Changed

- A 429 that names a wait is classed as a rate limit, whatever its wording,
  on every provider. A 429 with quota wording and no wait is still quota.
- A stream whose consumer stopped reading is released. Once the stream's
  context has ended, by cancellation or by the idle deadline, a send waits
  five more seconds for the consumer and then gives up, closing the
  connection. A consumer that stops early should cancel its context. With the
  idle deadline disabled and no cancellation, a stream nobody reads is still
  held until the provider ends it.
- A requested wait on a failure is at most 24 hours.

### Fixed

- A reply with status 200 that is not an event stream is always classed as
  malformed. Its class was chosen from the body it quotes, so a gateway's
  page saying "try again later" was classed as overloaded and retried.
- A reply that was an event stream and carried no event says so, instead of
  saying it was not an event stream.
- A refused redirect's message names the address the redirect pointed at and
  says to set the base URL there. It used to be the redirect's own page, or
  only the status.
- The code, param and request id a failure copies from an endpoint are
  bounded in length.
- With thought signatures dropped, the turns on either side of a removed
  thinking-only turn are joined when they are one role, so a request does not
  carry two of a role in a row.

## [0.9.0] - 2026-12-09

Every backend now speaks its provider's wire over `net/http`. The module no
longer requires a vendor SDK: its only third-party module is
`golang.org/x/sys`. This release changes exported constructors and several
behaviours, so read the Changed and Removed sections before upgrading.

### Added

- `anthropic.Config`, `openai.Config`, `compat.Config`, `openrouter.Config`
  and `responses.Config`. Each is taken by that package's `NewWith` (or
  `NewChatWith`), carries the idle deadline as `StreamIdleSeconds`, and is
  read without consulting the environment.
- `failure.APIError.RetryAfter`. A backend fills it from the response's
  `retry-after-ms` or `retry-after` header, and Gemini also from the error's
  retry detail. A failure's `RetryAfter` prefers it over a wait read from the
  message.
- `failure.Redacted`, the marker that stands in for a credential in a
  failure's text.
- `make deps-check`, run by `make ci`, fails when any package links something
  besides the standard library, this module and `golang.org/x/sys`.

### Changed

- **Constructors take one struct.** `anthropic.NewWith`, `compat.NewWith`,
  `openrouter.NewWith`, `openai.NewChatWith` and `responses.NewWith` take
  their package's `Config` instead of an SDK client or positional strings.
  Pass the HTTP client, key, base URL, model, name and idle seconds there, and
  drop the `SetStreamIdle` call that followed.
- **A failure unwraps to `*failure.APIError`**, never to an SDK's error type,
  on every backend. It carries the status, the endpoint's message and, where
  the endpoint sent them, the code, param, request id and requested wait.
- **Redirects are refused** on every provider request, including model
  listing and the Decisions call. A redirect comes back as a failure with its
  3xx status. The caller's client is copied, not changed.
- **A request is sent once.** The Anthropic SDK retried a failed request twice
  on its own; a transient 429, 5xx or dropped connection now reaches the
  caller on the first failure, as a recoverable class.
- **A credential is redacted from a failure's text.** If an endpoint's error
  echoes the configured key, or the ChatGPT plan's bearer, the failure shows
  `[redacted]` in its place. Only that exact credential is replaced.
- A base URL from the provider's own variable (`ANTHROPIC_BASE_URL`,
  `GOOGLE_GEMINI_BASE_URL`) now takes precedence over one from the config
  file, as on the other backends. The Gemini backend now honours
  `ResolveOpts.BaseURL` and `ConfigBaseURL`, which it used to ignore.
- A stream is read one `data:` line at a time on the chat-completions,
  Responses and Gemini dialects, so a chunk does not wait for a blank line.
- Chat-completions requests send a temperature of zero when one is set, send
  empty content as an empty string, and no longer refuse a temperature for a
  reasoning model on the client side.
- `compat` and `openrouter` no longer import `openai`, so importing one of
  them no longer registers the `openai` provider.
- A Gemini function call's arguments are passed through as the model wrote
  them; a call with no arguments now carries `{}`.

### Removed

- `anthropic.NewNamed` and `compat.NewNamed`: set `Name` on the `Config`.
- `openai.ChatMessages`, `openai.ChatTools`, `openai.StreamChat`, the
  package-level `openai.ListModels` and `openai.NewPromptCacheTransport`. The
  prompt-cache fields are now set on the request.
- `failure.ErrorShape` and `failure.RegisterErrorShape`. No backend has an SDK
  error shape to register.
- The requirements on `github.com/anthropics/anthropic-sdk-go`,
  `google.golang.org/genai` and `github.com/sashabaranov/go-openai`.

### Fixed

- A reply with status 200 that is not an event stream fails with the content
  type it carried, on every dialect. It used to end as an empty reply with no
  error.
- A stream that reports an error part-way fails the turn on the
  chat-completions and Gemini dialects, and a broken Gemini connection is no
  longer read as a clean end.
- A tool call the stream was cut inside is dropped instead of being returned
  with empty arguments. A call the model finished is still delivered as
  written, whether or not its arguments parse.
- A Responses stream frame that is not JSON fails the turn instead of being
  skipped.
- Gemini: a blocked prompt is reported as a refusal instead of an empty
  reply; thinking tokens are counted as output tokens; the configured cache
  lifetime is sent when a cache is created; and a cache-create call that never
  answers is abandoned at the idle deadline instead of blocking every turn on
  the provider.
- An Anthropic stream event may no longer accumulate data without bound.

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

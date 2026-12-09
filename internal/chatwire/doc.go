// Package chatwire is the chat-completions wire the OpenAI-shaped dialects
// share: the request they build, the messages and tools it carries, the
// client that sends it, the stream reader, the model list and the reading of
// a refusal. The dialects differ in a header, a ceiling field and a cache
// transport, not in this; so it exists once, and none of them imports another.
//
// It is not an API. The types are what the wire carries and nothing a caller
// builds; each dialect's own package is what an application imports.
//
// See docs/architecture.md#chat-completions-share-one-wire.
package chatwire

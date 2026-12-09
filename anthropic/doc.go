// Package anthropic is the Anthropic Messages API backend: streaming,
// extended thinking, tool use, the prompt-cache markers the API needs placed
// on the request, and the API's own refusals read into the failure taxonomy.
// It speaks the API over net/http and its own event-stream reader, and sends
// each request once: whether to ask again is the caller's.
//
// Import it for its side effect to make "anthropic" resolvable by llm.Resolve:
//
//	import _ "github.com/rfizzle/llm/anthropic"
//
// An app that holds an HTTP client of its own, or serves the API behind a
// gateway, builds the provider with NewWith and a Config instead. NewWith
// reads nothing from the environment.
package anthropic

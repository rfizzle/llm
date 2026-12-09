// Package openai is the OpenAI chat-completions backend. It also holds the
// Decisions API wire and the prompt-cache floor the Responses backend reads.
// The Responses API and the ChatGPT plan route are llm/openai/responses.
//
// The request, the stream and the refusal are the chat-completions wire every
// dialect shares, written once beneath the backends. A request is sent once
// over net/http, with no SDK under it, and the client it is given is copied so
// that it never follows a redirect.
//
// Import it for its side effect to make "openai" resolvable by llm.Resolve:
//
//	import _ "github.com/rfizzle/llm/openai"
//
// See docs/architecture.md#chat-completions-share-one-wire.
package openai

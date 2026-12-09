// Package openrouter is the OpenRouter backend: chat completions over
// net/http, sharing the wire with the other chat-completions backends, the
// attribution headers the gateway asks for, a stable session key per
// conversation, and the cache markers for the models it routes to the
// Messages API.
//
// Import it for its side effect to make "openrouter" resolvable by
// llm.Resolve:
//
//	import _ "github.com/rfizzle/llm/openrouter"
//
// See docs/architecture.md#chat-completions-share-one-wire.
package openrouter

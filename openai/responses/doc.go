// Package responses is the OpenAI Responses API backend and the ChatGPT
// plan route, which is a mode of the same provider. It reads the Decisions API
// wire from llm/openai, and lists models and reads a refusal over the wire the
// chat dialects share.
//
// Import it for its side effect to make "openai-responses" and "chatgpt"
// resolvable by llm.Resolve:
//
//	import _ "github.com/rfizzle/llm/openai/responses"
package responses

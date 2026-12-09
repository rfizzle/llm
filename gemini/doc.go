// Package gemini is the Google Gemini backend: streaming, thinking, tool use,
// the context cache for a long fixed head, and the API's own refusals read into
// the failure taxonomy. It speaks the Gemini API over net/http and its own
// event-stream reader, and sends each request once: whether to ask again is
// the caller's.
//
// Import it for its side effect to make "gemini" resolvable by llm.Resolve:
//
//	import _ "github.com/rfizzle/llm/gemini"
//
// The thought signatures the API attaches to a function call, to thinking and
// to the reply's text are carried and sent back on the part they arrived on, as
// received. A caller whose gateway mishandles them sets
// llm.ResolveOpts.DropThoughtSignatures: nothing signed is then read or sent,
// except that the first function call of each step of the current turn carries
// Google's documented placeholder, which a model after Gemini 2 refuses a call
// without.
//
// The API is addressed by the base URL the caller passes, else the
// GOOGLE_GEMINI_BASE_URL variable, else the config file's, else Google's own.
// The key travels in a header and never in the address.
package gemini

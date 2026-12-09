// Package httpclient holds the rule every backend applies to the client it
// was handed.
//
// A request to a provider carries the key, and the prompt, to the address the
// caller configured and to no other. A redirect would take both elsewhere:
// net/http strips only the Authorization, Cookie and WWW-Authenticate headers
// from one that crosses hosts, so a key in a header of the provider's own
// choosing travels on, and a 307 or 308 re-posts the whole body. So a
// provider's client refuses to follow one, and the redirect comes back as an
// answer that is not 200, which is a failure carrying its status.
//
// See docs/architecture.md#failures-retry-and-keep-alive.
package httpclient

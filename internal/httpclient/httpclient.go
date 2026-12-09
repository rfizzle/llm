package httpclient

import "net/http"

// NoRedirect returns a copy of c that never follows a redirect; a nil c is a
// plain client. The caller's client is not changed: it may carry other
// traffic that does want its redirects.
func NoRedirect(c *http.Client) *http.Client {
	var out http.Client
	if c != nil {
		out = *c
	}
	out.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	return &out
}

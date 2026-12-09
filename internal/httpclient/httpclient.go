package httpclient

import (
	"fmt"
	"net/http"
)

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

// Refused words the answer a refused redirect leaves behind: the status and
// the address it pointed at, which is what whoever configured the base URL
// needs. It is empty for a status that is not a redirect. The page that came
// with a redirect says nothing a person can act on, so this is said instead.
func Refused(status int, header http.Header) string {
	switch status {
	case http.StatusMovedPermanently, http.StatusFound, http.StatusSeeOther,
		http.StatusTemporaryRedirect, http.StatusPermanentRedirect:
	default:
		return ""
	}
	to := header.Get("Location")
	if to == "" {
		return fmt.Sprintf("the endpoint answered HTTP %d, a redirect that named no address; a provider request does not follow redirects", status)
	}
	return fmt.Sprintf("the endpoint answered HTTP %d, a redirect to %s; a provider request does not follow redirects, so set the base URL to the address that answers", status, to)
}

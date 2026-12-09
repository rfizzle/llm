package sse

import (
	"fmt"
	"net/http"
	"strings"

	"github.com/rfizzle/llm/failure"
)

// excerptBytes bounds how much of a reply that was not a stream is quoted back.
const excerptBytes = 256

// keyRoom is the least a Head holds beyond the excerpt, so a key that begins
// inside the excerpt and ends past it is found whole and redacted rather
// than quoted by its first bytes. A longer key is given its own length.
const keyRoom = 512

// Head keeps the first bytes written to it, so a reply that turns out not to
// be what was promised can be quoted without having been held whole. Tee the
// body into one.
type Head struct {
	buf   []byte
	limit int
}

// NewHead returns a Head that holds the excerpt and a whole key beyond it,
// whatever the key's length, so a key that begins inside the excerpt is
// either present in full or not there at all.
func NewHead(key string) *Head {
	return &Head{limit: excerptBytes + max(keyRoom, len(key))}
}

func (h *Head) Write(p []byte) (int, error) {
	limit := h.limit
	if limit == 0 {
		limit = excerptBytes + keyRoom
	}
	if room := limit - len(h.buf); room > 0 {
		h.buf = append(h.buf, p[:min(room, len(p))]...)
	}
	return len(p), nil
}

// isEventStream reports whether a Content-Type names an event stream, whatever
// parameters follow the media type.
func isEventStream(contentType string) bool {
	media, _, _ := strings.Cut(contentType, ";")
	return strings.EqualFold(strings.TrimSpace(media), "text/event-stream")
}

// NotAStream is the refusal for a 200 that carried no event stream: a gateway's
// page, a proxy's JSON, an empty body. It says what the response claimed to be
// and how it began, which is what whoever reads it needs to find the gateway
// that answered. The status is the 200 it came with, and the class is the
// malformed one whatever the quoted body says. A reply that was an event
// stream and held no event is worded as that. what names the dialect's stream, as in
// "Messages API".
//
// The key the provider was configured with is replaced where it appears in the
// excerpt, because a gateway's page may echo the request that carried it. Only
// that exact key is: recognising a secret by its shape is the application's.
func NotAStream(resp *http.Response, began *Head, what, key string) *failure.APIError {
	text := string(began.buf)
	if key != "" {
		text = strings.ReplaceAll(text, key, failure.Redacted)
		// A key cut by the end of what was held is a prefix of itself, and
		// is dropped rather than quoted.
		for n := min(len(key)-1, len(text)); n > 0; n-- {
			if strings.HasSuffix(text, key[:n]) {
				text = text[:len(text)-n]
				break
			}
		}
	}
	excerpt := strings.Join(strings.Fields(strings.ToValidUTF8(text, "")), " ")
	if excerpt == "" {
		excerpt = "an empty body"
	} else if len(excerpt) > excerptBytes {
		excerpt = strings.ToValidUTF8(excerpt[:excerptBytes], "") + "..."
	}
	contentType := resp.Header.Get("Content-Type")
	message := fmt.Sprintf("not a %s event stream: cannot unmarshal a response with Content-Type %q, which began %s",
		what, contentType, excerpt)
	if isEventStream(contentType) {
		// It was the stream it said it was, and held nothing to read.
		message = fmt.Sprintf("an empty %s event stream: the response had Content-Type %q and carried no event, and began %s",
			what, contentType, excerpt)
	}
	// The class is fixed here. Left to the message, it would be chosen by
	// whatever the quoted page happens to say.
	return &failure.APIError{Status: resp.StatusCode, Message: message, Class: failure.ClassMalformed}
}

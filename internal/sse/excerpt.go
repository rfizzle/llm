package sse

import (
	"fmt"
	"net/http"
	"strings"

	"github.com/rfizzle/llm/failure"
)

// excerptBytes bounds how much of a reply that was not a stream is quoted back.
const excerptBytes = 256

// keyRoom is how much more than the excerpt a Head holds, so a key that
// begins inside the excerpt and ends past it is found whole and redacted
// rather than quoted by its first bytes.
const keyRoom = 512

// Head keeps the first bytes written to it, so a reply that turns out not to
// be what was promised can be quoted without having been held whole. Tee the
// body into one.
type Head struct{ buf []byte }

func (h *Head) Write(p []byte) (int, error) {
	if room := excerptBytes + keyRoom - len(h.buf); room > 0 {
		h.buf = append(h.buf, p[:min(room, len(p))]...)
	}
	return len(p), nil
}

// NotAStream is the refusal for a 200 that carried no event stream: a gateway's
// page, a proxy's JSON, an empty body. It says what the response claimed to be
// and how it began, which is what whoever reads it needs to find the gateway
// that answered. The status is the 200 it came with; the words are what class
// it takes, which is the malformed one. what names the dialect's stream, as in
// "Messages API".
//
// The key the provider was configured with is replaced where it appears in the
// excerpt, because a gateway's page may echo the request that carried it. Only
// that exact key is: recognising a secret by its shape is the application's.
func NotAStream(resp *http.Response, began *Head, what, key string) *failure.APIError {
	text := string(began.buf)
	if key != "" {
		text = strings.ReplaceAll(text, key, failure.Redacted)
	}
	excerpt := strings.Join(strings.Fields(strings.ToValidUTF8(text, "")), " ")
	if excerpt == "" {
		excerpt = "an empty body"
	} else if len(excerpt) > excerptBytes {
		excerpt = strings.ToValidUTF8(excerpt[:excerptBytes], "") + "..."
	}
	return &failure.APIError{
		Status: resp.StatusCode,
		Message: fmt.Sprintf("not a %s event stream: cannot unmarshal a response with Content-Type %q, which began %s",
			what, resp.Header.Get("Content-Type"), excerpt),
	}
}

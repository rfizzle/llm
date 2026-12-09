package anthropic

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/rfizzle/llm/failure"
)

// maxErrorBody bounds how much of a refusal's body is read: enough for any
// envelope the API writes, and no more than a gateway's error page.
const maxErrorBody = 64 << 10

// httpError turns a response that is not a 200 into the refusal it carries,
// ready for the classifier. The message is the one in the API's error
// envelope, then the error's type — `overloaded_error` is a worse sentence
// than the message but a better one than nothing — then whatever the body
// said, then the status.
func httpError(resp *http.Response) *failure.APIError {
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBody))
	var envelope struct {
		Error errorBody `json:"error"`
	}
	_ = json.Unmarshal(raw, &envelope)

	message := envelope.Error.Message
	if message == "" {
		message = envelope.Error.Type
	}
	if message == "" {
		message = strings.TrimSpace(string(raw))
	}
	if message == "" {
		message = fmt.Sprintf("HTTP %d", resp.StatusCode)
	}
	return &failure.APIError{
		Status:     resp.StatusCode,
		Message:    message,
		Code:       envelope.Error.Type,
		RequestID:  resp.Header.Get("request-id"),
		RetryAfter: retryAfter(resp.Header, time.Now()),
	}
}

// streamError turns an error event on an open stream into the refusal it
// carries. There is no status to report: the response was a 200 when it began.
func streamError(e *errorBody, requestID string) *failure.APIError {
	if e == nil {
		e = &errorBody{}
	}
	message := e.Message
	if message == "" {
		message = e.Type
	}
	if message == "" {
		message = "the stream reported an error"
	}
	return &failure.APIError{Message: message, Code: e.Type, RequestID: requestID}
}

// retryAfter is the wait a response asked for: retry-after-ms in
// milliseconds, else retry-after in whole seconds or as an HTTP date. Zero
// means it named none, or named one that cannot be used.
func retryAfter(h http.Header, now time.Time) time.Duration {
	if ms, err := strconv.ParseInt(strings.TrimSpace(h.Get("retry-after-ms")), 10, 64); err == nil && ms >= 0 && ms <= math.MaxInt64/int64(time.Millisecond) {
		return time.Duration(ms) * time.Millisecond
	}
	value := strings.TrimSpace(h.Get("retry-after"))
	if secs, err := strconv.ParseInt(value, 10, 64); err == nil {
		if secs < 0 || secs > math.MaxInt64/int64(time.Second) {
			return 0
		}
		return time.Duration(secs) * time.Second
	}
	if at, err := http.ParseTime(value); err == nil {
		return max(at.Sub(now), 0)
	}
	return 0
}

// excerptBytes bounds how much of a reply that was not a stream is quoted back.
const excerptBytes = 256

// head keeps the first bytes written to it, so a reply that turns out not to
// be what was promised can be quoted without having been held whole.
type head struct{ buf []byte }

func (h *head) Write(p []byte) (int, error) {
	if room := excerptBytes - len(h.buf); room > 0 {
		h.buf = append(h.buf, p[:min(room, len(p))]...)
	}
	return len(p), nil
}

// notAStream is the refusal for a 200 that carried no event stream: a gateway's
// page, a proxy's JSON, an empty body. It says what the response claimed to be
// and how it began, which is what whoever reads it needs to find the gateway
// that answered. The status is the 200 it came with; the words are what class
// it takes, which is the malformed one.
func notAStream(resp *http.Response, began *head) *failure.APIError {
	excerpt := strings.Join(strings.Fields(strings.ToValidUTF8(string(began.buf), "")), " ")
	if excerpt == "" {
		excerpt = "an empty body"
	} else if len(began.buf) >= excerptBytes {
		excerpt += "..."
	}
	return &failure.APIError{
		Status: resp.StatusCode,
		Message: fmt.Sprintf("not a Messages API event stream: cannot unmarshal a response with Content-Type %q, which began %s",
			resp.Header.Get("Content-Type"), excerpt),
		RequestID: resp.Header.Get("request-id"),
	}
}

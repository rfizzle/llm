package chatwire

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
	"github.com/rfizzle/llm/internal/httpclient"
)

// maxErrorBody bounds how much of a refusal's body is read: enough for any
// envelope the API writes, and no more than a gateway's error page.
const maxErrorBody = 64 << 10

// httpError turns a response that is not a 200 into the refusal it carries,
// ready for the classifier, and closes the body.
func httpError(resp *http.Response) *failure.APIError {
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBody))
	return ErrorFromBody(resp.StatusCode, resp.Header, raw)
}

// ErrorFromBody reads a refusal off a body already in hand. The endpoint's
// envelope is {"error": {...}}, but a gateway writes a bare string where the
// object goes, or a page, or nothing; whatever it wrote, the words are the
// error's message, then its type, then the body, then the status.
func ErrorFromBody(status int, header http.Header, raw []byte) *failure.APIError {
	var envelope struct {
		Error json.RawMessage `json:"error"`
	}
	_ = json.Unmarshal(raw, &envelope)
	e := readError(envelope.Error)

	message := e.message
	if message == "" {
		message = e.typ
	}
	if message == "" {
		message = strings.TrimSpace(string(raw))
	}
	if message == "" {
		message = fmt.Sprintf("HTTP %d", status)
	}
	if refused := httpclient.Refused(status, header); refused != "" {
		message = refused
	}
	return &failure.APIError{
		Status:     status,
		Message:    message,
		Code:       cmpOr(e.code, e.typ),
		Param:      e.param,
		RequestID:  header.Get("x-request-id"),
		RetryAfter: retryAfter(header, time.Now()),
	}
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

func cmpOr(a, b string) string {
	if a != "" {
		return a
	}
	return b
}

// streamError turns an error written into a chunk of an open stream into the
// refusal it carries. The response was a 200 when it began, so there is no
// status of its own: the one the error names in its code, where that is an HTTP
// status, is what the classifier's table of statuses needs.
func streamError(raw json.RawMessage, requestID string) *failure.APIError {
	e := readError(raw)
	message := cmpOr(e.message, cmpOr(e.typ, "the stream reported an error"))
	var status int
	if n, err := strconv.Atoi(e.code); err == nil && n >= 400 && n <= 599 {
		status = n
	}
	return &failure.APIError{Status: status, Message: message, Code: cmpOr(e.code, e.typ), Param: e.param, RequestID: requestID}
}

// apiError is the error object as a gateway may have written it.
type apiError struct {
	message, typ, code, param string
}

// readError reads the value of an envelope's error key: an object with a
// message that is a string or a list of them, a code that is a string or a
// number, and a param that may be null; or a bare string, which is the
// message. Anything else says nothing.
func readError(raw json.RawMessage) apiError {
	var bare string
	if json.Unmarshal(raw, &bare) == nil {
		return apiError{message: bare}
	}
	var obj struct {
		Message json.RawMessage `json:"message"`
		Type    string          `json:"type"`
		Code    json.RawMessage `json:"code"`
		Param   string          `json:"param"`
	}
	if json.Unmarshal(raw, &obj) != nil {
		return apiError{}
	}
	return apiError{message: textOf(obj.Message), typ: obj.Type, code: textOf(obj.Code), param: obj.Param}
}

// textOf renders a JSON string, number or list of strings as text.
func textOf(raw json.RawMessage) string {
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	var list []string
	if json.Unmarshal(raw, &list) == nil {
		return strings.Join(list, ", ")
	}
	var n json.Number
	if json.Unmarshal(raw, &n) == nil {
		if i, err := n.Int64(); err == nil {
			return strconv.FormatInt(i, 10)
		}
		return n.String()
	}
	return ""
}

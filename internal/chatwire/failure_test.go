package chatwire

import (
	"net/http"
	"strings"
	"testing"

	"github.com/rfizzle/llm/failure"
)

func TestErrorFromBody(t *testing.T) {
	header := http.Header{"X-Request-Id": {"req_9"}}
	for _, tc := range []struct {
		name   string
		status int
		body   string
		want   failure.APIError
	}{
		{"an error object", 429, `{"error":{"message":"slow down","type":"requests","param":"model","code":"rate_limit_exceeded"}}`,
			failure.APIError{Status: 429, Message: "slow down", Code: "rate_limit_exceeded", Param: "model", RequestID: "req_9"}},
		{"a message that is a list", 400, `{"error":{"message":["a","b"],"type":"invalid_request_error"}}`,
			failure.APIError{Status: 400, Message: "a, b", Code: "invalid_request_error", RequestID: "req_9"}},
		{"a code that is a number", 400, `{"error":{"message":"bad","code":4001}}`,
			failure.APIError{Status: 400, Message: "bad", Code: "4001", RequestID: "req_9"}},
		{"a null param and code", 400, `{"error":{"message":"bad","param":null,"code":null,"type":"t"}}`,
			failure.APIError{Status: 400, Message: "bad", Code: "t", RequestID: "req_9"}},
		{"an error that is a bare string", 502, `{"error":"upstream is down"}`,
			failure.APIError{Status: 502, Message: "upstream is down", RequestID: "req_9"}},
		{"no message falls back to the type", 500, `{"error":{"type":"server_error"}}`,
			failure.APIError{Status: 500, Message: "server_error", Code: "server_error", RequestID: "req_9"}},
		{"a page", 502, "  <html>bad gateway</html>\n",
			failure.APIError{Status: 502, Message: "<html>bad gateway</html>", RequestID: "req_9"}},
		{"nothing at all", 503, "", failure.APIError{Status: 503, Message: "HTTP 503", RequestID: "req_9"}},
		{"JSON that is not an envelope", 500, `{"detail":"nope"}`,
			failure.APIError{Status: 500, Message: `{"detail":"nope"}`, RequestID: "req_9"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := ErrorFromBody(tc.status, header, []byte(tc.body))
			if *got != tc.want {
				t.Errorf("got %+v, want %+v", *got, tc.want)
			}
		})
	}
}

// A body past the bound is not read past it: an error page is not held whole.
func TestHTTPError_ReadsNoMoreThanTheBound(t *testing.T) {
	big := strings.Repeat("x", 5*maxErrorBody)
	resp := &http.Response{StatusCode: 502, Header: http.Header{}, Body: http.NoBody}
	var read int
	resp.Body = readCounter(big, &read)
	got := httpError(resp)
	if read > maxErrorBody+4096 {
		t.Errorf("read %d bytes, bound is %d", read, maxErrorBody)
	}
	if len(got.Message) != maxErrorBody {
		t.Errorf("message is %d bytes", len(got.Message))
	}
}

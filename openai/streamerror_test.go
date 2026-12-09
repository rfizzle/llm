package openai

import (
	"errors"
	"testing"

	"github.com/rfizzle/llm/failure"
)

const (
	said   = `data: {"choices":[{"index":0,"delta":{"content":"partial"}}]}` + "\n\n"
	opened = `data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"f","arguments":"{}"}}]}}]}` + "\n\n"
)

// A provider that fails after it has begun answering says so in a chunk. The
// turn ends with that failure, keeping what was said and the calls that were
// whole; it does not end as an answer that stopped for some other reason.
func TestStreamError_EndsTheTurnWithTheFailureTheChunkNames(t *testing.T) {
	for _, tc := range []struct {
		name   string
		chunk  string
		want   error
		status int
		code   string
		msg    string
	}{
		{"an error object", `{"error":{"message":"Rate limit reached","type":"requests","code":"rate_limit_exceeded"}}`, failure.ErrRateLimited, 0, "rate_limit_exceeded", "Rate limit reached"},
		{"a numeric code is the status", `{"error":{"message":"Provider is overloaded","code":529}}`, failure.ErrOverloaded, 529, "529", "Provider is overloaded"},
		{"a bare string", `{"error":"boom"}`, nil, 0, "", "boom"},
		{"the error beside a finished choice", `{"id":"x","error":{"message":"upstream failed","code":502},"choices":[{"index":0,"delta":{},"finish_reason":"error"}]}`, failure.ErrOverloaded, 502, "502", "upstream failed"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			text, last := streamTurn(t, said+opened+"data: "+tc.chunk+"\n\ndata: [DONE]\n\n")
			err, calls := last.Err, last.ToolCalls
			f, ok := failure.As(err)
			if !ok {
				t.Fatalf("err = %v, want a classified failure", err)
			}
			if f.Status != tc.status || f.Code != tc.code || f.Message != tc.msg || f.RequestID != "req_3" {
				t.Errorf("failure %+v", f)
			}
			if tc.want != nil && !errors.Is(err, tc.want) {
				t.Errorf("err = %v, want %v", err, tc.want)
			}
			if text != "partial" || len(calls) != 1 || calls[0].ID != "c1" {
				t.Errorf("text %q, calls %+v", text, calls)
			}
		})
	}
}

// An error field that is null is not one.
func TestStreamError_ANullErrorIsNoError(t *testing.T) {
	text, last := streamTurn(t, `data: {"error":null,"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}`+"\n\ndata: [DONE]\n\n")
	if last.Err != nil || text != "ok" {
		t.Errorf("text %q, err %v", text, last.Err)
	}
}

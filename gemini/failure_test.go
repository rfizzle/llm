package gemini

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/llmtest"
)

// refusal runs one turn against an origin that answers with the given status,
// headers and body, and returns the failure the turn ended in and how many
// requests the origin was asked.
func refusal(t *testing.T, status int, header map[string]string, body string) (*failure.Failure, int32) {
	t.Helper()
	var hits atomic.Int32
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		for k, v := range header {
			w.Header().Set(k, v)
		}
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	defer srv.Close()
	events, err := newTestProvider(t, srv.URL).StreamCompletion(context.Background(),
		[]llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatal(err)
	}
	_, _, _, streamErr := llmtest.Drain(t, events)
	f, ok := failure.As(streamErr)
	if !ok {
		t.Fatalf("the failure is not classified: %v", streamErr)
	}
	return f, hits.Load()
}

// A refusal arrives as a classified failure whatever the status, with the
// message the API wrote.
func TestFailure_FromTheStatus(t *testing.T) {
	for _, tc := range []struct {
		name    string
		status  int
		body    string
		want    failure.Class
		message string
	}{
		{"a key the API does not know", 400,
			`{"error":{"code":400,"message":"API key not valid. Please pass a valid API key.","status":"INVALID_ARGUMENT"}}`,
			failure.ClassAuth, "API key not valid. Please pass a valid API key."},
		{"unauthorised", 401,
			`{"error":{"code":401,"message":"Request had invalid authentication credentials.","status":"UNAUTHENTICATED"}}`,
			failure.ClassAuth, "Request had invalid authentication credentials."},
		{"forbidden", 403,
			`{"error":{"code":403,"message":"Method doesn't allow unregistered callers.","status":"PERMISSION_DENIED"}}`,
			failure.ClassAuth, "Method doesn't allow unregistered callers."},
		{"unknown model", 404,
			`{"error":{"code":404,"message":"models/gemini-x is not found for API version v1beta, or is not supported for generateContent.","status":"NOT_FOUND"}}`,
			failure.ClassModelNotFound, "models/gemini-x is not found for API version v1beta, or is not supported for generateContent."},
		{"quota spent", 429,
			`{"error":{"code":429,"message":"You exceeded your current quota, please check your plan and billing details.","status":"RESOURCE_EXHAUSTED"}}`,
			failure.ClassQuota, "You exceeded your current quota, please check your plan and billing details."},
		{"exhausted", 429,
			`{"error":{"code":429,"message":"Resource has been exhausted (e.g. check quota).","status":"RESOURCE_EXHAUSTED"}}`,
			failure.ClassQuota, "Resource has been exhausted (e.g. check quota)."},
		{"prompt too long", 400,
			`{"error":{"code":400,"message":"The input token count (1200000) exceeds the maximum number of tokens allowed (1048576).","status":"INVALID_ARGUMENT"}}`,
			failure.ClassContextLength, "The input token count (1200000) exceeds the maximum number of tokens allowed (1048576)."},
		{"internal", 500,
			`{"error":{"code":500,"message":"An internal error has occurred.","status":"INTERNAL"}}`,
			failure.ClassOverloaded, "An internal error has occurred."},
		{"overloaded", 503,
			`{"error":{"code":503,"message":"The model is overloaded. Please try again later.","status":"UNAVAILABLE"}}`,
			failure.ClassOverloaded, "The model is overloaded. Please try again later."},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f, _ := refusal(t, tc.status, map[string]string{"Content-Type": "application/json"}, tc.body)
			if f.Class != tc.want {
				t.Errorf("class = %q, want %q (message %q)", f.Class, tc.want, f.Message)
			}
			if f.Message != tc.message {
				t.Errorf("message = %q, want the API's own %q", f.Message, tc.message)
			}
			if f.Status != tc.status {
				t.Errorf("status = %d, want %d", f.Status, tc.status)
			}
			if f.Provider != "gemini" {
				t.Errorf("provider = %q", f.Provider)
			}
		})
	}
}

// Whatever the status, a request is sent once. Whether to ask again, and
// when, is the caller's.
func TestFailure_ARefusedRequestIsNotRetried(t *testing.T) {
	for _, status := range []int{408, 429, 500, 503} {
		f, hits := refusal(t, status, map[string]string{"Retry-After": "1"}, fmt.Sprintf(`{"error":{"code":%d,"message":"try later","status":"UNAVAILABLE"}}`, status))
		if hits != 1 {
			t.Errorf("status %d: the origin was asked %d times, want 1", status, hits)
		}
		if f.Status != status {
			t.Errorf("status %d: failure status = %d", status, f.Status)
		}
	}
}

// A refusal whose body is not the API's envelope still keeps its status, so
// it is classed by what the status says.
func TestFailure_ABodyThatIsNotJSONKeepsItsStatus(t *testing.T) {
	f, _ := refusal(t, 502, nil, "<html><body>Bad Gateway</body></html>")
	if f.Class != failure.ClassOverloaded || f.Status != 502 {
		t.Errorf("class %q, status %d; want overloaded, 502", f.Class, f.Status)
	}
	if !strings.Contains(f.Message, "Bad Gateway") {
		t.Errorf("message = %q, want the page's own words", f.Message)
	}
}

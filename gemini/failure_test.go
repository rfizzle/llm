package gemini

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unicode/utf8"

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

// What the API says about the request, and what it asked of the caller, ride
// the failure.
func TestFailure_CarriesWhatTheResponseSaid(t *testing.T) {
	f, _ := refusal(t, 429, map[string]string{"Retry-After": "30"},
		`{"error":{"code":429,"message":"slow down","status":"RESOURCE_EXHAUSTED"}}`)
	if f.Code != "RESOURCE_EXHAUSTED" {
		t.Errorf("code = %q", f.Code)
	}
	if f.RetryAfter != 30*time.Second {
		t.Errorf("RetryAfter = %v, want the header's 30s", f.RetryAfter)
	}
	if f.Status != 429 || f.Message != "slow down" {
		t.Errorf("status %d, message %q", f.Status, f.Message)
	}
}

// The status stands in for a message the body did not carry, and the status
// line for a body that carried nothing.
func TestFailure_WhatStandsInForAMissingMessage(t *testing.T) {
	f, _ := refusal(t, 503, nil, `{"error":{"status":"UNAVAILABLE"}}`)
	if f.Message != "UNAVAILABLE" {
		t.Errorf("message = %q", f.Message)
	}
	f, _ = refusal(t, 503, nil, "")
	if f.Message != "HTTP 503" || f.Class != failure.ClassOverloaded {
		t.Errorf("an empty body: class %q, message %q", f.Class, f.Message)
	}
}

// A refusal's body is read to a bound, so a gateway that answers with a body
// that never ends cannot hold the turn or fill memory.
func TestHTTPError_ReadsAtMostTheBound(t *testing.T) {
	var read int
	body := readerFunc(func(p []byte) (int, error) {
		read += len(p)
		for i := range p {
			p[i] = 'x'
		}
		return len(p), nil
	})
	resp := &http.Response{StatusCode: 500, Header: http.Header{}, Body: io.NopCloser(body)}
	err := httpError(resp)
	if read > maxErrorBody+4096 {
		t.Errorf("read %d bytes of a body that never ends, want about %d", read, maxErrorBody)
	}
	if err.Status != 500 || err.Message == "" {
		t.Errorf("refusal = %+v", err)
	}
}

type readerFunc func([]byte) (int, error)

func (f readerFunc) Read(p []byte) (int, error) { return f(p) }

func TestRetryAfter_ReadsTheHeader(t *testing.T) {
	now := time.Date(2026, 12, 9, 12, 0, 0, 0, time.UTC)
	for _, tc := range []struct {
		name   string
		header map[string]string
		want   time.Duration
	}{
		{"seconds", map[string]string{"retry-after": "7"}, 7 * time.Second},
		{"an HTTP date", map[string]string{"retry-after": now.Add(90 * time.Second).Format(http.TimeFormat)}, 90 * time.Second},
		{"a date already past", map[string]string{"retry-after": now.Add(-time.Minute).Format(http.TimeFormat)}, 0},
		{"negative", map[string]string{"retry-after": "-5"}, 0},
		{"not a number", map[string]string{"retry-after": "soon"}, 0},
		{"too large to hold", map[string]string{"retry-after": "9999999999999999999"}, 0},
		{"none", nil, 0},
	} {
		h := http.Header{}
		for k, v := range tc.header {
			h.Set(k, v)
		}
		if got := retryAfter(h, now); got != tc.want {
			t.Errorf("%s: retryAfter = %v, want %v", tc.name, got, tc.want)
		}
	}
}

// A request that never reached the API fails as the network, and the failure
// does not carry the key.
func TestFailure_ATransportErrorIsTheNetworkAndHoldsNoKey(t *testing.T) {
	p, err := New(llm.ResolveOpts{APIKey: "sekret-key-1234", BaseURL: "http://nowhere.invalid", HTTPClient: llmtest.HTTP.Client()})
	if err != nil {
		t.Fatal(err)
	}
	events, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatal(err)
	}
	_, _, _, streamErr := llmtest.Drain(t, events)
	if streamErr == nil || strings.Contains(streamErr.Error(), "sekret-key-1234") {
		t.Fatalf("err = %v", streamErr)
	}
	if f, ok := failure.As(streamErr); !ok || f.Class != failure.ClassNetwork {
		t.Errorf("failure = %v", f)
	}
}

// A 200 that is not an event stream is not an empty answer. Whatever answered
// — a proxy's JSON, a captive portal's page, nothing at all — is named, so the
// failure says where to look, and it is classed as the reply not being the
// shape that was promised.
func TestFailure_AReplyThatIsNotAnEventStream(t *testing.T) {
	for _, tc := range []struct {
		name, contentType, body string
		wantInMessage           []string
	}{
		{"a JSON body", "application/json", `{"candidates":[],"modelVersion":"gemini-x"}`, []string{"application/json", `"modelVersion"`}},
		{"a page", "text/html; charset=utf-8", "<html>\n<body>Sign in to continue</body>\n</html>", []string{"text/html", "Sign in to continue"}},
		{"nothing at all", "text/event-stream", "", []string{"text/event-stream", "an empty body"}},
		{"only comments", "text/event-stream", ": hold\n\n: hold\n\n", []string{"text/event-stream", ": hold"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f, _ := notStream(t, tc.contentType, tc.body)
			if f.Class != failure.ClassMalformed || f.Status != 200 {
				t.Errorf("class %q, status %d", f.Class, f.Status)
			}
			for _, want := range tc.wantInMessage {
				if !strings.Contains(f.Message, want) {
					t.Errorf("message %q does not say %q", f.Message, want)
				}
			}
		})
	}
}

func notStream(t *testing.T, contentType, body string) (*failure.Failure, int32) {
	t.Helper()
	return refusal(t, 200, map[string]string{"Content-Type": contentType}, body)
}

// The excerpt is bounded, however much the gateway wrote.
func TestFailure_TheExcerptOfAReplyIsBounded(t *testing.T) {
	f, _ := notStream(t, "text/html", strings.Repeat("é", 10000))
	if len(f.Message) > 1024 {
		t.Errorf("the message is %d bytes, want the excerpt bounded", len(f.Message))
	}
	if !utf8.ValidString(f.Message) {
		t.Error("the excerpt was cut inside a character")
	}
}

// An error the stream reports after it began fails the turn as a classified
// failure, with the status the error names, and the calls the model had
// finished travel with it.
func TestFailure_AMidStreamErrorEndsTheTurnWithTheFinishedCalls(t *testing.T) {
	events := rawStream(t,
		`data: {"candidates":[{"content":{"parts":[{"text":"on it"},{"functionCall":{"id":"c1","name":"read_file","args":{"path":"a"}}}]}}]}`+"\n\n"+
			`data: {"error":{"code":503,"message":"The model is overloaded. Please try again later.","status":"UNAVAILABLE"}}`+"\n\n"+
			`data: {"candidates":[{"content":{"parts":[{"text":"never read"}]}}]}`+"\n\n")
	last := events[len(events)-1]
	if !last.Done || last.Err == nil {
		t.Fatalf("the turn should end in a failure: %+v", last)
	}
	f, ok := failure.As(last.Err)
	if !ok {
		t.Fatalf("not classified: %v", last.Err)
	}
	if f.Class != failure.ClassOverloaded || f.Status != 503 || f.Code != "UNAVAILABLE" || f.Message != "The model is overloaded. Please try again later." {
		t.Errorf("failure = class %q, status %d, code %q, message %q", f.Class, f.Status, f.Code, f.Message)
	}
	if len(last.ToolCalls) != 1 || last.ToolCalls[0].ID != "c1" || last.ToolCalls[0].Arguments != `{"path":"a"}` {
		t.Errorf("the finished call should ride the failure, got %+v", last.ToolCalls)
	}
	if got := textOf(events); got != "on it" {
		t.Errorf("text = %q: nothing after the error is read", got)
	}
}

// An error that is the first thing on the stream is the turn's failure, and not
// a reply that was not a stream.
func TestFailure_AnErrorBeforeAnyChunk(t *testing.T) {
	events := rawStream(t, `data: {"error":{"code":429,"message":"Resource has been exhausted (e.g. check quota).","status":"RESOURCE_EXHAUSTED"}}`+"\n\n")
	last := events[len(events)-1]
	f, ok := failure.As(last.Err)
	if !ok || f.Status != 429 || f.Code != "RESOURCE_EXHAUSTED" || f.Class == failure.ClassMalformed {
		t.Errorf("failure = %+v", f)
	}
}

// An error with no words of its own is still named.
func TestFailure_AnErrorWithNoMessage(t *testing.T) {
	events := rawStream(t, `data: {"error":{"code":500}}`+"\n\n")
	f, ok := failure.As(events[len(events)-1].Err)
	if !ok || f.Message != "the stream reported an error" || f.Status != 500 {
		t.Errorf("failure = %+v", f)
	}
}

// The wait a 429 asks for is in its details, as a duration in seconds, where
// the API sends no retry-after header; and a header, where there is one, is the
// one the response meant.
func TestFailure_RetryInfoDetail(t *testing.T) {
	body := func(delay string) string {
		return `{"error":{"code":429,"message":"You exceeded your current quota.","status":"RESOURCE_EXHAUSTED","details":[` +
			`{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaMetric":"x"}]},` +
			`{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":` + quote(delay) + `}]}}`
	}
	for _, tc := range []struct {
		name   string
		header map[string]string
		delay  string
		want   time.Duration
	}{
		{"whole seconds", nil, "34s", 34 * time.Second},
		{"fractional seconds", nil, "34.5s", 34500 * time.Millisecond},
		{"the header outranks the detail", map[string]string{"Retry-After": "5"}, "34s", 5 * time.Second},
		{"garbage", nil, "soon", 0},
		{"negative", nil, "-3s", 0},
		{"empty", nil, "", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f, _ := refusal(t, 429, tc.header, body(tc.delay))
			if f.RetryAfter != tc.want {
				t.Errorf("RetryAfter = %v, want %v", f.RetryAfter, tc.want)
			}
		})
	}
}

// An error the stream reports carries its details' wait the same way.
func TestFailure_RetryInfoOnAMidStreamError(t *testing.T) {
	events := rawStream(t, `data: {"error":{"code":429,"message":"slow down","status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"12s"}]}}`+"\n\n")
	f, ok := failure.As(events[len(events)-1].Err)
	if !ok || f.RetryAfter != 12*time.Second {
		t.Errorf("failure = %+v", f)
	}
}

// A detail that is not an object does not hide the ones that are, nor the
// refusal itself.
func TestFailure_ADetailOfAnotherShape(t *testing.T) {
	f, _ := refusal(t, 429, nil, `{"error":{"code":429,"message":"slow down","status":"RESOURCE_EXHAUSTED","details":["odd",{"@type":"x.RetryInfo","retryDelay":"3s"}]}}`)
	if f.Message != "slow down" || f.RetryAfter != 3*time.Second {
		t.Errorf("message %q, RetryAfter %v", f.Message, f.RetryAfter)
	}
}

// The per-minute limit says "quota" and names a wait in a RetryInfo detail;
// waiting helps, so it is a rate limit.
func TestFailure_AQuotaWordedLimitWithARetryInfoIsARateLimit(t *testing.T) {
	f, _ := refusal(t, 429, nil, `{"error":{"code":429,"message":"You exceeded your current quota, please check your plan and billing details. Please retry in 34.5s.","status":"RESOURCE_EXHAUSTED","details":[`+
		`{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaMetric":"generativelanguage.googleapis.com/generate_content_free_tier_requests"}]},`+
		`{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"34s"}]}}`)
	if f.Class != failure.ClassRateLimit || f.RetryAfter != 34*time.Second {
		t.Errorf("class %v, RetryAfter %v", f.Class, f.RetryAfter)
	}
}

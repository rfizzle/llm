package sse

import (
	"net/http"
	"strings"
	"testing"

	"github.com/rfizzle/llm/failure"
)

func notAStream(t *testing.T, body, key string) string {
	t.Helper()
	h := NewHead(key)
	_, _ = h.Write([]byte(body))
	resp := &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": {"application/json"}}}
	f := NotAStream(resp, h, "Test API", key)
	if f.Status != 200 {
		t.Errorf("status = %d, want the 200 it came with", f.Status)
	}
	return f.Message
}

func TestNotAStream_NamesTheContentTypeAndHowItBegan(t *testing.T) {
	got := notAStream(t, "{\"Output\":\n  {\"__type\":\"x\"}}\n", "")
	want := `not a Test API event stream: cannot unmarshal a response with Content-Type "application/json", which began {"Output": {"__type":"x"}}`
	if got != want {
		t.Errorf("message = %q, want %q", got, want)
	}
}

func TestNotAStream_AnEmptyBodyIsSaidSo(t *testing.T) {
	if got := notAStream(t, "", ""); !strings.HasSuffix(got, "which began an empty body") {
		t.Errorf("message = %q", got)
	}
}

func TestNotAStream_ALongBodyIsCutAndSaysSo(t *testing.T) {
	got := notAStream(t, strings.Repeat("x", 2000), "")
	if !strings.HasSuffix(got, strings.Repeat("x", excerptBytes)+"...") {
		t.Errorf("message = %q", got)
	}
}

// The configured key is replaced wherever it appears, including where it
// begins inside the excerpt and ends past it; nothing else is, since what a
// secret looks like is the application's to say.
func TestNotAStream_TheConfiguredKeyIsRedactedAndOnlyThat(t *testing.T) {
	const key = "the-configured-key-0123456789"
	got := notAStream(t, `{"echo":"`+key+`"}`, key)
	if strings.Contains(got, key) || !strings.Contains(got, "[redacted]") {
		t.Errorf("message = %q", got)
	}

	straddling := strings.Repeat("x", excerptBytes-10) + key
	got = notAStream(t, straddling, key)
	if strings.Contains(got, key[:8]) || !strings.Contains(got, "[redacted]") {
		t.Errorf("a key across the cut leaked: %q", got)
	}

	const other = "sk-0123456789abcdefghijklmnop"
	if got := notAStream(t, other, key); !strings.Contains(got, other) {
		t.Errorf("a key of another shape was changed: %q", got)
	}
	if got := notAStream(t, other, ""); !strings.Contains(got, other) {
		t.Errorf("with no key configured the body was changed: %q", got)
	}
}

// A key longer than the room a Head used to reserve, beginning inside the
// excerpt, is present whole and redacted, and one that begins past the
// excerpt is not quoted by its head.
func TestNotAStream_ALongKeyAtTheBoundaryIsNeverQuotedInPart(t *testing.T) {
	key := strings.Repeat("k", 1500)
	for _, lead := range []int{0, excerptBytes - 10, excerptBytes - 1, excerptBytes, excerptBytes + 1} {
		got := notAStream(t, strings.Repeat("x", lead)+key, key)
		if strings.Contains(got, "kkkk") {
			t.Errorf("lead %d: part of the key was quoted: %q", lead, got)
		}
	}
	// With no whitespace to collapse the excerpt is the first bytes, and a
	// key held only in part (the buffer ends inside it) is dropped, not quoted.
	h := &Head{}
	_, _ = h.Write([]byte(strings.Repeat("x", 10) + key))
	resp := &http.Response{StatusCode: 200, Header: http.Header{}}
	if got := NotAStream(resp, h, "Test API", key).Message; strings.Contains(got, "kkkk") {
		t.Errorf("a key cut by the buffer was quoted: %q", got)
	}
}

// The class is the malformed one whatever the quoted body says; left to the
// message, a page saying "try again later" would be retried as overloaded.
func TestNotAStream_TheClassIsFixed(t *testing.T) {
	resp := &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": {"text/html"}}}
	h := NewHead("")
	_, _ = h.Write([]byte("<html>Service unavailable, please try again later</html>"))
	if got := NotAStream(resp, h, "Test API", "").Class; got != failure.ClassMalformed {
		t.Errorf("class %q, want %q", got, failure.ClassMalformed)
	}
}

// A reply that was an event stream and held no event is not told it was not
// one.
func TestNotAStream_AnEventStreamWithNoEventIsSaidSo(t *testing.T) {
	for _, contentType := range []string{"text/event-stream", "Text/Event-Stream; charset=utf-8"} {
		resp := &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": {contentType}}}
		h := NewHead("")
		_, _ = h.Write([]byte("data: [DONE]\n\n"))
		got := NotAStream(resp, h, "Test API", "").Message
		if !strings.HasPrefix(got, "an empty Test API event stream") || strings.Contains(got, "not a") || !strings.Contains(got, "data: [DONE]") {
			t.Errorf("%s: %q", contentType, got)
		}
	}
}

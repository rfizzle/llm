package sse

import (
	"net/http"
	"strings"
	"testing"
)

func notAStream(t *testing.T, body, key string) string {
	t.Helper()
	h := &Head{}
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

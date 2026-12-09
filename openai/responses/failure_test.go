package responses

import (
	"context"
	"errors"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/llmtest"
)

func apiErrorOf(t *testing.T, status int, header http.Header, body string) *failure.APIError {
	t.Helper()
	resp := &http.Response{StatusCode: status, Header: header, Body: readerBody(body)}
	return httpError(resp)
}

// A refusal is read the same on both routes: the Responses error object with
// its code and param, a bare string, a page, and the plan route's admission
// layer, whose detail is the words.
func TestHTTPError_ReadsEveryShapeABackendWrites(t *testing.T) {
	header := http.Header{"X-Request-Id": {"req_4"}, "Retry-After": {"7"}}
	for _, tc := range []struct {
		name string
		body string
		want failure.APIError
	}{
		{"an error object", `{"error":{"message":"slow down","type":"requests","param":"input","code":"rate_limit_exceeded"}}`,
			failure.APIError{Status: 429, Message: "slow down", Code: "rate_limit_exceeded", Param: "input"}},
		{"a code and no message", `{"error":{"code":"subscription_sharing_user_not_eligible","param":"model"}}`,
			failure.APIError{Status: 429, Message: "subscription_sharing_user_not_eligible", Code: "subscription_sharing_user_not_eligible", Param: "model"}},
		{"a bare string", `{"error":"upstream is down"}`,
			failure.APIError{Status: 429, Message: "upstream is down"}},
		{"a detail that is a string", `{"detail":"Not eligible"}`,
			failure.APIError{Status: 429, Message: "Not eligible"}},
		{"a detail that is not a string", `{"detail":{"code":"x"}}`,
			failure.APIError{Status: 429, Message: `{"code":"x"}`}},
		{"a page", "<html>bad gateway</html>",
			failure.APIError{Status: 429, Message: "<html>bad gateway</html>"}},
		{"nothing", "", failure.APIError{Status: 429, Message: "HTTP 429"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tc.want.RequestID = "req_4"
			tc.want.RetryAfter = 7 * time.Second
			got := apiErrorOf(t, 429, header, tc.body)
			if *got != tc.want {
				t.Errorf("got %+v, want %+v", *got, tc.want)
			}
		})
	}
}

func TestHTTPError_ReadsNoMoreThanTheBound(t *testing.T) {
	got := apiErrorOf(t, 502, http.Header{}, strings.Repeat("x", 5*maxErrorBody))
	if len(got.Message) != maxErrorBody {
		t.Errorf("message is %d bytes, want %d", len(got.Message), maxErrorBody)
	}
}

// The request id and the wait travel with a refusal of a turn on the key route.
func TestOpenAIResponses_ARefusedTurnCarriesTheIDAndTheWait(t *testing.T) {
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("x-request-id", "req_8")
		w.Header().Set("retry-after-ms", "1500")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"error":{"message":"slow down","code":"rate_limit_exceeded"}}`))
	}))
	defer srv.Close()
	_, err := newTestResponses(srv.URL, "gpt-5").StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	f, ok := failure.As(err)
	if !ok || !errors.Is(err, failure.ErrRateLimited) {
		t.Fatalf("err = %v", err)
	}
	if f.RequestID != "req_8" || f.RetryAfter != 1500*time.Millisecond || f.Code != "rate_limit_exceeded" {
		t.Errorf("failure = %+v", f)
	}
}

// The key route's model list is read over the shared client: the key is the
// bearer, an empty key sends none, and a refusal is classified.
func TestOpenAIResponses_ListModelsSendsTheKeyAndClassifiesARefusal(t *testing.T) {
	var auth, accept []string
	status := http.StatusOK
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth = append(auth, r.Header.Get("Authorization"))
		accept = append(accept, r.Header.Get("Accept"))
		if status != http.StatusOK {
			w.WriteHeader(status)
			_, _ = w.Write([]byte(`{"error":{"message":"Incorrect API key provided"}}`))
			return
		}
		_, _ = w.Write([]byte(`{"data":[{"id":"o3"},{"id":""},{"id":"gpt-5"},{"id":"whisper-1"}]}`))
	}))
	defer srv.Close()

	p := newTestResponses(srv.URL, "gpt-5")
	names, err := p.ListModels(context.Background())
	if err != nil || strings.Join(names, ",") != "gpt-5,o3" {
		t.Fatalf("names %v, err %v", names, err)
	}
	if auth[0] != "Bearer test-key" || accept[0] != "application/json" {
		t.Errorf("headers %q %q", auth, accept)
	}

	p = NewWith(Config{HTTPClient: llmtest.HTTP.Client(), BaseURL: srv.URL + "/v1"})
	if _, err := p.ListModels(context.Background()); err != nil || auth[1] != "" {
		t.Errorf("an empty key sends no Authorization: %q, %v", auth[1], err)
	}

	status = http.StatusUnauthorized
	_, err = newTestResponses(srv.URL, "gpt-5").ListModels(context.Background())
	if !errors.Is(err, failure.ErrAuth) || !strings.Contains(err.Error(), "Incorrect API key provided") {
		t.Errorf("err = %v", err)
	}
}

func TestOpenAIResponses_ListModelsOfABodyThatIsNotJSONIsMalformed(t *testing.T) {
	srv := llmtest.ModelsServer(t, "<html>welcome</html>")
	defer srv.Close()
	_, err := newTestResponses(srv.URL, "gpt-5").ListModels(context.Background())
	if !errors.Is(err, failure.ErrMalformed) {
		t.Errorf("err = %v", err)
	}
}

func readerBody(s string) *bodyOf { return &bodyOf{Reader: strings.NewReader(s)} }

type bodyOf struct{ *strings.Reader }

func (*bodyOf) Close() error { return nil }

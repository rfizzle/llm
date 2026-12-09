package failure_test

// The taxonomy's own tests. Each dialect hands back a different error
// shape for the same failure — the chat-completions refusal, an Anthropic error
// envelope, a Gemini string with the status written into the prose — and the
// point of the classifier is that all three arrive as the same class. So the
// table below is organised by shape rather than by class: it is the mapping
// the story asked to be covered.

import (
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/rfizzle/llm/failure"
)

// anthropicError is the Messages API's refusal as the backend reads it off
// the wire: the status, and the message and type out of the error envelope.
func anthropicError(t *testing.T, status int, body string) *failure.APIError {
	t.Helper()
	var envelope struct {
		Error struct {
			Type    string `json:"type"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal([]byte(body), &envelope); err != nil {
		t.Fatalf("building the fixture error: %v", err)
	}
	return &failure.APIError{Status: status, Message: envelope.Error.Message, Code: envelope.Error.Type}
}

func TestClassify_ProviderShapes(t *testing.T) {
	classify := failure.NewClassifier("openai", "OPENAI_API_KEY", "sk-live-abcd4f9c")

	cases := []struct {
		name string
		err  error
		want failure.Class
	}{
		// openai chat + compat + openrouter + the gateway profiles over them
		{"openai 401", &failure.APIError{Status: 401, Message: "Incorrect API key provided"}, failure.ClassAuth},
		{"openai 403", &failure.APIError{Status: 403, Message: "Country not supported"}, failure.ClassAuth},
		{"openai 429 rate", &failure.APIError{Status: 429, Message: "Rate limit reached for gpt-4o"}, failure.ClassRateLimit},
		{"openai 429 quota", &failure.APIError{Status: 429, Message: "You exceeded your current quota, please check your plan and billing details"}, failure.ClassQuota},
		{"openai 400 context", &failure.APIError{Status: 400, Message: "This model's maximum context length is 128000 tokens"}, failure.ClassContextLength},
		{"openai 400 otherwise", &failure.APIError{Status: 400, Message: "Unknown parameter: 'reasoning'"}, failure.ClassUnclassified},
		{"openai 404 model", &failure.APIError{Status: 404, Message: "The model `gpt-9` does not exist or you do not have access to it."}, failure.ClassModelNotFound},
		{"openrouter 404 model", &failure.APIError{Status: 404, Message: "No endpoints found for anthropic/claude-sonnet-4-6"}, failure.ClassModelNotFound},
		{"ollama 404 model", &failure.APIError{Status: 404, Message: `model "llama3" not found, try pulling it first`}, failure.ClassModelNotFound},
		// A base URL that is not a completions endpoint answers 404 too, and
		// it says nothing about a model. Naming this one would send the
		// reader after a model id while the address is what is wrong.
		{"404 with no model in it", &failure.APIError{Status: 404, Message: "404 page not found"}, failure.ClassUnclassified},
		{"openai 500", &failure.APIError{Status: 500, Message: "The server had an error"}, failure.ClassOverloaded},
		{"openai 503", &failure.APIError{Status: 503, Message: "Service Unavailable"}, failure.ClassOverloaded},
		{"openai transport 401", &failure.APIError{Status: 401, Message: "invalid api key"}, failure.ClassAuth},
		{"openai transport 429", &failure.APIError{Status: 429, Message: "slow down"}, failure.ClassRateLimit},

		// anthropic messages, and any gateway profile speaking it
		{"anthropic 401", anthropicError(t, 401, `{"error":{"type":"authentication_error","message":"invalid x-api-key"}}`), failure.ClassAuth},
		{"anthropic 429", anthropicError(t, 429, `{"error":{"type":"rate_limit_error","message":"Number of request tokens has exceeded your per-minute rate limit"}}`), failure.ClassRateLimit},
		{"anthropic 529", anthropicError(t, 529, `{"error":{"type":"overloaded_error","message":"Overloaded"}}`), failure.ClassOverloaded},
		{"anthropic credit", anthropicError(t, 400, `{"error":{"type":"invalid_request_error","message":"Your credit balance is too low to access the API"}}`), failure.ClassQuota},
		{"anthropic context", anthropicError(t, 400, `{"error":{"type":"invalid_request_error","message":"prompt is too long: 210000 tokens > 200000"}}`), failure.ClassContextLength},
		{"anthropic 404 model", anthropicError(t, 404, `{"error":{"type":"not_found_error","message":"model: claude-x"}}`), failure.ClassModelNotFound},

		// gemini, whose own refusals are read off the wire, and a gateway or
		// an SDK in front of it that reports the status in prose
		{"gemini 429", &failure.APIError{Status: 429, Message: "Resource has been exhausted"}, failure.ClassRateLimit},
		{"gemini 401 in prose", errors.New("googleapi: Error 401: API key not valid"), failure.ClassAuth},
		{"gemini 403 in prose", errors.New("googleapi: Error 403: forbidden"), failure.ClassAuth},
		{"gemini 429 in prose", errors.New("googleapi: Error 429: rate limit"), failure.ClassRateLimit},
		{"gemini 503 in prose", errors.New("googleapi: Error 503: The model is overloaded"), failure.ClassOverloaded},
		{"gemini 404 in prose", errors.New("googleapi: Error 404: models/gemini-x is not found for API version v1beta, or is not supported for generateContent"), failure.ClassModelNotFound},

		// the transport, which belongs to no dialect
		{"cancelled", context.Canceled, failure.ClassCancelled},
		{"wrapped cancellation", &url.Error{Op: "Post", URL: "https://api.openai.com", Err: context.Canceled}, failure.ClassCancelled},
		{"refused", &url.Error{Op: "Post", URL: "https://api.openai.com", Err: syscall.ECONNREFUSED}, failure.ClassNetwork},
		{"dns", &url.Error{Op: "Post", URL: "https://api.example", Err: &net.DNSError{Err: "no such host"}}, failure.ClassNetwork},
		{"deadline", context.DeadlineExceeded, failure.ClassNetwork},
		{"dropped mid-stream", errors.New("unexpected EOF"), failure.ClassNetwork},
		{"malformed body", errors.New("invalid character 'h' looking for beginning of value"), failure.ClassMalformed},

		// and the one that has no name
		{"unrecognised", errors.New("something went sideways"), failure.ClassUnclassified},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, ok := failure.As(classify(tc.err))
			if !ok {
				t.Fatalf("classify returned an unclassified error: %v", tc.err)
			}
			if f.Class != tc.want {
				t.Errorf("class = %q, want %q (message %q)", f.Class, tc.want, f.Message)
			}
		})
	}
}

// The table above is written in the phrases the classifier looks for, which
// is why it never caught this: `contextPhrases` carried a bare "max_tokens"
// and every one of the strings below that names that field read as a window
// that had filled up. Two of them are not about the window at all — an
// output ceiling set above the model's, and a field name the model does not
// take — and the second is a request the client makes itself, since the
// `openai-compatible` path sends the deprecated field on purpose for any
// model the table does not call reasoning. Both offered "compact now",
// which spends a summary request and comes back to the identical 400.
//
// So this table is the literal strings the four dialects emit, copied
// rather than paraphrased, and it asserts the three cases apart.
func TestClassify_TheLiteralStringsTheDialectsEmit(t *testing.T) {
	classify := failure.NewClassifier("openai", "OPENAI_API_KEY", "")

	cases := []struct {
		name string
		err  error
		want failure.Class
	}{
		// The window is genuinely full. Every dialect says so in its own
		// words and none of them says it with a field name.
		{
			"openai context",
			&failure.APIError{Status: 400, Code: "context_length_exceeded", Message: "This model's maximum context length is 128000 tokens. However, your messages resulted in 130524 tokens. Please reduce the length of the messages."},
			failure.ClassContextLength,
		},
		{
			"openrouter context",
			&failure.APIError{Status: 400, Message: "This endpoint's maximum context length is 163840 tokens. However, you requested about 200019 tokens (196019 of text input, 4000 in the output). Please reduce the length of either one."},
			failure.ClassContextLength,
		},
		{
			"anthropic context",
			anthropicError(t, 400, `{"error":{"type":"invalid_request_error","message":"prompt is too long: 210410 tokens > 200000 maximum"}}`),
			failure.ClassContextLength,
		},
		{
			"gemini context",
			&failure.APIError{Status: 400, Message: "The input token count (1305678) exceeds the maximum number of tokens allowed (1048575)."},
			failure.ClassContextLength,
		},

		// The output ceiling is above what the model will write. The
		// conversation is whatever size it was; compacting it changes
		// nothing, and the fix is a smaller ceiling.
		{
			"openai output ceiling",
			&failure.APIError{Status: 400, Message: "max_tokens is too large: 200000. This model supports at most 100000 completion tokens, whereas you provided 200000."},
			failure.ClassUnclassified,
		},
		{
			"anthropic output ceiling",
			anthropicError(t, 400, `{"error":{"type":"invalid_request_error","message":"max_tokens: 200000 > 64000, which is the maximum allowed number of output tokens for claude-sonnet-4-5-20250929"}}`),
			failure.ClassUnclassified,
		},

		// The request named a field this model does not take. The first is
		// the one the client sends itself.
		{
			"openai deprecated field",
			&failure.APIError{Status: 400, Message: "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead."},
			failure.ClassUnclassified,
		},
		{
			"openai unsupported value",
			&failure.APIError{Status: 400, Message: "Unsupported value: 'temperature' does not support 0.5 with this model. Only the default (1) value is supported."},
			failure.ClassUnclassified,
		},
		{
			"ollama unknown field",
			&failure.APIError{Status: 400, Message: `{"error":{"message":"unknown field max_completion_tokens","type":"invalid_request_error"}}`},
			failure.ClassUnclassified,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, ok := failure.As(classify(tc.err))
			if !ok {
				t.Fatalf("classify returned an unclassified error: %v", tc.err)
			}
			if f.Class != tc.want {
				t.Errorf("class = %q, want %q (message %q)", f.Class, tc.want, f.Message)
			}
		})
	}
}

func TestClassify_SentinelsMatchTheClass(t *testing.T) {
	classify := failure.NewClassifier("openai", "OPENAI_API_KEY", "")
	for class, sentinel := range failure.Sentinels {
		f := &failure.Failure{Class: class}
		if !errors.Is(f, sentinel) {
			t.Errorf("errors.Is on %q did not match its sentinel", class)
		}
	}
	err := classify(&failure.APIError{Status: 401, Message: "nope"})
	if !errors.Is(err, failure.ErrAuth) {
		t.Errorf("a 401 should match ErrAuth, got %v", err)
	}
	if errors.Is(err, failure.ErrRateLimited) {
		t.Errorf("a 401 should not match ErrRateLimited")
	}
}

func TestClassify_KeepsTheProvidersOwnWords(t *testing.T) {
	classify := failure.NewClassifier("openai", "OPENAI_API_KEY", "")
	f, _ := failure.As(classify(&failure.APIError{Status: 400, Message: "Unknown parameter: 'reasoning'"}))
	if f.Class != failure.ClassUnclassified {
		t.Fatalf("class = %q, want unclassified", f.Class)
	}
	detail := f.Detail()
	if len(detail) != 1 || detail[0] != "Unknown parameter: 'reasoning'" {
		t.Errorf("the message should reach the detail body, got %q", detail)
	}
}

func TestClassify_BoundsTheMessage(t *testing.T) {
	long := make([]byte, failure.MaxMessage*3)
	for i := range long {
		long[i] = 'x'
	}
	classify := failure.NewClassifier("openai", "OPENAI_API_KEY", "")
	f, _ := failure.As(classify(&failure.APIError{Status: 500, Message: string(long)}))
	if got := len([]rune(f.Message)); got != failure.MaxMessage+1 {
		t.Errorf("message length = %d, want %d plus the ellipsis", got, failure.MaxMessage)
	}
}

func TestClassify_PassesAClassifiedFailureThrough(t *testing.T) {
	first := failure.NewClassifier("openai", "OPENAI_API_KEY", "sk-abcd")
	second := failure.NewClassifier("litellm", "LITELLM_KEY", "sk-zzzz")
	once := first(&failure.APIError{Status: 401, Message: "nope"})
	twice := second(once)
	f, ok := failure.As(twice)
	if !ok {
		t.Fatal("expected a classified failure")
	}
	if f.Provider != "openai" {
		t.Errorf("provider = %q, want the dialect that first named the failure", f.Provider)
	}
}

func TestClassify_CarriesTheKeyItSent(t *testing.T) {
	classify := failure.NewClassifier("openai", "ACME_API_KEY or OPENAI_API_KEY", "sk-live-abcd4f9c")
	f, _ := failure.As(classify(&failure.APIError{Status: 401, Message: "nope"}))
	if f.KeyTail != "4f9c" {
		t.Errorf("KeyTail = %q, want the last four characters", f.KeyTail)
	}
	if f.KeyEnv != "ACME_API_KEY or OPENAI_API_KEY" {
		t.Errorf("KeyEnv = %q", f.KeyEnv)
	}
	if f.Provider != "openai" {
		t.Errorf("Provider = %q", f.Provider)
	}
}

// Every refused request lands in the diagnostic log, because this is the
// only place a failure is named — and a cancellation does not, because it is
// the reader pressing Esc rather than anything going wrong.
func TestClassify_WritesTheRefusalToTheLog(t *testing.T) {
	path := filepath.Join(t.TempDir(), "acme.log")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	failure.SetLogger(slog.New(slog.NewTextHandler(f, nil)))
	t.Cleanup(func() { failure.SetLogger(nil) })

	classify := failure.NewClassifier("openai", "OPENAI_API_KEY", "sk-live-abcd4f9c")
	// The classified errors themselves are what other tests here assert; the
	// question this one asks is what reached the file.
	_ = classify(&failure.APIError{Status: 429, Message: "rate limit reached"})
	_ = classify(context.Canceled)

	body, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("nothing was written to the log: %v", err)
	}
	written := string(body)
	for _, want := range []string{"provider request refused", "provider=openai", `class="rate limited"`, "status=429"} {
		if !strings.Contains(written, want) {
			t.Errorf("the refusal does not say %s:\n%s", want, written)
		}
	}
	if strings.Contains(written, "cancelled") {
		t.Errorf("a cancellation reached the log:\n%s", written)
	}
	// What the recovery row needs to make an honest offer — which key was
	// sent, and where it was looked for — is for the screen. Neither is
	// worth a line in a file that outlives the session.
	for _, secret := range []string{"sk-live-abcd4f9c", "4f9c", "OPENAI_API_KEY"} {
		if strings.Contains(written, secret) {
			t.Errorf("the log carries %q:\n%s", secret, written)
		}
	}
}

// A 429 that names a wait is a rate limit whatever its wording, because
// quota means waiting will not help; one that names none keeps its wording.
func TestClassify_ARequestedWaitMakesA429ARateLimit(t *testing.T) {
	classify := failure.NewClassifier("openai", "OPENAI_API_KEY", "")
	for _, tc := range []struct {
		name string
		err  *failure.APIError
		want failure.Class
	}{
		{"quota wording and a header wait", &failure.APIError{Status: 429, Message: "You exceeded your current quota", RetryAfter: 30 * time.Second}, failure.ClassRateLimit},
		{"quota wording and a prose wait", &failure.APIError{Status: 429, Message: "You exceeded your current quota. Please retry in 34.5s"}, failure.ClassRateLimit},
		{"quota wording and no wait", &failure.APIError{Status: 429, Message: "You exceeded your current quota"}, failure.ClassQuota},
		{"insufficient_quota and no wait", &failure.APIError{Status: 429, Code: "insufficient_quota", Message: "You exceeded your current quota, please check your plan and billing details"}, failure.ClassQuota},
		{"a wait on another status changes nothing", &failure.APIError{Status: 402, Message: "payment required, retry in 5s"}, failure.ClassQuota},
		{"the plan route's code still decides first", &failure.APIError{Status: 429, Code: "subscription_sharing_usage_limit_exceeded", Message: "spent", RetryAfter: time.Minute}, failure.ClassUsageLimit},
	} {
		f, ok := failure.As(classify(tc.err))
		if !ok || f.Class != tc.want {
			t.Errorf("%s: class = %v, want %v", tc.name, f, tc.want)
		}
	}
}

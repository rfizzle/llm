package gemini

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/internal/idle"
	"github.com/rfizzle/llm/internal/llmtest"
)

// cacheOrigin is an origin that serves both the cache resource and the
// generation, and keeps every request it was sent.
type cacheOrigin struct {
	mu        sync.Mutex
	creates   []map[string]any
	createURL []string
	turns     []map[string]any
	// status is what a create answers; 200 serves expire as the cache's
	// expiry.
	status int
	expire time.Time
	name   string
}

func (o *cacheOrigin) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	raw, _ := io.ReadAll(r.Body)
	var body map[string]any
	_ = json.Unmarshal(raw, &body)
	o.mu.Lock()
	defer o.mu.Unlock()
	if strings.HasSuffix(r.URL.Path, "/cachedContents") {
		o.creates = append(o.creates, body)
		o.createURL = append(o.createURL, r.Method+" "+r.URL.Path)
		if o.status != 0 && o.status != http.StatusOK {
			w.WriteHeader(o.status)
			_, _ = io.WriteString(w, `{"error":{"code":500,"message":"unavailable","status":"INTERNAL"}}`)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		out, _ := json.Marshal(map[string]any{"name": o.name, "model": body["model"], "expireTime": o.expire.Format(time.RFC3339)})
		_, _ = w.Write(out)
		return
	}
	o.turns = append(o.turns, body)
	w.Header().Set("Content-Type", "text/event-stream")
	_, _ = io.WriteString(w, minimalChunk)
}

// longHead is a system prompt and a tool catalogue far past the floor the
// backend caches from.
func longHead() (llm.Message, llm.CompletionOpts) {
	return llm.Message{Role: llm.RoleSystem, Content: strings.Repeat("x", minGeminiCachedTokens*5)},
		llm.CompletionOpts{
			Tools:      []llm.Tool{{Name: "read_file", Description: "Read", Parameters: json.RawMessage(`{"type":"object"}`)}},
			ToolChoice: llm.ToolChoiceAuto,
		}
}

func runCacheTurn(t *testing.T, p *Provider, msgs ...llm.Message) {
	t.Helper()
	head, opts := longHead()
	events, err := p.StreamCompletion(context.Background(), append([]llm.Message{head}, msgs...), opts)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := llmtest.Drain(t, events); err != nil {
		t.Fatalf("the turn failed: %v", err)
	}
}

// A long fixed head is created as a cache once, and every later turn names it
// instead of repeating the head.
func TestCache_AHeadIsCreatedOnceAndThenNamed(t *testing.T) {
	now := time.Date(2026, 9, 10, 0, 0, 0, 0, time.UTC)
	origin := &cacheOrigin{name: "cachedContents/one", expire: now.Add(time.Hour)}
	srv := llmtest.HTTP.NewServer(origin)
	defer srv.Close()
	p := newTestProvider(t, srv.URL, func(p *Provider) { p.cache.now = func() time.Time { return now } })

	runCacheTurn(t, p, llm.Message{Role: llm.RoleUser, Content: "one"})
	runCacheTurn(t, p, llm.Message{Role: llm.RoleUser, Content: "two"})

	if len(origin.creates) != 1 || origin.createURL[0] != "POST /v1beta/cachedContents" {
		t.Fatalf("creates = %v", origin.createURL)
	}
	create := origin.creates[0]
	if create["model"] != "models/gemini-2.5-flash" {
		t.Errorf("model = %v", create["model"])
	}
	for _, key := range []string{"systemInstruction", "tools", "toolConfig"} {
		if create[key] == nil {
			t.Errorf("the cache lacks %s: %v", key, create)
		}
	}
	if create["ttl"] != "3600s" {
		t.Errorf("ttl = %v, want the default lifetime as the API spells it", create["ttl"])
	}
	if _, ok := create["contents"]; ok {
		t.Errorf("the conversation does not belong in the cache, got %v", create["contents"])
	}

	if len(origin.turns) != 2 {
		t.Fatalf("turns = %d", len(origin.turns))
	}
	for i, turn := range origin.turns {
		if turn["cachedContent"] != "cachedContents/one" {
			t.Errorf("turn %d cachedContent = %v", i, turn["cachedContent"])
		}
		for _, key := range []string{"systemInstruction", "tools", "toolConfig"} {
			if _, ok := turn[key]; ok {
				t.Errorf("turn %d repeats %s beside the cache's name", i, key)
			}
		}
		if turn["contents"] == nil {
			t.Errorf("turn %d carries no conversation: %v", i, turn)
		}
	}
}

// A cache past its expiry is made again.
func TestCache_ExpiryIsHonoured(t *testing.T) {
	now := time.Date(2026, 9, 10, 0, 0, 0, 0, time.UTC)
	origin := &cacheOrigin{name: "cachedContents/one", expire: now.Add(10 * time.Minute)}
	srv := llmtest.HTTP.NewServer(origin)
	defer srv.Close()
	p := newTestProvider(t, srv.URL, func(p *Provider) { p.cache.now = func() time.Time { return now } })

	runCacheTurn(t, p, llm.Message{Role: llm.RoleUser, Content: "one"})
	now = now.Add(9 * time.Minute)
	runCacheTurn(t, p, llm.Message{Role: llm.RoleUser, Content: "two"})
	if len(origin.creates) != 1 {
		t.Fatalf("a cache inside its expiry is reused, creates = %d", len(origin.creates))
	}
	now = now.Add(2 * time.Minute)
	origin.expire = now.Add(10 * time.Minute)
	runCacheTurn(t, p, llm.Message{Role: llm.RoleUser, Content: "three"})
	if len(origin.creates) != 2 {
		t.Errorf("a cache past its expiry is made again, creates = %d", len(origin.creates))
	}
}

// Context caching is a saving and never a reason a turn cannot run: when the
// cache cannot be made, the whole request goes, and the next turn tries again.
func TestCache_AFailedCreateFallsBackToTheFullRequest(t *testing.T) {
	origin := &cacheOrigin{status: 500}
	srv := llmtest.HTTP.NewServer(origin)
	defer srv.Close()
	p := newTestProvider(t, srv.URL)

	runCacheTurn(t, p, llm.Message{Role: llm.RoleUser, Content: "one"})
	runCacheTurn(t, p, llm.Message{Role: llm.RoleUser, Content: "two"})

	if len(origin.creates) != 2 {
		t.Errorf("a failed create is not remembered, creates = %d", len(origin.creates))
	}
	for i, turn := range origin.turns {
		if _, ok := turn["cachedContent"]; ok {
			t.Errorf("turn %d names a cache that was never made", i)
		}
		for _, key := range []string{"systemInstruction", "tools", "toolConfig"} {
			if turn[key] == nil {
				t.Errorf("turn %d lacks %s", i, key)
			}
		}
	}
}

// A create that answers without a name is no cache.
func TestCache_ACreateWithoutANameIsNoCache(t *testing.T) {
	origin := &cacheOrigin{expire: time.Now().Add(time.Hour)}
	srv := llmtest.HTTP.NewServer(origin)
	defer srv.Close()
	p := newTestProvider(t, srv.URL)

	runCacheTurn(t, p, llm.Message{Role: llm.RoleUser, Content: "one"})
	if _, ok := origin.turns[0]["cachedContent"]; ok {
		t.Errorf("turn names a cache the API never named: %v", origin.turns[0])
	}
}

// A short head costs more to cache than to send, and makes no request.
func TestCache_AShortHeadMakesNoCache(t *testing.T) {
	origin := &cacheOrigin{name: "cachedContents/one", expire: time.Now().Add(time.Hour)}
	srv := llmtest.HTTP.NewServer(origin)
	defer srv.Close()
	p := newTestProvider(t, srv.URL)

	events, err := p.StreamCompletion(context.Background(),
		[]llm.Message{{Role: llm.RoleSystem, Content: "brief"}, {Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatal(err)
	}
	_, _, _, _ = llmtest.Drain(t, events)
	if len(origin.creates) != 0 {
		t.Errorf("creates = %d, want none", len(origin.creates))
	}
	want := map[string]any{"role": "user", "parts": []any{map[string]any{"text": "brief"}}}
	if !reflect.DeepEqual(origin.turns[0]["systemInstruction"], any(want)) {
		t.Errorf("systemInstruction = %v", origin.turns[0]["systemInstruction"])
	}
}

// The lifetime the session configured is the one the cache is made for.
func TestCache_SendsTheConfiguredLifetime(t *testing.T) {
	for _, tc := range []struct{ configured, want string }{
		{"5m", "300s"},
		{"1h", "3600s"},
		{"", "3600s"},
	} {
		t.Run(tc.configured, func(t *testing.T) {
			origin := &cacheOrigin{name: "cachedContents/one", expire: time.Now().Add(time.Hour)}
			srv := llmtest.HTTP.NewServer(origin)
			defer srv.Close()
			p, err := New(llm.ResolveOpts{APIKey: "test-key", BaseURL: srv.URL, HTTPClient: llmtest.HTTP.Client(), CacheTTL: tc.configured})
			if err != nil {
				t.Fatal(err)
			}
			runCacheTurn(t, p, llm.Message{Role: llm.RoleUser, Content: "one"})
			if len(origin.creates) != 1 || origin.creates[0]["ttl"] != tc.want {
				t.Errorf("creates = %v, want ttl %q", origin.creates, tc.want)
			}
		})
	}
}

// hangingCreate answers a cache create never, and every turn as usual.
type hangingCreate struct {
	cacheOrigin
	creating chan struct{}
}

func (o *hangingCreate) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if strings.HasSuffix(r.URL.Path, "/cachedContents") {
		select {
		case o.creating <- struct{}{}:
		default:
		}
		<-r.Context().Done()
		return
	}
	o.cacheOrigin.ServeHTTP(w, r)
}

// A create that is accepted and never answered is abandoned at the idle
// deadline: the turn goes ahead uncached, and the next one is not held behind
// the cache's lock.
func TestCache_ACreateThatNeverAnswersIsAbandonedAtTheIdleDeadline(t *testing.T) {
	origin := &hangingCreate{creating: make(chan struct{}, 4)}
	srv := llmtest.HTTP.NewServer(origin)
	defer srv.Close()
	p := newTestProvider(t, srv.URL, func(p *Provider) { p.Deadline = idle.After(llmtest.Idle) })

	done := make(chan struct{})
	go func() {
		defer close(done)
		runCacheTurn(t, p, llm.Message{Role: llm.RoleUser, Content: "one"})
		runCacheTurn(t, p, llm.Message{Role: llm.RoleUser, Content: "two"})
	}()
	select {
	case <-done:
	case <-time.After(20 * llmtest.Idle):
		t.Fatal("a create that never answers held the turn")
	}
	origin.mu.Lock()
	defer origin.mu.Unlock()
	if len(origin.turns) != 2 {
		t.Fatalf("turns = %d, want both to proceed", len(origin.turns))
	}
	for i, turn := range origin.turns {
		if _, ok := turn["cachedContent"]; ok {
			t.Errorf("turn %d names a cache that was never made", i)
		}
		if turn["systemInstruction"] == nil {
			t.Errorf("turn %d lacks the head it was left to send", i)
		}
	}
}

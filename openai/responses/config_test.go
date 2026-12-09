package responses

import (
	"net/http"
	"testing"
	"time"

	"github.com/rfizzle/llm/internal/llmtest"
)

// A provider built from a Config reads nothing from the environment, takes
// the idle deadline from the Config and names its failures as the Config does.
func TestNewWith_ReadsTheConfigAndNoEnvironment(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "from-the-environment")
	p := NewWith(Config{HTTPClient: llmtest.HTTP.Client(), APIKey: "k", BaseURL: "http://unused/v1/", Model: "m", Name: "gw", StreamIdleSeconds: 7})
	if p.apiKey != "k" || p.model != "m" || p.name != "gw" || p.baseURL != "http://unused/v1" {
		t.Errorf("provider = %+v", p)
	}
	if got := p.Idle(); got != 7*time.Second {
		t.Errorf("idle = %v, want 7s", got)
	}
}

func TestNewWith_EmptyFieldsTakeTheDefaults(t *testing.T) {
	p := NewWith(Config{})
	if p.model != defaultResponsesModel || p.name != "openai-responses" || p.baseURL != defaultResponsesBaseURL {
		t.Errorf("provider = %+v", p)
	}
}

// The caller's client is copied, not changed.
func TestNewWith_LeavesTheCallersClientAsItWas(t *testing.T) {
	c := &http.Client{}
	NewWith(Config{HTTPClient: c})
	if c.CheckRedirect != nil {
		t.Error("the caller's client was changed")
	}
}

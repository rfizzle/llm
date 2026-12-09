//go:build integration

package gemini

import (
	"context"
	"encoding/json"
	"os"
	"testing"

	"github.com/rfizzle/llm"
)

// The hermetic tests pin what this backend sends; none can say whether the
// real API accepts it. These do, for what its documentation leaves open: a
// signature replayed on the next request, on a function call and on a text
// part.
//
// They cost real requests, so they run only when pointed at a key:
//
//	ACME_GEMINI_IT_KEY=… \
//	go test ./gemini -tags integration -run SignatureIntegration -v
//
// ACME_GEMINI_IT_URL names a gateway instead of Google's endpoint and
// ACME_GEMINI_IT_MODEL a model other than the one the backend runs its bounded
// calls on.

func signatureIntegrationProvider(t *testing.T) (*Provider, string) {
	t.Helper()
	key := os.Getenv("ACME_GEMINI_IT_KEY")
	if key == "" {
		t.Skip("set ACME_GEMINI_IT_KEY to run")
	}
	model := os.Getenv("ACME_GEMINI_IT_MODEL")
	if model == "" {
		model = cheapGeminiModel
	}
	p, err := New(llm.ResolveOpts{
		APIKey:  key,
		BaseURL: os.Getenv("ACME_GEMINI_IT_URL"),
		Model:   model,
	})
	if err != nil {
		t.Fatal(err)
	}
	return p, model
}

// reply is one turn read to its end, as the message an app would store.
type reply struct {
	message llm.Message
	final   llm.StreamEvent
}

func ask(t *testing.T, p *Provider, model string, msgs []llm.Message, opts llm.CompletionOpts) reply {
	t.Helper()
	opts.Model = model
	ch, err := p.StreamCompletion(context.Background(), msgs, opts)
	if err != nil {
		t.Fatal(err)
	}
	var r reply
	for ev := range ch {
		if ev.Err != nil {
			t.Fatalf("the API refused the request: %v", ev.Err)
		}
		r.message.Content += ev.Token
		if ev.Done {
			r.final = ev
		}
	}
	r.message.Role = llm.RoleAssistant
	r.message.ToolCalls = r.final.ToolCalls
	r.message.Reasoning = r.final.Reasoning
	r.message.ContentSignature = r.final.ContentSignature
	return r
}

var weatherTool = llm.Tool{
	Name:        "get_weather",
	Description: "Returns the current weather for a city.",
	Parameters:  json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`),
}

// A call is asked for, answered, and the model replies: the second request
// replays the first reply's function call with its signature.
func TestSignatureIntegration_ToolRoundWithSignatures(t *testing.T) {
	p, model := signatureIntegrationProvider(t)
	msgs := []llm.Message{{Role: llm.RoleUser, Content: "What is the weather in Paris? Use the tool."}}
	first := ask(t, p, model, msgs, llm.CompletionOpts{Tools: []llm.Tool{weatherTool}, MaxTokens: 1024})
	if len(first.message.ToolCalls) == 0 {
		t.Fatal("the model made no call, so there is nothing to replay")
	}
	t.Logf("the call's signature is %d characters", len(first.message.ToolCalls[0].Signature))
	msgs = append(msgs, first.message, llm.Message{
		Role: llm.RoleTool, ToolCallID: first.message.ToolCalls[0].ID, Content: "18 degrees and cloudy",
	})
	second := ask(t, p, model, msgs, llm.CompletionOpts{Tools: []llm.Tool{weatherTool}, MaxTokens: 1024})
	if second.message.Content == "" && len(second.message.ToolCalls) == 0 {
		t.Error("the second request was accepted and answered nothing")
	}
}

// A plain exchange: when the first reply's terminal event
// carries a signature for its text, the second request replays it and is
// accepted.
func TestSignatureIntegration_TextRoundReplaysItsSignature(t *testing.T) {
	p, model := signatureIntegrationProvider(t)
	msgs := []llm.Message{{Role: llm.RoleUser, Content: "Name a prime number between 10 and 20."}}
	first := ask(t, p, model, msgs, llm.CompletionOpts{MaxTokens: 1024})
	if first.message.ContentSignature == "" {
		t.Log("the model returned no signature on its text, so replaying one is not checked")
	} else {
		t.Logf("the text carried a signature of %d characters", len(first.message.ContentSignature))
	}
	msgs = append(msgs, first.message, llm.Message{Role: llm.RoleUser, Content: "And the next prime after it?"})
	second := ask(t, p, model, msgs, llm.CompletionOpts{MaxTokens: 1024})
	if second.message.Content == "" {
		t.Error("the second request was accepted and answered nothing")
	}
}

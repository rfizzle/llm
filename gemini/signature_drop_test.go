package gemini

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/internal/llmtest"
)

// placeholderB64 is the placeholder as it travels: the bytes of the documented
// text, base64-encoded. That this is the form the live API accepts is not yet
// confirmed; the integration tests settle it.
const placeholderB64 = "c2tpcF90aG91Z2h0X3NpZ25hdHVyZV92YWxpZGF0b3I="

func TestSignaturePlaceholder_WireForm(t *testing.T) {
	if got := encodeSignature([]byte(signaturePlaceholder)); got != placeholderB64 {
		t.Errorf("placeholder on the wire = %q, want %q", got, placeholderB64)
	}
}

func signedHistory() []llm.Message {
	sig := "Ag=="
	return []llm.Message{
		{Role: llm.RoleUser, Content: "first"},
		{Role: llm.RoleAssistant, Reasoning: []llm.ReasoningBlock{{Text: "old", Signature: sig}},
			ToolCalls: []llm.ToolCall{{ID: "c1", Name: "f", Arguments: `{}`, Signature: sig}}},
		{Role: llm.RoleTool, ToolCallID: "c1", Content: "r1"},
		{Role: llm.RoleAssistant, Content: "done", ContentSignature: sig},
		{Role: llm.RoleUser, Content: "second"},
		{Role: llm.RoleAssistant, Reasoning: []llm.ReasoningBlock{{Text: "new", Signature: sig}}, Content: "working", ContentSignature: sig,
			ToolCalls: []llm.ToolCall{
				{ID: "c2", Name: "f", Arguments: `{}`, Signature: sig},
				{ID: "c3", Name: "g", Arguments: `{}`},
			}},
		{Role: llm.RoleTool, ToolCallID: "c2", Content: "r2"},
		{Role: llm.RoleTool, ToolCallID: "c3", Content: "r3"},
		{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "c4", Name: "f", Arguments: `{}`, Signature: sig}}},
		{Role: llm.RoleTool, ToolCallID: "c4", Content: "r4"},
	}
}

// Every call that carries a signature, as the model and call index it sits on.
func signedCalls(t *testing.T, contents []content) []string {
	t.Helper()
	var out []string
	for i, c := range contents {
		for _, p := range c.Parts {
			if p.Thought {
				t.Errorf("content %d carries a thought part", i)
			}
			if len(p.ThoughtSignature) > 0 {
				name := "non-call"
				if p.FunctionCall != nil {
					name = p.FunctionCall.Name
				}
				out = append(out, fmt.Sprintf("%d:%s:%s", i, name, encodeSignature(p.ThoughtSignature)))
			}
		}
	}
	return out
}

func TestWithoutSignatures_PlaceholderOnTheFirstCallOfEachCurrentStep(t *testing.T) {
	contents, _ := toGeminiContents(signedHistory())
	got := signedCalls(t, withoutSignatures(contents, "gemini-3.7-flash"))
	// Content 5 is the current turn's first model content, 7 the next step;
	// the parallel results are one function content between them.
	want := []string{"5:f:" + placeholderB64, "7:f:" + placeholderB64}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Errorf("signed parts = %v, want %v", got, want)
	}
}

func TestWithoutSignatures_EarlierModelsGetNone(t *testing.T) {
	for _, model := range []string{"gemini-2.5-flash", "models/gemini-1.5-pro", "Gemini-2.0-flash"} {
		contents, _ := toGeminiContents(signedHistory())
		if got := signedCalls(t, withoutSignatures(contents, model)); len(got) != 0 {
			t.Errorf("%s: signed parts = %v, want none", model, got)
		}
	}
}

func TestWithoutSignatures_KeepsTheShapeOtherwise(t *testing.T) {
	want, _ := toGeminiContents(signedHistory())
	got := withoutSignatures(want, "gemini-3.7-flash")
	// One model content held only thinking before; none here does, so the
	// contents line up and roles are unchanged.
	if len(got) != len(want) {
		t.Fatalf("contents %d, want %d", len(got), len(want))
	}
	for i := range got {
		if got[i].Role != want[i].Role {
			t.Errorf("content %d role %q, want %q", i, got[i].Role, want[i].Role)
		}
	}
	if len(got[5].Parts) != 3 || got[5].Parts[0].Text != "working" {
		t.Errorf("the text and both calls stay, the thought goes: %+v", got[5].Parts)
	}
}

// A turn that left only thinking, as a cut or failed turn does, is removed
// whole. The contents on either side of it then meet, and are joined when
// they are one role, so the request never holds two of a role in a row that
// the history did not.
func TestWithoutSignatures_JoinsTheNeighboursOfARemovedTurn(t *testing.T) {
	thinking := content{Role: "model", Parts: []part{{Text: "t", Thought: true}}}
	user := func(s string) content { return content{Role: "user", Parts: []part{{Text: s}}} }
	model := func(s string) content { return content{Role: "model", Parts: []part{{Text: s}}} }

	got := withoutSignatures([]content{user("a"), thinking, user("b")}, "gemini-2.5-flash")
	if len(got) != 1 || got[0].Role != "user" || len(got[0].Parts) != 2 ||
		got[0].Parts[0].Text != "a" || got[0].Parts[1].Text != "b" {
		t.Errorf("user turns around a removed turn: %+v", got)
	}

	got = withoutSignatures([]content{user("a"), model("x"), thinking, model("y"), user("b")}, "gemini-2.5-flash")
	if len(got) != 3 || got[1].Role != "model" || len(got[1].Parts) != 2 || got[2].Parts[0].Text != "b" {
		t.Errorf("model turns around a removed turn: %+v", got)
	}

	// Two of a role that were already side by side are left as they were.
	got = withoutSignatures([]content{user("a"), user("b")}, "gemini-2.5-flash")
	if len(got) != 2 {
		t.Errorf("contents the history put together stay apart: %+v", got)
	}

	// A removed turn at the start or the end has no pair to join.
	got = withoutSignatures([]content{thinking, user("a"), thinking}, "gemini-2.5-flash")
	if len(got) != 1 || len(got[0].Parts) != 1 {
		t.Errorf("a removed turn at an end: %+v", got)
	}
}

func TestNeedsCallSignature(t *testing.T) {
	for model, want := range map[string]bool{
		"gemini-3.7-flash":                 true,
		"gemini-3-pro-preview":             true,
		"models/gemini-4-pro":              true,
		"gemini-2.5-flash":                 false,
		"models/gemini-2.0-flash":          false,
		"gemini-1.5-pro":                   false,
		"GEMINI-1.5-FLASH":                 false,
		"gemini-20-pro":                    true,
		"gemini-pro-latest":                true,
		"my-gateway-model":                 true,
		"":                                 true,
		"gemini-2":                         false,
		"publishers/google/gemini-2.5-pro": false,
	} {
		if got := needsCallSignature(model); got != want {
			t.Errorf("needsCallSignature(%q) = %v, want %v", model, got, want)
		}
	}
}

// With the option on and a Gemini 2.5 model, the request holds no signature
// key anywhere; on a Gemini 3 model it holds the placeholder only. The option
// off sends what it did before.
func TestRequest_DropThoughtSignaturesOnTheWire(t *testing.T) {
	msgs := signedHistory()
	srv := func(model string, drop bool) string {
		var raw string
		s := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, _ := io.ReadAll(r.Body)
			raw = string(body)
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, minimalChunk)
		}))
		defer s.Close()
		p, err := New(llm.ResolveOpts{APIKey: "k", BaseURL: s.URL, HTTPClient: llmtest.HTTP.Client(), DropThoughtSignatures: drop})
		if err != nil {
			t.Fatal(err)
		}
		ch, err := p.StreamCompletion(context.Background(), msgs, llm.CompletionOpts{Model: model})
		if err != nil {
			t.Fatal(err)
		}
		if _, _, _, err := llmtest.Drain(t, ch); err != nil {
			t.Fatal(err)
		}
		return raw
	}

	off := srv("gemini-3.7-flash", false)
	if strings.Count(off, `"thoughtSignature":"Ag=="`) != 7 || !strings.Contains(off, `"thought":true`) {
		t.Errorf("the default sends every signature and thought part back:\n%s", off)
	}
	on25 := srv("gemini-2.5-flash", true)
	if strings.Contains(on25, "thoughtSignature") || strings.Contains(on25, `"thought"`) {
		t.Errorf("no signature or thought part for 2.5:\n%s", on25)
	}
	on3 := srv("gemini-3.7-flash", true)
	if strings.Count(on3, "thoughtSignature") != 2 || strings.Count(on3, placeholderB64) != 2 || strings.Contains(on3, `"thought"`) {
		t.Errorf("only the two placeholders for 3:\n%s", on3)
	}
	at := strings.Index(on3, placeholderB64)
	start := strings.LastIndex(on3[:at], "{")
	t.Logf("function-call part with the option on: %s", on3[start:at+strings.Index(on3[at:], "}}}")+3])
}

// The response side: nothing signed is kept and the thinking still streams.
func TestStream_DropThoughtSignaturesReadsNone(t *testing.T) {
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: "+partsChunk(`{"thought":true,"text":"hm","thoughtSignature":"AQ=="}`)+"\n\n")
		fmt.Fprint(w, "data: "+partsChunk(`{"text":"hello","thoughtSignature":"Ag=="}`)+"\n\n")
		fmt.Fprint(w, "data: "+partsChunk(`{"functionCall":{"name":"f","args":{}},"thoughtSignature":"Aw=="}`)+"\n\n")
	}))
	defer srv.Close()

	// By name, as an app builds it.
	p, err := llm.Resolve("gemini", llm.ResolveOpts{APIKey: "k", BaseURL: srv.URL, HTTPClient: llmtest.HTTP.Client(), DropThoughtSignatures: true})
	if err != nil {
		t.Fatal(err)
	}
	ch, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatal(err)
	}
	var thinking, text string
	var final llm.StreamEvent
	for ev := range ch {
		if ev.Err != nil {
			t.Fatal(ev.Err)
		}
		thinking += ev.Thinking
		text += ev.Token
		if ev.Done {
			final = ev
		}
	}
	if thinking != "hm" || text != "hello" {
		t.Errorf("thinking %q, text %q", thinking, text)
	}
	if final.ContentSignature != "" || final.Reasoning != nil {
		t.Errorf("kept a signature: %q %+v", final.ContentSignature, final.Reasoning)
	}
	if len(final.ToolCalls) != 1 || final.ToolCalls[0].Signature != "" {
		t.Errorf("calls = %+v", final.ToolCalls)
	}
}

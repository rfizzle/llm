package gemini

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/internal/llmtest"
)

func applyChunks(t *testing.T, chunks ...string) (*accumulator, []llm.StreamEvent) {
	t.Helper()
	a := &accumulator{}
	var events []llm.StreamEvent
	for _, raw := range chunks {
		var c chunk
		if err := json.Unmarshal([]byte(raw), &c); err != nil {
			t.Fatal(err)
		}
		events = append(events, a.apply(&c)...)
	}
	return a, events
}

func partsChunk(parts string) string {
	return `{"candidates":[{"content":{"parts":[` + parts + `]}}]}`
}

// "AQL/" is base64 of 01 02 ff.
const sigB64 = "AQL/"

func TestAccumulate_SignedTextIsRecordedAndStillStreams(t *testing.T) {
	a, events := applyChunks(t, partsChunk(`{"text":"hi","thoughtSignature":"`+sigB64+`"}`))
	if string(a.contentSig) != "\x01\x02\xff" {
		t.Errorf("contentSig = %v", a.contentSig)
	}
	if len(events) != 1 || events[0].Token != "hi" {
		t.Errorf("events = %+v", events)
	}
}

func TestAccumulate_SignatureOnAnEmptyTextChunkIsKept(t *testing.T) {
	a, events := applyChunks(t,
		partsChunk(`{"text":"one "}`),
		partsChunk(`{"text":"two"}`),
		partsChunk(`{"text":"","thoughtSignature":"`+sigB64+`"}`),
	)
	if string(a.contentSig) != "\x01\x02\xff" {
		t.Errorf("contentSig = %v", a.contentSig)
	}
	if len(events) != 2 {
		t.Errorf("an empty chunk adds no token, got %+v", events)
	}
}

func TestAccumulate_LastTextSignatureWins(t *testing.T) {
	a, _ := applyChunks(t,
		partsChunk(`{"text":"a","thoughtSignature":"AQ=="}`),
		partsChunk(`{"text":"b","thoughtSignature":"Ag=="}`),
		partsChunk(`{"text":"c"}`),
	)
	if string(a.contentSig) != "\x02" {
		t.Errorf("contentSig = %v", a.contentSig)
	}
}

func TestAccumulate_OtherSignaturesAreNotTheTexts(t *testing.T) {
	a, _ := applyChunks(t, partsChunk(
		`{"thought":true,"text":"hm","thoughtSignature":"AQ=="},`+
			`{"inlineData":{"mimeType":"image/png","data":"AA=="},"thoughtSignature":"Ag=="},`+
			`{"functionCall":{"name":"f","args":{}},"thoughtSignature":"Aw=="}`))
	if len(a.contentSig) != 0 {
		t.Errorf("contentSig = %v, want none", a.contentSig)
	}
	if len(a.reasoning) != 1 || a.reasoning[0].Signature != "AQ==" {
		t.Errorf("reasoning = %+v", a.reasoning)
	}
	if len(a.calls) != 1 || a.calls[0].Signature != "Aw==" {
		t.Errorf("calls = %+v", a.calls)
	}
}

func TestToGeminiContents_TextSignatureRidesTheTextPart(t *testing.T) {
	msgs := []llm.Message{{
		Role:             llm.RoleAssistant,
		Content:          "answer",
		ContentSignature: sigB64,
		Reasoning:        []llm.ReasoningBlock{{Text: "hm", Signature: "AQ=="}},
		ToolCalls:        []llm.ToolCall{{ID: "c", Name: "f", Arguments: `{}`, Signature: "Ag=="}},
	}}
	contents, _ := toGeminiContents(msgs)
	parts := contents[0].Parts
	if len(parts) != 3 || !parts[0].Thought || parts[1].Text != "answer" || parts[2].FunctionCall == nil {
		t.Fatalf("order is thought, text, call: %+v", parts)
	}
	if string(parts[1].ThoughtSignature) != "\x01\x02\xff" {
		t.Errorf("text signature = %v", parts[1].ThoughtSignature)
	}
	if string(parts[0].ThoughtSignature) != "\x01" || string(parts[2].ThoughtSignature) != "\x02" {
		t.Error("the other parts keep their own signatures")
	}
}

func TestToGeminiContents_TextSignatureWithNoTextOrUndecodable(t *testing.T) {
	contents, _ := toGeminiContents([]llm.Message{{Role: llm.RoleAssistant, ContentSignature: sigB64}})
	if len(contents[0].Parts) != 0 {
		t.Errorf("a signature with no text sends no part: %+v", contents[0].Parts)
	}
	contents, _ = toGeminiContents([]llm.Message{{Role: llm.RoleAssistant, Content: "x", ContentSignature: "not base64!!"}})
	if len(contents[0].Parts) != 1 || contents[0].Parts[0].ThoughtSignature != nil {
		t.Errorf("an undecodable signature is none: %+v", contents[0].Parts)
	}
}

// A reply whose text is split across chunks and signed on a last, empty one is
// carried to the terminal event, and the next request sends it back on the one
// text part and nowhere else.
func TestStream_TextSignatureRoundTrip(t *testing.T) {
	var second string
	n := 0
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n++
		w.Header().Set("Content-Type", "text/event-stream")
		if n == 2 {
			raw, _ := io.ReadAll(r.Body)
			second = string(raw)
			fmt.Fprint(w, minimalChunk)
			return
		}
		for _, c := range []string{
			partsChunk(`{"text":"Hello "}`),
			partsChunk(`{"text":"there"}`),
			partsChunk(`{"text":"","thoughtSignature":"` + sigB64 + `"}`),
		} {
			fmt.Fprint(w, "data: "+c+"\n\n")
		}
	}))
	defer srv.Close()
	g := newTestProvider(t, srv.URL)

	ch, err := g.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatal(err)
	}
	var text string
	var final llm.StreamEvent
	for ev := range ch {
		if ev.Err != nil {
			t.Fatal(ev.Err)
		}
		text += ev.Token
		if ev.Done {
			final = ev
		}
	}
	if text != "Hello there" || final.ContentSignature != sigB64 {
		t.Fatalf("text %q, signature %q", text, final.ContentSignature)
	}

	msgs := []llm.Message{
		{Role: llm.RoleUser, Content: "hi"},
		{Role: llm.RoleAssistant, Content: text, ContentSignature: final.ContentSignature},
		{Role: llm.RoleUser, Content: "again"},
	}
	ch, err = g.StreamCompletion(context.Background(), msgs, llm.CompletionOpts{})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := llmtest.Drain(t, ch); err != nil {
		t.Fatal(err)
	}
	t.Logf("second request: %s", second)
	want := `{"text":"Hello there","thoughtSignature":"` + sigB64 + `"}`
	if !strings.Contains(second, want) {
		t.Errorf("the model text part lacks its signature:\n%s", second)
	}
	if strings.Count(second, "thoughtSignature") != 1 {
		t.Errorf("the signature rides one part only:\n%s", second)
	}
}

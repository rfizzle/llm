package gemini

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"net/http"
	"reflect"
	"strings"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/attachment"
	"github.com/rfizzle/llm/effort"
	"github.com/rfizzle/llm/internal/llmtest"
)

// sent is one request as the origin saw it.
type sent struct {
	path     string
	rawQuery string
	url      string
	header   http.Header
	body     map[string]any
}

// minimalChunk is the shortest reply that ends a turn cleanly.
const minimalChunk = `data: {"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}` + "\n\n"

// captureRequest runs one turn against an origin that answers with a single
// short reply and returns what the origin was sent.
func captureRequest(t *testing.T, p func(baseURL string) *Provider, msgs []llm.Message, opts llm.CompletionOpts) sent {
	t.Helper()
	var got sent
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		got = sent{path: r.URL.Path, rawQuery: r.URL.RawQuery, url: r.URL.String(), header: r.Header.Clone()}
		if err := json.Unmarshal(raw, &got.body); err != nil {
			t.Errorf("the request body is not JSON: %v\n%s", err, raw)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, minimalChunk)
	}))
	defer srv.Close()

	events, err := p(srv.URL).StreamCompletion(context.Background(), msgs, opts)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := llmtest.Drain(t, events); err != nil {
		t.Fatalf("the stream failed: %v", err)
	}
	return got
}

// b64 is bytes as the API reads them: standard base64, padded.
func b64(b []byte) string { return base64.StdEncoding.EncodeToString(b) }

func dump(v any) string {
	raw, _ := json.MarshalIndent(v, "", "  ")
	return string(raw)
}

// A request that uses every feature goes out in the shape the API documents:
// the head and the settings where they belong, the attachments as inline
// data, thinking and signatures replayed on the parts they arrived on, and
// parallel results in one function turn.
func TestRequest_EveryFeatureOnTheWire(t *testing.T) {
	pdf := attachment.Attachment{Kind: attachment.Document, Name: "spec.pdf", MediaType: "application/pdf", Data: []byte("%PDF")}
	logo := attachment.Attachment{Kind: attachment.Image, Name: "logo.png", MediaType: "image/png", Data: []byte{1, 2, 3}}
	// Bytes whose base64 holds the characters the URL-safe alphabet spells
	// differently, so a change of alphabet shows.
	sigThought := []byte{0xfb, 0xef, 0xff}
	sigOne := []byte{0xff, 0xfe, 0xfd, 0xfc}
	sigTwo := []byte{0x3e, 0x3f}
	temperature := 0.7

	msgs := []llm.Message{
		{Role: llm.RoleSystem, Content: "be helpful"},
		{Role: llm.RoleUser, Content: "check them", Attachments: []attachment.Attachment{llmtest.PNG, pdf, llmtest.MP3, llmtest.OGG}},
		{
			Role:      llm.RoleAssistant,
			Content:   "reading them",
			Reasoning: []llm.ReasoningBlock{{Text: "weighing it", Signature: encodeSignature(sigThought)}},
			ToolCalls: []llm.ToolCall{
				{ID: "t1", Name: "read_file", Arguments: `{"path":"a"}`, Signature: encodeSignature(sigOne)},
				{ID: "t2", Name: "read_file", Arguments: `{"path":"b","lines":[1,2]}`, Signature: encodeSignature(sigTwo)},
			},
		},
		{Role: llm.RoleTool, ToolCallID: "t1", Content: "error: no such file"},
		{Role: llm.RoleTool, ToolCallID: "t2", Content: "b is a picture", Attachments: []attachment.Attachment{logo}},
	}
	opts := llm.CompletionOpts{
		Model:       "gemini-3.7-flash",
		Effort:      effort.Medium,
		Temperature: &temperature,
		MaxTokens:   2048,
		Tools: []llm.Tool{
			{Name: "read_file", Description: "Read a file", Parameters: json.RawMessage(`{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}`)},
			{Name: "move", Description: "Move it", Parameters: json.RawMessage(`{"properties":{"where":{"$ref":"#/$defs/point"}},"$defs":{"point":{"type":"object"}}}`)},
		},
		ToolChoice: "required",
	}

	got := captureRequest(t, func(base string) *Provider { return newTestProvider(t, base) }, msgs, opts)

	want := wantJSON(t, `{
		"systemInstruction": {"role": "user", "parts": [{"text": "be helpful"}]},
		"contents": [
			{"role": "user", "parts": [
				{"text": `+quote(llmtest.PNG.Label())+`},
				{"inlineData": {"mimeType": "image/png", "data": `+quote(b64(llmtest.PNG.Data))+`}},
				{"text": `+quote(pdf.Label())+`},
				{"inlineData": {"mimeType": "application/pdf", "data": `+quote(b64(pdf.Data))+`}},
				{"text": `+quote(llmtest.MP3.Label())+`},
				{"inlineData": {"mimeType": "audio/mp3", "data": `+quote(b64(llmtest.MP3.Data))+`}},
				{"text": `+quote(llmtest.OGG.Label())+`},
				{"inlineData": {"mimeType": "audio/ogg", "data": `+quote(b64(llmtest.OGG.Data))+`}},
				{"text": "check them"}
			]},
			{"role": "model", "parts": [
				{"text": "weighing it", "thought": true, "thoughtSignature": `+quote(b64(sigThought))+`},
				{"text": "reading them"},
				{"functionCall": {"name": "read_file", "args": {"path": "a"}}, "thoughtSignature": `+quote(b64(sigOne))+`},
				{"functionCall": {"name": "read_file", "args": {"path": "b", "lines": [1, 2]}}, "thoughtSignature": `+quote(b64(sigTwo))+`}
			]},
			{"role": "function", "parts": [
				{"functionResponse": {"name": "read_file", "response": {"result": "error: no such file"}}},
				{"functionResponse": {"name": "read_file", "response": {"result": "b is a picture"},
					"parts": [{"inlineData": {"mimeType": "image/png", "data": `+quote(b64(logo.Data))+`}}]}}
			]}
		],
		"tools": [{"functionDeclarations": [
			{"name": "read_file", "description": "Read a file", "parametersJsonSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
			{"name": "move", "description": "Move it", "parametersJsonSchema": {"properties": {"where": {"$ref": "#/$defs/point"}}, "$defs": {"point": {"type": "object"}}}}
		]}],
		"toolConfig": {"functionCallingConfig": {"mode": "ANY"}},
		"generationConfig": {
			"temperature": 0.7,
			"maxOutputTokens": 2048,
			"thinkingConfig": {"thinkingLevel": "MEDIUM"}
		}
	}`)
	if !reflect.DeepEqual(got.body, want) {
		t.Errorf("the request is not what the API documents:\n got %s\nwant %s", dump(got.body), dump(want))
	}
	if got.path != "/v1beta/models/gemini-3.7-flash:streamGenerateContent" || got.rawQuery != "alt=sse" {
		t.Errorf("the request went to %q ? %q", got.path, got.rawQuery)
	}
}

// Where the key travels: the header the API reads, and no URL. A key in a URL
// ends up in every error that quotes the URL and in every proxy's log.
func TestRequest_HeadersAndTheKey(t *testing.T) {
	got := captureRequest(t, func(base string) *Provider { return newTestProvider(t, base) },
		[]llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})

	if v := got.header.Get("X-Goog-Api-Key"); v != "test-key" {
		t.Errorf("x-goog-api-key = %q, want the key", v)
	}
	if v := got.header.Get("Content-Type"); v != "application/json" {
		t.Errorf("Content-Type = %q", v)
	}
	if v := got.header.Get("Authorization"); v != "" {
		t.Errorf("the key belongs in x-goog-api-key, got Authorization %q", v)
	}
	// The vendor's SDK announced itself under its own name. This backend is not
	// that SDK and does not claim to be.
	for _, name := range []string{"X-Goog-Api-Client", "X-Server-Timeout"} {
		if v := got.header.Get(name); v != "" {
			t.Errorf("%s = %q, want none", name, v)
		}
	}
	if v := got.header.Get("User-Agent"); strings.Contains(v, "genai") {
		t.Errorf("User-Agent = %q", v)
	}
	if strings.Contains(got.url, "test-key") || strings.Contains(strings.ToLower(got.rawQuery), "key=") {
		t.Errorf("the key is in the URL: %s", got.url)
	}
}

// A schema replaces the tools on the request, and rides generationConfig
// whole beside the mime type that makes the API read it.
func TestRequest_SchemaReplacesTools(t *testing.T) {
	got := captureRequest(t, func(base string) *Provider { return newTestProvider(t, base) },
		[]llm.Message{{Role: llm.RoleUser, Content: "decide"}}, llm.CompletionOpts{
			Model:      "gemini-3-pro",
			Tools:      []llm.Tool{{Name: "decide", Parameters: json.RawMessage(`{"type":"object"}`)}},
			ToolChoice: llm.ToolChoiceAuto,
			ResponseSchema: &llm.ResponseSchema{
				Name:   "verdict",
				Schema: json.RawMessage(`{"type":"object","properties":{"decision":{"type":"string"}},"required":["decision"],"additionalProperties":false}`),
			},
		})

	want := wantJSON(t, `{
		"contents": [{"role": "user", "parts": [{"text": "decide"}]}],
		"generationConfig": {
			"responseMimeType": "application/json",
			"responseJsonSchema": {"type": "object", "properties": {"decision": {"type": "string"}}, "required": ["decision"], "additionalProperties": false}
		}
	}`)
	if !reflect.DeepEqual(got.body, want) {
		t.Errorf("the request is not what the API documents:\n got %s\nwant %s", dump(got.body), dump(want))
	}
}

// Gemini 2.5 takes a token budget, not a named level.
func TestRequest_ThinkingBudgetOnGemini2(t *testing.T) {
	got := captureRequest(t, func(base string) *Provider { return newTestProvider(t, base) },
		[]llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{Effort: effort.Medium})

	want := map[string]any{"thinkingConfig": map[string]any{"thinkingBudget": float64(12288)}}
	if gc := got.body["generationConfig"]; !reflect.DeepEqual(gc, any(want)) {
		t.Errorf("generationConfig = %s", dump(gc))
	}
}

// The model is named in the path, under the prefix the API addresses
// resources by, and a name that already carries one keeps it.
func TestRequest_ModelPrefix(t *testing.T) {
	for _, tc := range []struct{ model, wantPath string }{
		{"gemini-2.5-pro", "/v1beta/models/gemini-2.5-pro:streamGenerateContent"},
		{"models/gemini-2.5-pro", "/v1beta/models/gemini-2.5-pro:streamGenerateContent"},
		{"tunedModels/mine", "/v1beta/tunedModels/mine:streamGenerateContent"},
	} {
		t.Run(tc.model, func(t *testing.T) {
			got := captureRequest(t, func(base string) *Provider { return newTestProvider(t, base) },
				[]llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{Model: tc.model})
			if got.path != tc.wantPath {
				t.Errorf("path = %q, want %q", got.path, tc.wantPath)
			}
		})
	}
}

// Bytes are carried as standard, padded base64, in an attachment and in a
// signature alike: the API reads that alphabet and no other.
func TestRequest_BytesAreStdBase64(t *testing.T) {
	data := []byte{0xfb, 0xff, 0xfe, 0x01}
	sig := []byte{0xfb, 0xef, 0xbe}
	got := captureRequest(t, func(base string) *Provider { return newTestProvider(t, base) }, []llm.Message{
		{Role: llm.RoleUser, Content: "see", Attachments: []attachment.Attachment{
			{Kind: attachment.Image, Name: "x.png", MediaType: "image/png", Data: data},
		}},
		{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "c", Name: "f", Arguments: `{}`, Signature: encodeSignature(sig)}}},
	}, llm.CompletionOpts{})

	raw, _ := json.Marshal(got.body)
	for _, want := range []string{b64(data), b64(sig)} {
		if !strings.ContainsAny(want, "+/") {
			t.Fatalf("the fixture %q should hold a character the URL-safe alphabet spells differently", want)
		}
		if !strings.Contains(string(raw), want) {
			t.Errorf("the request does not carry %q:\n%s", want, raw)
		}
	}
}

// A user message with nothing in it goes out as one part with no text in it.
// That is how the request has always been written; whether the API prefers
// {"text":""} is not known, so the bytes are kept.
func TestRequest_EmptyUserTextGoesAsEmptyPart(t *testing.T) {
	got := captureRequest(t, func(base string) *Provider { return newTestProvider(t, base) },
		[]llm.Message{{Role: llm.RoleUser}}, llm.CompletionOpts{})

	want := []any{map[string]any{"role": "user", "parts": []any{map[string]any{}}}}
	if !reflect.DeepEqual(got.body["contents"], any(want)) {
		t.Errorf("contents = %s", dump(got.body["contents"]))
	}
}

// What a replayed function call carries as its arguments: the object the model
// wrote, as written, and an empty one for anything that is not an object, so a
// history the caller built by hand cannot make the request fail to be written.
func TestRequest_FunctionCallArgs(t *testing.T) {
	got := captureRequest(t, func(base string) *Provider { return newTestProvider(t, base) }, []llm.Message{
		{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{
			{ID: "a", Name: "obj", Arguments: `{"n":1,"s":"x"}`},
			{ID: "b", Name: "empty", Arguments: ``},
			{ID: "c", Name: "broken", Arguments: `not json`},
			{ID: "d", Name: "array", Arguments: `[1]`},
			{ID: "e", Name: "null", Arguments: `null`},
			{ID: "f", Name: "scalar", Arguments: `7`},
			{ID: "g", Name: "cut", Arguments: `{"a":`},
			{ID: "h", Name: "big", Arguments: `{"n":9007199254740993}`},
		}},
	}, llm.CompletionOpts{})

	contents, _ := got.body["contents"].([]any)
	parts, _ := contents[0].(map[string]any)["parts"].([]any)
	var args []any
	for _, p := range parts {
		fc, _ := p.(map[string]any)["functionCall"].(map[string]any)
		args = append(args, fc["args"])
	}
	empty := map[string]any{}
	want := []any{map[string]any{"n": float64(1), "s": "x"}, empty, empty, empty, empty, empty, empty, map[string]any{"n": float64(9007199254740993)}}
	if !reflect.DeepEqual(args, want) {
		t.Errorf("args = %v, want %v", args, want)
	}
}

// The model goes into a URL path, so a name that is not one is refused as a
// failed turn and nothing is sent.
func TestRequest_AModelThatIsNotANameIsRefused(t *testing.T) {
	for _, model := range []string{"gemini?alt=json", "gemini&x=1", "../other", "a..b", "a#b", "a b", "a\nb", "gemini:generate"} {
		t.Run(model, func(t *testing.T) {
			var hits int
			srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				hits++
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, minimalChunk)
			}))
			defer srv.Close()
			events, err := newTestProvider(t, srv.URL).StreamCompletion(context.Background(),
				[]llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{Model: model})
			if err != nil {
				t.Fatal(err)
			}
			if _, _, _, streamErr := llmtest.Drain(t, events); streamErr == nil {
				t.Error("a model that is not a name should fail the turn")
			}
			if hits != 0 {
				t.Errorf("the origin was asked %d times", hits)
			}
		})
	}
}

package gemini

import (
	"encoding/json"
	"reflect"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/internal/llmtest"
)

// A tool whose arguments are an array of objects has to arrive at the model
// as that array on every dialect. A converter that rebuilds a schema from the
// fields its own struct happens to have describes the array as a free-form
// value, and the model sends whatever it guessed — which the tool then
// refuses, one round later, for the whole call.
func TestToolSchema_NestedArraySurvivesEveryDialect(t *testing.T) {
	raw := llmtest.NestedArraySchema
	var want map[string]any
	if err := json.Unmarshal([]byte(raw), &want); err != nil {
		t.Fatal(err)
	}
	tools := []llm.Tool{{Name: "edit_file", Parameters: json.RawMessage(raw)}}

	got := captureRequest(t, func(base string) *Provider { return newTestProvider(t, base) },
		[]llm.Message{{Role: llm.RoleUser, Content: "edit"}}, llm.CompletionOpts{Tools: tools})

	toolsOnTheWire, _ := got.body["tools"].([]any)
	if len(toolsOnTheWire) != 1 {
		t.Fatalf("tools = %v", got.body["tools"])
	}
	decls, _ := toolsOnTheWire[0].(map[string]any)["functionDeclarations"].([]any)
	if len(decls) != 1 {
		t.Fatalf("declarations = %v", decls)
	}
	schema := decls[0].(map[string]any)["parametersJsonSchema"]
	if !reflect.DeepEqual(schema, any(want)) {
		t.Errorf("gemini must send the schema as written:\n got %v\nwant %v", schema, want)
	}
}

package pricing

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// runGenerator runs scripts/model-data.py on a table and an old snapshot,
// both written to a temporary directory, and returns the merged snapshot and
// what it said on stderr. Nothing touches the network or the real snapshot.
func runGenerator(t *testing.T, oldSnap, table map[string]any) (map[string]map[string]any, string, error) {
	t.Helper()
	py, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 is not installed")
	}
	dir := t.TempDir()
	write := func(name string, v any) string {
		b, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, b, 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}
	oldPath, tablePath := write("old.json", oldSnap), write("table.json", table)
	var stdout, stderr bytes.Buffer
	cmd := exec.Command(py, "-I", filepath.Join("..", "scripts", "model-data.py"), "--old", oldPath, tablePath)
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	runErr := cmd.Run()
	var out map[string]map[string]any
	if runErr == nil {
		if err := json.Unmarshal(stdout.Bytes(), &out); err != nil {
			t.Fatalf("generator wrote no snapshot: %v\n%s", err, stderr.String())
		}
	}
	return out, stderr.String(), runErr
}

func chat(fields map[string]any) map[string]any {
	e := map[string]any{"mode": "chat", "litellm_provider": "openai"}
	for k, v := range fields {
		e[k] = v
	}
	return e
}

func TestModelData_MergesIntoTheOldSnapshot(t *testing.T) {
	old := map[string]any{
		"replaced": map[string]any{"input_cost_per_token": 1.0, "max_input_tokens": 100},
		"gone":     map[string]any{"input_cost_per_token": 3.0},
		"sticky":   map[string]any{"input_cost_per_token": 1.0, "supports_max_reasoning_effort": true, "supports_reasoning": true},
	}
	table := map[string]any{
		"replaced": chat(map[string]any{"input_cost_per_token": 2.0,
			"input_cost_per_token_above_200k_tokens": 4.0, "input_cost_per_token_priority": 9.0}),
		"sticky": chat(map[string]any{"input_cost_per_token": 1.0, "supports_reasoning": false}),
		"fresh":  chat(map[string]any{"input_cost_per_token": 5.0}),
		"skip":   map[string]any{"mode": "embedding", "litellm_provider": "openai", "input_cost_per_token": 1.0},
	}
	got, stderr, err := runGenerator(t, old, table)
	if err != nil {
		t.Fatalf("generator failed: %v\n%s", err, stderr)
	}

	r := got["replaced"]
	if r["input_cost_per_token"] != 2.0 {
		t.Errorf("the upstream price must replace the old one: %v", r)
	}
	if _, ok := r["max_input_tokens"]; ok {
		t.Errorf("a replaced entry is the new one whole: %v", r)
	}
	if r["input_cost_per_token_above_200k_tokens"] != 4.0 {
		t.Errorf("the tier key was not carried: %v", r)
	}
	if _, ok := r["input_cost_per_token_priority"]; ok {
		t.Errorf("a service-tier key was carried: %v", r)
	}
	if g := got["gone"]; g["input_cost_per_token"] != 3.0 {
		t.Errorf("an entry absent upstream must be kept unchanged: %v", g)
	}
	s := got["sticky"]
	if s["supports_max_reasoning_effort"] != true {
		t.Errorf("a capability the new entry omits must be kept: %v", s)
	}
	if s["supports_reasoning"] != false {
		t.Errorf("a flag the new entry sets to false must be honoured: %v", s)
	}
	if _, ok := got["fresh"]; !ok {
		t.Error("a new model was not added")
	}
	if _, ok := got["skip"]; ok {
		t.Error("a non-chat model was added")
	}
	for _, want := range []string{"1 entries added, 2 replaced, 1 kept", "kept: gone", "kept supports_max_reasoning_effort on sticky"} {
		if !strings.Contains(stderr, want) {
			t.Errorf("summary lacks %q:\n%s", want, stderr)
		}
	}
}

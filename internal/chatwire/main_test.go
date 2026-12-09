package chatwire

import (
	"testing"

	"github.com/rfizzle/llm/internal/llmtest"
)

// TestMain sets the app the way the client does, because the tests here were
// written against the acme- keys.
func TestMain(m *testing.M) { llmtest.Main(m) }

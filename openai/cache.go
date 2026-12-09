package openai

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/internal/cachemarks"
)

// chatPromptCacheKey hashes the system messages and tool definitions that
// remain fixed while a conversation grows. It is a routing hint rather than a
// cache lookup key, so the actual prompt still decides whether it is reused.
func chatPromptCacheKey(model string, messages, tools json.RawMessage) string {
	h := sha256.New()
	_, _ = h.Write([]byte(model))
	_, _ = h.Write([]byte{0})
	var rawMessages []json.RawMessage
	if json.Unmarshal(messages, &rawMessages) == nil {
		for _, message := range rawMessages {
			if cachemarks.MessageRole(message) != string(llm.RoleSystem) {
				continue
			}
			_, _ = h.Write(message)
			_, _ = h.Write([]byte{0})
		}
	}
	_, _ = h.Write(tools)
	return llm.CurrentApp().Name + "-" + fmt.Sprintf("%x", h.Sum(nil))
}

// ResponsesExplicitCache is deliberately narrower than the generic GPT-5
// family. These request fields are a GPT-5.6 Responses feature and forwarding
// them to an older model turns an optimization into a rejected request.
// The Responses package asks it of the same models.
func ResponsesExplicitCache(model string) bool {
	model = strings.ToLower(strings.TrimSpace(model))
	if i := strings.LastIndex(model, "/"); i >= 0 {
		model = model[i+1:]
	}
	return strings.HasPrefix(model, "gpt-5.6")
}

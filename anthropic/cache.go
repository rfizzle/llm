package anthropic

import (
	"github.com/rfizzle/llm/cache"
	"github.com/rfizzle/llm/internal/cachemarks"
)

// markAnthropicCache places the plan's markers on a Messages API request, all
// of them at the session's lifetime (cache.DefaultTTL).
func markAnthropicCache(req *messagesRequest, ttl cache.TTL) {
	ttl = cache.TTLOrDefault(string(ttl))
	marks := cachemarks.Plan(len(req.System) > 0, len(req.Messages))
	if marks.Head {
		req.System[len(req.System)-1].CacheControl = cacheControlFor(ttl)
	}
	for _, i := range marks.Messages {
		markLastBlock(req.Messages[i].Content, ttl)
	}
}

// cacheControlFor is one marker at a chosen lifetime.
func cacheControlFor(ttl cache.TTL) *cacheControl {
	return &cacheControl{Type: "ephemeral", TTL: string(ttl)}
}

// markLastBlock marks the last block of a message that can carry a marker,
// and reports whether it found one.
//
// It searches from the end rather than taking the final block outright
// because not every block type has the field — a turn that is nothing but
// reasoning ends on a block the API will not accept a marker on, and a marker
// placed there would be a request rejected for the sake of a saving. Marking
// an earlier block of the same message is worth doing anyway: the prefix it
// caches is shorter by the tail of one message and still covers everything
// before it.
func markLastBlock(blocks []contentBlock, ttl cache.TTL) bool {
	for i := len(blocks) - 1; i >= 0; i-- {
		if blocks[i].setCacheControl(cacheControlFor(ttl)) {
			return true
		}
	}
	return false
}

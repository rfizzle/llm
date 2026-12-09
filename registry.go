package llm

import (
	"fmt"
	"net/http"
	"strings"
)

type ResolveOpts struct {
	APIKey  string
	Model   string
	BaseURL string
	Name    string
	// HTTPClient replaces the network transport for a caller that owns an
	// endpoint boundary, such as an embedded gateway or an in-memory fixture.
	HTTPClient *http.Client
	// TokenSource is the ChatGPT plan route's bearer, and nil everywhere
	// else. Only the `chatgpt` factory reads it; every dialect that takes a
	// key ignores it, so a key route can never be handed the plan's token.
	TokenSource TokenSource

	ConfigAPIKey  string
	ConfigBaseURL string
	ConfigName    string
	// CacheTTL is the configured lifetime of the request's fixed head, as
	// the file spells it. A dialect that caches on its own ignores it; one
	// that has to be told reads it through cache.TTLOrDefault, so an empty or
	// unreadable value is the default rather than a refusal (llm/cache).
	CacheTTL string
	// StreamIdleSeconds is how long a turn's stream may go without an event
	// before the turn fails, as the file spells it: zero for unset, and any
	// negative to remove the deadline (internal/idle).
	StreamIdleSeconds int
	// DropThoughtSignatures makes the Gemini backend neither keep nor send
	// the thought signatures the API attaches to a reply, for a gateway in
	// front of it that mishandles them. It is off by default. Only the
	// `gemini` factory reads it; every other dialect ignores it. The one
	// signature still sent is the documented placeholder on a function call
	// the API would refuse without one.
	DropThoughtSignatures bool
}

type ProviderDefaults struct {
	Model   string
	BaseURL string
	// CheapModel is the small, fast model this provider's bounded calls run
	// on: the permission classifier, the session summary and the title it
	// shares. They are judgements over evidence the session has already
	// assembled, and the classifier alone fires on every gated call, so
	// running them on whatever the session picked is the harness's largest
	// avoidable cost. Empty means the provider has no small model anyone can
	// name ahead of time — a local endpoint serves whatever was loaded — and
	// those calls fall back to the session model.
	CheapModel string
}

type Factory func(ResolveOpts) (Provider, error)

var registry = map[string]Factory{}
var defaults = map[string]ProviderDefaults{}

// builtin holds the names the backends register as the process starts, each
// from its own package's init. A profile is read from the person's files
// later, and its name must not take one of these over.
var builtin = map[string]bool{}

// Register makes a provider resolvable by name, replacing any earlier one of
// that name. It panics on a built-in's name: that is a programming error,
// where a profile carrying one is refused at load (IsBuiltin).
func Register(name string, f Factory) {
	if builtin[normalizeName(name)] {
		panic(fmt.Sprintf("provider: %q is a built-in provider and cannot be replaced", name))
	}
	registry[name] = f
}

// RegisterBuiltin registers a provider that ships with the library, once. A
// backend package calls it from its init, the way a database/sql driver
// registers itself, so the built-ins are the backends the app imported.
// See docs/architecture.md#backends-resolved-by-name.
func RegisterBuiltin(name string, f Factory) {
	if builtin[name] {
		panic(fmt.Sprintf("provider: built-in %q registered twice", name))
	}
	builtin[name] = true
	registry[name] = f
}

// IsBuiltin reports whether name is a provider that ships with the library, as
// opposed to one a profile or a test registered.
func IsBuiltin(name string) bool {
	return builtin[normalizeName(name)]
}

func RegisterDefaults(name string, d ProviderDefaults) {
	defaults[name] = d
}

func Defaults(name string) ProviderDefaults {
	return defaults[normalizeName(name)]
}

func normalizeName(name string) string {
	return strings.ReplaceAll(name, "_", "-")
}

func Resolve(name string, opts ...ResolveOpts) (Provider, error) {
	f, ok := registry[normalizeName(name)]
	if !ok {
		return nil, fmt.Errorf("unknown provider: %q", name)
	}
	var o ResolveOpts
	if len(opts) > 0 {
		o = opts[0]
	}
	return f(o)
}

func Available() []string {
	names := make([]string, 0, len(registry))
	for name := range registry {
		names = append(names, name)
	}
	return names
}

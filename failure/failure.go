package failure

// The provider failure taxonomy.
//
// Every dialect used to map its own 401 and its own 429 and hand everything
// else to the transcript as a Go error string, so one failure read four
// different ways and most failures read as a stack trace. One classifier now
// stands between every dialect and the rest of the app. It names what went wrong
// from a closed vocabulary, keeps the provider's own words for the detail
// body rather than promoting them to the headline, and carries what a
// recovery key needs to be offered honestly: which key was sent, and how long
// the provider asked us to wait.
//
// The classes are this package's; the keys are the app's. Nothing here
// knows what a keystroke does, and nothing here decides whether a failure
// is worth a row or a card.

import (
	"context"
	"errors"
	"net"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/rfizzle/llm/internal/idle"
)

// Class is what went wrong, from a closed vocabulary. The value
// is the word the interface says, so a class the UI has no case for still
// reads as itself rather than as a number.
type Class string

const (
	// ClassAuth — the key was rejected: 401, 403, an invalid-key message.
	ClassAuth Class = "unauthorized"
	// ClassRateLimit — too many requests for now; the same request later works.
	ClassRateLimit Class = "rate limited"
	// ClassQuota — the account is out of credit or over its cap; waiting
	// does not help, which is why it is not a rate limit.
	ClassQuota Class = "quota exhausted"
	// ClassOverloaded — the provider is failing on its own side: 5xx, 529.
	ClassOverloaded Class = "overloaded"
	// ClassContextLength — the request did not fit the model's window.
	ClassContextLength Class = "context too long"
	// ClassModelNotFound — the provider has no model under the id that was
	// sent. It is separated from the 404 it arrives as because it is the one
	// refusal a session can fix without leaving the session, and because
	// retrying is the one thing that cannot work: the id will be the same
	// id next time.
	ClassModelNotFound Class = "no such model"
	// ClassNetwork — the request never reached the provider, or the
	// connection died on the way back.
	ClassNetwork Class = "network"
	// ClassMalformed — a response arrived that was not the shape promised.
	ClassMalformed Class = "malformed response"
	// ClassCancelled — the context was cancelled; usually you pressed Esc.
	ClassCancelled Class = "cancelled"
	// ClassUnclassified — a failure this table has no case for. It is a real
	// class, not an error path: the row still renders on the grid and the
	// provider's own message goes in the detail body.
	ClassUnclassified Class = "unclassified"
	// ClassUsageLimit — a ChatGPT plan's allowance, or the app's share of
	// it, is spent. It is not a rate limit: waiting a few seconds does not
	// help, the plan names no reset, and the remedy is the person's (their
	// usage settings, or a provider they pay for some other way).
	ClassUsageLimit Class = "usage limit"
	// ClassNotEligible — the plan route will not serve this account,
	// workspace or operation. Neither a retry nor another sign-in changes
	// the answer, so it is neither a stall nor a rejected credential.
	ClassNotEligible Class = "not eligible"
	// ClassUnsupported — the request asked the plan route for something it
	// does not serve: an input, a tool, a model. The same body is refused
	// the same way every time; the failure names the part (Param).
	ClassUnsupported Class = "unsupported"
	// ClassDeclined — the provider would not give this reply: a model's
	// refusal, a blocked prompt, a content filter. The same request is
	// declined the same way, and words that had streamed are not a reply to
	// continue; what changes the answer is the request.
	ClassDeclined Class = "declined"
)

// The sentinels errors.Is matches a Failure against, one per class. Callers
// that only need "was this the key" ask for ErrAuth rather than unpacking the
// Failure.
var (
	ErrAuth          = errors.New(string(ClassAuth))
	ErrRateLimited   = errors.New(string(ClassRateLimit))
	ErrQuota         = errors.New(string(ClassQuota))
	ErrOverloaded    = errors.New(string(ClassOverloaded))
	ErrContextLength = errors.New(string(ClassContextLength))
	ErrModelNotFound = errors.New(string(ClassModelNotFound))
	ErrNetwork       = errors.New(string(ClassNetwork))
	ErrMalformed     = errors.New(string(ClassMalformed))
	ErrCancelled     = errors.New(string(ClassCancelled))
	ErrUnclassified  = errors.New(string(ClassUnclassified))
	ErrUsageLimit    = errors.New(string(ClassUsageLimit))
	ErrNotEligible   = errors.New(string(ClassNotEligible))
	ErrUnsupported   = errors.New(string(ClassUnsupported))
	ErrDeclined      = errors.New(string(ClassDeclined))
)

var sentinels = map[Class]error{
	ClassAuth:          ErrAuth,
	ClassRateLimit:     ErrRateLimited,
	ClassQuota:         ErrQuota,
	ClassOverloaded:    ErrOverloaded,
	ClassContextLength: ErrContextLength,
	ClassModelNotFound: ErrModelNotFound,
	ClassNetwork:       ErrNetwork,
	ClassMalformed:     ErrMalformed,
	ClassCancelled:     ErrCancelled,
	ClassUnclassified:  ErrUnclassified,
	ClassUsageLimit:    ErrUsageLimit,
	ClassNotEligible:   ErrNotEligible,
	ClassUnsupported:   ErrUnsupported,
	ClassDeclined:      ErrDeclined,
}

// maxMessage bounds the provider's own words. The detail body is bounded on
// screen anyway; this keeps a provider that answers a 500 with an HTML error
// page out of the transcript's memory as well as off its rows.
const maxMessage = 400

// maxField bounds the code, the param and the request id the endpoint
// supplied, in bytes. Every real one is far shorter; an endpoint that sends
// more is sending something else.
const maxField = 256

// maxWait bounds a requested wait. A provider's number is its own to write,
// and a parse of an absurd one is centuries, which no schedule should sit
// out.
const maxWait = 24 * time.Hour

// Failure is one classified provider call. It is the error every dialect
// returns, so the surfaces downstream never see a raw provider error again.
type Failure struct {
	// Class is what went wrong.
	Class Class
	// Provider names the dialect that produced it — a built-in name, or a
	// gateway profile's own name, so a failure behind a gateway says which
	// gateway.
	Provider string
	// Status is the HTTP status where the transport reported one, 0 otherwise.
	Status int
	// Message is the provider's own words, bounded. It belongs in the detail
	// body: it is evidence, not the headline.
	Message string
	// KeyEnv names the variables the key was looked for in, for the auth
	// row's offer to replace it.
	KeyEnv string
	// KeyTail is the last four characters of the key that was sent — enough
	// to tell two keys apart, never enough to be one.
	KeyTail string
	// RetryAfter is the wait the provider asked for, when it named one.
	RetryAfter time.Duration
	// Code, Param and RequestID are the endpoint's own machine-readable
	// account of the refusal, where it gave one: the error code, the part
	// of the request it named, and the id it filed the request under. The
	// ChatGPT plan route asks for all three to be kept, because its codes
	// are what tell a spent allowance from a refused account and the
	// request id is what a report about the refusal needs.
	Code      string
	Param     string
	RequestID string

	err error
}

// Error renders the failure as a one-line Go error: the class, then the
// provider's own words where it had any. It never calls the wrapped error's
// own Error, so the string is composed from what was extracted rather than
// from what was wrapped.
func (f *Failure) Error() string {
	if f.Message == "" {
		return string(f.Class)
	}
	return string(f.Class) + ": " + f.Message
}

// Unwrap exposes the provider's error for callers that want the original.
func (f *Failure) Unwrap() error { return f.err }

// Is matches the class sentinel, so errors.Is(err, ErrAuth) works on any
// dialect's failure.
func (f *Failure) Is(target error) bool { return sentinels[f.Class] == target }

// Headline is the row's target field: the status where there was one,
// then the class. `401 unauthorized`, `overloaded`.
func (f *Failure) Headline() string {
	if f.Status > 0 {
		return strconv.Itoa(f.Status) + " " + string(f.Class)
	}
	return string(f.Class)
}

// Recoverable reports whether the failure is a stall the session can come
// back from — ⚠ in the row's glyph — rather than a call that is over. The
// distinction is the whole reason both glyphs exist: a rate limit
// resumes, a rejected key does not until you replace it.
func (f *Failure) Recoverable() bool {
	switch f.Class {
	case ClassRateLimit, ClassOverloaded, ClassNetwork:
		return true
	}
	return false
}

// Detail is the bounded detail body: the provider's own words, split on the
// lines it wrote them in and stripped of blank ones. An unclassified failure
// is the reason this exists — it is where the message that could not be
// named still gets said.
func (f *Failure) Detail() []string {
	var out []string
	for _, line := range strings.Split(f.Message, "\n") {
		if line = strings.TrimSpace(line); line != "" {
			out = append(out, line)
		}
	}
	// The part the endpoint refused is the one thing an unsupported request
	// can be fixed by, and the request id the one thing a report about it
	// needs; neither is in the message, so each gets a line of its own.
	if f.Param != "" {
		out = append(out, "param: "+f.Param)
	}
	if f.RequestID != "" {
		out = append(out, "request: "+f.RequestID)
	}
	return out
}

// As unwraps a classified provider failure, reporting whether the
// error was one. Every surface that renders an error from a provider call
// goes through it.
func As(err error) (*Failure, bool) {
	var f *Failure
	if errors.As(err, &f) {
		return f, true
	}
	return nil, false
}

// Redacted is what stands in a message for the key it quoted.
const Redacted = "[redacted]"

// classifier is one dialect's binding of the shared taxonomy: the provider
// name and the key it sends, which are the only things the classification
// needs that the error itself cannot say.
type classifier struct {
	name   string
	keyEnv string
	key    string
}

// NewClassifier returns the func every dialect wraps its errors in. keyEnv is
// the variables the key was looked for in, for the auth row's offer; key is
// the key that was actually sent, of which only the last four characters are
// ever kept.
func NewClassifier(name, keyEnv, key string) func(error) error {
	c := classifier{name: name, keyEnv: keyEnv, key: key}
	return c.classify
}

// redact replaces the key this classifier was built with, wherever the
// endpoint's text repeats it, because an error page may echo the request that
// carried it. Only that exact key is replaced: recognising a secret by its
// shape is the application's.
func (c classifier) redact(s string) string {
	if c.key == "" {
		return s
	}
	return strings.ReplaceAll(s, c.key, Redacted)
}

// classify names one error. A failure that is already classified passes
// through untouched, so a dialect that wraps another dialect (a gateway
// profile over the openai client) does not re-answer the question.
func (c classifier) classify(err error) error {
	if err == nil {
		return nil
	}
	if f, ok := As(err); ok {
		return f
	}
	status, message := errorShape(err)
	message = c.redact(message)
	f := &Failure{
		Provider: c.name,
		Status:   status,
		Message:  bound(message),
		KeyEnv:   c.keyEnv,
		KeyTail:  keyTail(c.key),
		err:      err,
	}
	var coded *APIError
	if errors.As(err, &coded) {
		f.Code = boundField(c.redact(coded.Code))
		f.Param = boundField(c.redact(coded.Param))
		f.RequestID = boundField(c.redact(coded.RequestID))
	}
	f.RetryAfter = retryAfter(message)
	// The wait the provider put on the response says it more exactly than
	// the prose of its message does, so it is preferred where it is there.
	if coded != nil && coded.RetryAfter > 0 {
		f.RetryAfter = coded.RetryAfter
	}
	f.RetryAfter = min(f.RetryAfter, maxWait)
	f.Class = classOf(err, status, f.Code, message, f.RetryAfter)
	record(f)
	return f
}

// record writes one failure to the diagnostic log. Every refusal is written
// from here and from nowhere else, because this is the only place a provider
// failure is named: a dialect that classified its own error would be logged
// twice, and one that did not would be missed entirely. A refusal that is
// then waited out is written down a second time by whatever puts the wait
// on, which is a different event — how long, and how many more — and not a
// second account of this one.
//
// A cancellation is left out. It is the reader pressing Esc, and a log whose
// commonest line is something the reader did on purpose is one they stop
// reading. Everything else is a request that failed, which is what somebody
// tailing this file came for.
func record(f *Failure) {
	if f.Class == ClassCancelled {
		return
	}
	// The message is the provider's own, already bounded, and already what
	// the recovery row on the screen shows — writing it down exposes nothing
	// the session did not.
	log().Error("provider request refused",
		"provider", f.Provider, "class", string(f.Class),
		"status", f.Status, "code", f.Code, "request_id", f.RequestID,
		"detail", f.Message)
}

// classOf is the mapping itself, and the only place it lives. A stream that
// went quiet comes first, ahead of the cancellation the deadline is enforced
// with (internal/idle); cancellation comes next because a cancelled request often
// surfaces as a transport error that would otherwise read as a network
// failure; a code the endpoint named is asked before the status, because the
// plan route's codes split one status into answers that need different
// remedies; the status is asked after that because a provider that answered
// at all is more authoritative than its prose; the prose is last, for the
// dialects that hand back nothing else. A 429 that names a wait is a rate
// limit whatever its wording, because quota means waiting will not help and
// the provider has said how long to wait; that is asked after the code, so
// the plan route's codes still decide first.
func classOf(err error, status int, code, message string, wait time.Duration) Class {
	if errors.Is(err, idle.ErrStreamIdle) {
		// The connection died on the way back, which is what the class
		// already says — and it is one of the three the retry schedule waits
		// out, so a gateway that stopped writing is asked again rather than
		// sat under.
		return ClassNetwork
	}
	if errors.Is(err, context.Canceled) {
		return ClassCancelled
	}
	// A reader that knows what it read says so, and is not second-guessed by
	// the words it quoted: a gateway's page that was not a stream is malformed
	// whatever the page says about trying again later.
	var coded *APIError
	if errors.As(err, &coded) && coded.Class != "" {
		return coded.Class
	}
	if class, ok := classFromCode(code); ok {
		return class
	}
	if status == 429 && wait > 0 {
		return ClassRateLimit
	}
	if status > 0 {
		if class, ok := classFromStatus(status, message); ok {
			return class
		}
	}
	if class, ok := classFromMessage(message); ok {
		return class
	}
	if IsNetworkError(err) {
		return ClassNetwork
	}
	return ClassUnclassified
}

// classFromStatus maps an HTTP status to a class, letting the message settle
// the two statuses that carry more than one meaning: a 429 is a rate limit
// unless the account is out of credit, and a 400 is nothing in particular
// unless it says the request did not fit.
func classFromStatus(status int, message string) (Class, bool) {
	switch status {
	case 401, 403:
		return ClassAuth, true
	case 402:
		return ClassQuota, true
	case 408:
		return ClassNetwork, true
	case 404:
		// A completions endpoint answers 404 for two things: an id it does
		// not serve, and a base URL that is not the endpoint. Only the
		// first says so in the body, and guessing the first from a bare 404
		// would send a reader after a model name when the address is wrong.
		if hasAny(message, modelPhrases) {
			return ClassModelNotFound, true
		}
		return "", false
	case 413:
		return ClassContextLength, true
	case 429:
		if hasAny(message, quotaPhrases) {
			return ClassQuota, true
		}
		return ClassRateLimit, true
	case 400, 422:
		if hasAny(message, contextPhrases) {
			return ClassContextLength, true
		}
		if hasAny(message, modelPhrases) {
			return ClassModelNotFound, true
		}
		if hasAny(message, quotaPhrases) {
			return ClassQuota, true
		}
		// Everything else a 400 can mean is a bug in the request, and there
		// is no honest name for it here — the message goes in the body and
		// the row says unclassified.
		return "", false
	case 500, 502, 503, 504, 529:
		return ClassOverloaded, true
	}
	return "", false
}

// classFromCode maps the ChatGPT plan route's error codes, which arrive on
// statuses the table below would misread: a 403 that is an ineligible
// account rather than a rejected key, where offering another key or another
// sign-in would loop; a 429 that is a spent allowance with no reset to wait
// for, where the retry schedule would sit out a limit that is not lifting.
// The same codes arrive mid-stream with no status at all, which is the other
// reason they are read here rather than through the status. The list is the
// docs' structured-errors table and nothing more.
func classFromCode(code string) (Class, bool) {
	switch code {
	case "subscription_sharing_usage_limit_exceeded":
		return ClassUsageLimit, true
	case "subscription_sharing_usage_unavailable", "subscription_sharing_user_unavailable":
		// Temporary on OpenAI's side, and the docs ask for bounded backoff,
		// which is what this class is waited out with.
		return ClassOverloaded, true
	case "subscription_sharing_user_not_eligible", "subscription_sharing_route_not_supported",
		"chatpass_v2_scope_not_authorized", "chatpass_v2_invalid_authorization_context":
		return ClassNotEligible, true
	case "subscription_sharing_unsupported_capability":
		return ClassUnsupported, true
	case "subscription_sharing_invalid_user":
		return ClassAuth, true
	}
	return "", false
}

// The phrase tables. They are matched against the provider's own message
// lowercased, and are the fallback for the dialects that report a status only
// in prose (Gemini) and for transport errors that carry no status at all.
var (
	// contextPhrases are the dialects' ways of saying the request did not fit
	// the model's window. Each is anchored on the request being too big and
	// never on the name of a field, because the two other things a 400 says
	// about `max_tokens` are the output ceiling being above the model's and
	// the field being the wrong one for that model, and neither of those
	// shrinks by compacting the conversation:
	//
	//	openai:     max_tokens is too large: 200000 ...
	//	openai:     Unsupported parameter: 'max_tokens' ... Use 'max_completion_tokens' instead.
	//	anthropic:  max_tokens: 200000 > 64000, which is the maximum allowed number of output tokens
	//
	// The second of those is a request the client itself makes: the
	// `openai-compatible` path sends the deprecated field on purpose for any
	// model the table does not call reasoning, so naming it a full window
	// offers "compact now", spends a summary request, and lands on the
	// identical 400.
	contextPhrases = []string{
		"context length", "context_length_exceeded", "maximum context",
		"too many tokens", "prompt is too long", "input is too long",
		"reduce the length", "exceeds the maximum",
	}
	// modelPhrases are the five dialects' ways of saying they have no model
	// under this id. Each is anchored on a word the vendor writes beside the
	// id — never a bare "not found", which is also what a wrong base URL's
	// own 404 page says.
	//
	//	openrouter: No endpoints found for anthropic/claude-sonnet-4-6
	//	openai:     The model `gpt-9` does not exist ... code model_not_found
	//	anthropic:  model: claude-x        (the whole message; the id follows)
	//	gemini:     models/gemini-x is not found for API version v1beta
	//	ollama:     model "llama3" not found, try pulling it first
	modelPhrases = []string{
		"no endpoints found", "model not found", "model_not_found",
		"not_found_error", "unknown model", "invalid model",
		"does not exist", "is not found for api version",
		"not found, try pulling", "model: ",
	}
	quotaPhrases = []string{
		"insufficient_quota", "quota", "billing", "credit balance",
		"payment required", "spending limit", "out of credits",
	}
	ratePhrases = []string{
		"rate limit", "rate_limit", "too many requests",
	}
	overloadPhrases = []string{
		"overloaded", "service unavailable", "temporarily unavailable",
		"server had an error", "internal server error", "at capacity",
		"try again later",
	}
	authPhrases = []string{
		"invalid api key", "incorrect api key", "invalid_api_key",
		"api key not valid", "unauthorized", "authentication",
		"permission denied", "api_key_invalid", "forbidden",
	}
	malformedPhrases = []string{
		"unexpected end of json", "invalid character", "cannot unmarshal",
		"invalid json", "unrecognized catalog shape", "unmarshal",
	}
	networkPhrases = []string{
		"connection refused", "no such host", "dial tcp", "i/o timeout",
		"deadline exceeded", "connection reset", "unexpected eof",
		"network is unreachable", "tls handshake", "eof",
	}
)

// classFromMessage reads the class out of the provider's prose. The order is
// the disambiguation: quota before rate limit because an out-of-credit 429
// says both, malformed before network because "unexpected EOF" is a dropped
// connection and "unexpected end of JSON input" is not, and the model before
// the key because OpenAI answers an id it does not serve with "does not
// exist or you do not have access to it", which is half an auth message.
func classFromMessage(message string) (Class, bool) {
	msg := strings.ToLower(message)
	// A status the dialect only wrote into its prose still outranks the
	// prose itself — Gemini reports `googleapi: Error 429: ...` and nothing
	// typed.
	if status := statusFromMessage(msg); status > 0 {
		if class, ok := classFromStatus(status, msg); ok {
			return class, true
		}
	}
	for _, table := range []struct {
		phrases []string
		class   Class
	}{
		{contextPhrases, ClassContextLength},
		{modelPhrases, ClassModelNotFound},
		{quotaPhrases, ClassQuota},
		{ratePhrases, ClassRateLimit},
		{overloadPhrases, ClassOverloaded},
		{authPhrases, ClassAuth},
		{malformedPhrases, ClassMalformed},
		{networkPhrases, ClassNetwork},
	} {
		if hasAny(msg, table.phrases) {
			return table.class, true
		}
	}
	return "", false
}

// statusPattern finds a three-digit HTTP status written into a message, in
// the shapes a client writes it: `Error 429:`, `status 503`, `HTTP 401`.
var statusPattern = regexp.MustCompile(`(?i)\b(?:error|status|status code|http)[: ]+(\d{3})\b`)

func statusFromMessage(message string) int {
	m := statusPattern.FindStringSubmatch(message)
	if m == nil {
		return 0
	}
	status, err := strconv.Atoi(m[1])
	if err != nil || status < 400 || status > 599 {
		return 0
	}
	return status
}

// retryPattern finds the wait a provider asked for, in the shapes they write
// it: `try again in 38s`, `retry after 20 seconds`, `Please retry in 1.5s`.
var retryPattern = regexp.MustCompile(`(?i)(?:try again|retry|wait)(?:\s+after|\s+in)?\s+([0-9]+(?:\.[0-9]+)?)\s*(ms|s|sec|secs|second|seconds|m|min|mins|minute|minutes)\b`)

// retryAfter reads the provider's own wait out of its message. Zero means it
// did not name one, which is different from "retry now".
func retryAfter(message string) time.Duration {
	m := retryPattern.FindStringSubmatch(message)
	if m == nil {
		return 0
	}
	value, err := strconv.ParseFloat(m[1], 64)
	if err != nil || value <= 0 {
		return 0
	}
	unit := time.Second
	switch strings.ToLower(m[2]) {
	case "ms":
		unit = time.Millisecond
	case "m", "min", "mins", "minute", "minutes":
		unit = time.Minute
	}
	// Clamped before the conversion: a number this large overflows the
	// duration and comes back negative.
	if value*float64(unit) >= float64(maxWait) {
		return maxWait
	}
	return time.Duration(value * float64(unit))
}

// errorShape pulls the status and the provider's own message out of an error:
// the refusal a dialect read off the wire, then the error's own words.
func errorShape(err error) (int, string) {
	var coded *APIError
	if errors.As(err, &coded) {
		return coded.Status, coded.Message
	}
	return 0, err.Error()
}

// APIError is a refusal as the endpoint wrote it: the status (zero
// for a failure that arrived on an open stream), the message, and the code,
// param, request id and requested wait the classifier keeps on the Failure.
type APIError struct {
	Status    int
	Message   string
	Code      string
	Param     string
	RequestID string
	// RetryAfter is the wait the endpoint asked for in its response headers
	// or its error details, zero where it named none. It is preferred to the wait read out of the
	// message's prose.
	RetryAfter time.Duration
	// Class is set by a reader that already knows what the failure is, where
	// the status and the message would mislead: the message of a reply that
	// was not a stream quotes a page whose words are not the endpoint's
	// verdict. Empty leaves the class to the status, code and message.
	Class Class
}

// Error is the endpoint's own message; the classified Failure says the rest.
func (e *APIError) Error() string { return e.Message }

// IsNetworkError is the last question asked of an error that named nothing:
// did it ever reach the provider. net.Error covers the timeouts and the
// dials; the phrase table above covers what a client wraps them in.
func IsNetworkError(err error) bool {
	var netErr net.Error
	if errors.As(err, &netErr) {
		return true
	}
	return errors.Is(err, context.DeadlineExceeded)
}

// hasAny reports whether the lowercased message contains any of the phrases.
func hasAny(message string, phrases []string) bool {
	msg := strings.ToLower(message)
	for _, p := range phrases {
		if strings.Contains(msg, p) {
			return true
		}
	}
	return false
}

// Record files a failure a backend named itself, the way classify files every
// other: err is what it wraps, the message is bounded, and the refusal is
// written to the diagnostic log once.
func (f *Failure) Record(err error) *Failure {
	f.err = err
	f.Message = bound(f.Message)
	record(f)
	return f
}

// keyTail is the last four characters of the key that was sent — enough to
// tell the key in the keychain from the one in the environment, never enough
// to be either. A key too short to have four is reported as what it has,
// because a two-character key is itself the finding.
func keyTail(key string) string {
	runes := []rune(strings.TrimSpace(key))
	if len(runes) == 0 {
		return ""
	}
	if len(runes) > 4 {
		runes = runes[len(runes)-4:]
	}
	return string(runes)
}

// bound trims a provider's message to something a transcript can hold.
func bound(message string) string {
	message = strings.TrimSpace(message)
	runes := []rune(message)
	if len(runes) <= maxMessage {
		return message
	}
	return string(runes[:maxMessage]) + "…"
}

// boundField trims a code, param or request id the endpoint supplied to
// maxField bytes, on a rune boundary, and marks the cut the way bound does.
func boundField(field string) string {
	if len(field) <= maxField {
		return field
	}
	cut := maxField
	for cut > 0 && !utf8.RuneStart(field[cut]) {
		cut--
	}
	return field[:cut] + "…"
}

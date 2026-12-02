package pricing

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	pricingURL   = "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
	cacheFile    = "model_prices.json"
	recheckAfter = 24 * time.Hour
	// failFile is written beside the cache when a download does not land.
	// A failure changes nothing else on disk — the cache is deliberately
	// left alone — so without this file the next process reads the same
	// missing-or-stale cache and pays the same timeout, and so does the one
	// after that. An unattended sprint is dozens of fresh processes.
	failFile = "model_prices.fail"
	// failTTL is how long that failure is remembered: short enough that a
	// transient outage costs an hour of staleness rather than a day, on a
	// table that is only refreshed daily anyway. the app's release check can use the
	// same window on its feed for the same reason.
	failTTL = time.Hour
)

// client is the download's HTTP client. It is a package variable so a test
// can put a transport in front of it that stands in for a network that is
// not there; nothing else replaces it.
var client = &http.Client{Timeout: 15 * time.Second}

// snapshot is the trimmed table built into the binary by `make model-data`.
// It answers before the first download and after a download that failed,
// so a model's ladder is never unknown just because the network was.
//
//go:embed models.json
var snapshot []byte

// ModelPricing is one model's entry: its prices and context window, and the
// capability flags that decide how a thinking level is sent to it. The flags
// are absent-is-false, which is how the table writes them.
type ModelPricing struct {
	InputCostPerToken  float64 `json:"input_cost_per_token"`
	OutputCostPerToken float64 `json:"output_cost_per_token"`
	MaxInputTokens     int64   `json:"max_input_tokens"`
	MaxOutputTokens    int64   `json:"max_output_tokens"`

	// CacheReadCostPerToken and CacheCreationCostPerToken are what an input
	// token costs when it was served from the provider's prompt cache and
	// when it was written into it. Both are absent for a model whose provider
	// does not cache, and for one whose table entry has not caught up; a zero
	// read price falls back to the full input price, which is the answer that
	// can only overstate.
	CacheReadCostPerToken     float64 `json:"cache_read_input_token_cost"`
	CacheCreationCostPerToken float64 `json:"cache_creation_input_token_cost"`

	// SupportsReasoning is whether the model has a thinking knob at all. A
	// model without one is handed no reasoning field, whatever the session
	// asked for.
	SupportsReasoning bool `json:"supports_reasoning"`
	// AdaptiveThinking is the Anthropic models whose knob is a named effort
	// under adaptive thinking; LegacyThinking is the ones that still take a
	// token budget. A model can be both (the 4.6 generation).
	AdaptiveThinking bool `json:"supports_adaptive_thinking"`
	LegacyThinking   bool `json:"supports_legacy_thinking"`
	// ThinkingAlwaysOn is a model that cannot be told not to think.
	ThinkingAlwaysOn bool `json:"thinking_always_on"`
	// XHighEffort, MaxEffort, MinimalEffort and NoneEffort are the named
	// levels beyond low/medium/high that the model accepts.
	XHighEffort   bool `json:"supports_xhigh_reasoning_effort"`
	MaxEffort     bool `json:"supports_max_reasoning_effort"`
	MinimalEffort bool `json:"supports_minimal_reasoning_effort"`
	NoneEffort    bool `json:"supports_none_reasoning_effort"`

	// LongFrom is the prompt size, in tokens, from which the provider bills a
	// whole request at the Long rates below; zero is a model with one set of
	// rates. Every provider that steps its price does it this way: the
	// request's own prompt (cached reads and cache writes included, output
	// never) decides, the whole request pays, and no other request is
	// touched. At the threshold is the long rate. Three providers write
	// "over" and one writes "reaches"; the reading that cannot under-report
	// is the one kept, so a request of exactly LongFrom tokens pays long.
	//
	// The five long fields are read from the public table's keys, which
	// carry the threshold in their name (input_cost_per_token_above_272k_tokens),
	// so no JSON tag can name them.
	// See docs/architecture.md#pricing-is-a-snapshot-table.
	LongFrom                      int64   `json:"-"`
	LongInputCostPerToken         float64 `json:"-"`
	LongOutputCostPerToken        float64 `json:"-"`
	LongCacheReadCostPerToken     float64 `json:"-"`
	LongCacheCreationCostPerToken float64 `json:"-"`

	// ReasoningKnown marks an entry whose reasoning flags are a statement
	// rather than an absence — a profile that declared the model has no
	// knob needs to override a table that said it does. The public table
	// never writes it; there, a set SupportsReasoning is the statement.
	ReasoningKnown bool `json:"-"`
}

// tierKey matches the public table's keys for a rate above a context
// threshold. The anchors keep out the service-tier suffixes (_batches,
// _flex, _priority) and the cache-retention keys (_above_1hr), which are not
// a context threshold.
var tierKey = regexp.MustCompile(`^(input_cost_per_token|output_cost_per_token|cache_read_input_token_cost|cache_creation_input_token_cost)_above_(\d+)k_tokens$`)

// UnmarshalJSON reads the tagged fields as usual, then scans the entry for
// the tier keys and fills LongFrom and the Long rates from them. When an
// entry carries two thresholds the lowest is kept, with its rates alone: the
// one that can only overstate.
func (p *ModelPricing) UnmarshalJSON(data []byte) error {
	type plain ModelPricing
	var v plain
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	type rates struct{ in, out, read, create float64 }
	byK := map[int64]*rates{}
	for key, val := range raw {
		m := tierKey.FindStringSubmatch(key)
		if m == nil {
			continue
		}
		k, err := strconv.ParseInt(m[2], 10, 64)
		if err != nil || k <= 0 {
			continue
		}
		var f float64
		if json.Unmarshal(val, &f) != nil || f <= 0 {
			continue
		}
		r := byK[k]
		if r == nil {
			r = &rates{}
			byK[k] = r
		}
		switch m[1] {
		case "input_cost_per_token":
			r.in = f
		case "output_cost_per_token":
			r.out = f
		case "cache_read_input_token_cost":
			r.read = f
		default:
			r.create = f
		}
	}
	var lowest int64
	for k := range byK {
		if lowest == 0 || k < lowest {
			lowest = k
		}
	}
	if lowest > 0 {
		r := byK[lowest]
		v.LongFrom = lowest * 1000
		v.LongInputCostPerToken = r.in
		v.LongOutputCostPerToken = r.out
		v.LongCacheReadCostPerToken = r.read
		v.LongCacheCreationCostPerToken = r.create
	}
	*p = ModelPricing(v)
	return nil
}

// Tier is which set of a model's rates one request was billed at.
type Tier int

const (
	// TierStandard is the model's ordinary rates.
	TierStandard Tier = iota
	// TierLong is the second set a request pays once its prompt reaches the
	// model's LongFrom.
	TierLong
)

// Tiered reports whether the model has a second set of rates at all.
func (p ModelPricing) Tiered() bool { return p.LongFrom > 0 }

// TierFor is the tier a request with this many prompt tokens pays: every
// input token counts, cached and cache-written ones included. A prompt of
// exactly LongFrom tokens pays long.
func (p ModelPricing) TierFor(prompt int64) Tier {
	if p.LongFrom > 0 && prompt >= p.LongFrom {
		return TierLong
	}
	return TierStandard
}

// describesReasoning reports whether the entry's reasoning flags mean
// anything.
func (p ModelPricing) describesReasoning() bool { return p.ReasoningKnown || p.SupportsReasoning }

// known reports whether the entry carries anything worth keeping.
func (p ModelPricing) known() bool {
	return p.InputCostPerToken > 0 || p.OutputCostPerToken > 0 || p.MaxInputTokens > 0 ||
		p.MaxOutputTokens > 0 || p.describesReasoning()
}

type Table struct {
	models map[string]ModelPricing
}

// NewTable builds a table from explicit per-model entries, for tests and
// offline use.
func NewTable(models map[string]ModelPricing) *Table {
	return &Table{models: models}
}

// Snapshot is the built-in table alone, with nothing downloaded over it.
func Snapshot() *Table {
	t, err := parse(snapshot)
	if err != nil {
		// The snapshot is generated and checked in; a malformed one is a
		// build defect, and an empty table is the only sane runtime answer.
		return NewTable(nil)
	}
	return t
}

// Load is the table for this process: the snapshot, with whatever has already
// been downloaded over it. It reads disk and returns; when the cache is stale
// or missing the download runs in the background and the next process reads
// what it wrote. It never errors on the network — the snapshot always answers
// — only on a cache directory it cannot use.
//
// The refresh is off the startup path because every process pays for it and
// almost none of them need today's prices to do their work. Synchronously,
// a machine that cannot reach the table spent the client's whole timeout
// before it could so much as report that no provider was configured, and an
// unattended run is a fresh process per stage — the timeout, once per stage,
// for the length of the sprint.
func Load() (*Table, error) {
	path, err := cachePath()
	if err != nil {
		return nil, err
	}
	if shouldRefresh(path) {
		refreshInBackground(path)
	}
	return loadWithSnapshot(path)
}

var (
	// refreshOnce keeps one process to one download however many times it
	// loads the table — a session loads it for the meter, the ladder and
	// the context gauge — and refreshing holds it so a test can wait for
	// the goroutine it started.
	refreshOnce sync.Once
	refreshing  sync.WaitGroup
	// refreshStarted is whether refreshOnce has fired, for Refreshed.
	refreshStarted atomic.Bool
)

// Refreshed reports whether this process has started the background download.
// It is how a suite in another package asserts that it never reached the
// public table: a test there cannot see refreshing, and a download that was
// never started is the proof nothing left the machine for it.
func Refreshed() bool { return refreshStarted.Load() }

// refreshInBackground downloads the table without the caller waiting. A
// process that exits first simply kills the goroutine: nothing is half
// written (the cache lands by rename) and nothing is lost that the next
// process cannot fetch again.
func refreshInBackground(path string) {
	refreshOnce.Do(func() {
		refreshStarted.Store(true)
		refreshing.Add(1)
		go func() {
			defer refreshing.Done()
			_ = download(path)
		}()
	})
}

// Refresh downloads the table now, whatever the cache's age or any remembered
// failure, and returns the resulting table. This is the manual trigger, and
// the one path that waits for the download: somebody asked for it and is
// owed the answer, including the error. Load is the routine one.
func Refresh() (*Table, error) {
	path, err := cachePath()
	if err != nil {
		return nil, err
	}
	if err := download(path); err != nil {
		return nil, fmt.Errorf("fetch model data: %w", err)
	}
	return loadWithSnapshot(path)
}

// FetchedAt is when the downloaded table was last written, or zero when
// nothing has been downloaded yet.
func FetchedAt() time.Time {
	path, err := cachePath()
	if err != nil {
		return time.Time{}
	}
	info, err := os.Stat(path)
	if err != nil {
		return time.Time{}
	}
	return info.ModTime()
}

func loadWithSnapshot(path string) (*Table, error) {
	t := Snapshot()
	data, err := os.ReadFile(path)
	if err != nil {
		return t, nil
	}
	downloaded, err := parse(data)
	if err != nil {
		return t, nil
	}
	t.Overlay(downloaded.models)
	return t, nil
}

// Overlay adds entries that take precedence over the ones already here. It
// is how the download lands on the snapshot, and how a gateway profile's
// declared costs and context windows reach the spend meter: what is already
// here stays the fallback for every model the overlay does not describe.
func (t *Table) Overlay(models map[string]ModelPricing) {
	if t == nil || len(models) == 0 {
		return
	}
	if t.models == nil {
		t.models = map[string]ModelPricing{}
	}
	for name, p := range models {
		existing, ok := t.models[name]
		if !ok {
			t.models[name] = p
			continue
		}
		// An overlay may describe only part of a model — prices but no
		// context window, or the reverse; keep what it leaves out.
		if p.InputCostPerToken == 0 && p.OutputCostPerToken == 0 {
			p.InputCostPerToken = existing.InputCostPerToken
			p.OutputCostPerToken = existing.OutputCostPerToken
			// The tier belongs to the price it steps from. A declared price
			// brings its own, none included: a flat price outranks a
			// tiered table entry.
			p.LongFrom = existing.LongFrom
			p.LongInputCostPerToken = existing.LongInputCostPerToken
			p.LongOutputCostPerToken = existing.LongOutputCostPerToken
			p.LongCacheReadCostPerToken = existing.LongCacheReadCostPerToken
			p.LongCacheCreationCostPerToken = existing.LongCacheCreationCostPerToken
		}
		// The cache rates belong to the prices but arrive separately: a
		// table entry can carry a price and not yet have learned what the
		// same model's cached read costs.
		if p.CacheReadCostPerToken == 0 {
			p.CacheReadCostPerToken = existing.CacheReadCostPerToken
		}
		if p.CacheCreationCostPerToken == 0 {
			p.CacheCreationCostPerToken = existing.CacheCreationCostPerToken
		}
		if p.MaxInputTokens == 0 {
			p.MaxInputTokens = existing.MaxInputTokens
		}
		if p.MaxOutputTokens == 0 {
			p.MaxOutputTokens = existing.MaxOutputTokens
		}
		if !p.describesReasoning() {
			// An entry that says nothing about thinking keeps the flags it
			// is landing on; they are only ever written together, so one
			// check covers the set.
			p.SupportsReasoning = existing.SupportsReasoning
			p.AdaptiveThinking = existing.AdaptiveThinking
			p.LegacyThinking = existing.LegacyThinking
			p.ThinkingAlwaysOn = existing.ThinkingAlwaysOn
			p.XHighEffort = existing.XHighEffort
			p.MaxEffort = existing.MaxEffort
			p.MinimalEffort = existing.MinimalEffort
			p.NoneEffort = existing.NoneEffort
			p.ReasoningKnown = existing.ReasoningKnown
		}
		t.models[name] = p
	}
}

// Len is how many models the table describes.
func (t *Table) Len() int {
	if t == nil {
		return 0
	}
	return len(t.models)
}

// Cost is the model's standard rate card applied to a count of input and
// output tokens. It is not a bill: it never applies a model's long-context
// rates, whatever the counts. PriceTokens prices a request.
func (t *Table) Cost(model string, tokensIn, tokensOut int64) (inputCost, outputCost float64, found bool) {
	return t.CostTokens(model, Tokens{Input: tokensIn, Output: tokensOut})
}

// Tokens is one request's billable tokens, split by the rate each part is
// charged at. Input is what was read fresh; Cached what the provider served
// from its prompt cache, and Created what it wrote into it — the three are
// disjoint and together are every input token the request pays for.
//
// A caller that has no cache figures fills in Input and Output and gets
// exactly what Cost has always answered.
// See docs/architecture.md#pricing-is-a-snapshot-table.
type Tokens struct {
	Input   int64
	Cached  int64
	Created int64
	Output  int64
}

// CostTokens prices one request at the model's standard rates, charging each
// part of the input at its own rate. It is the rate card, not a bill: a
// request that reaches a tiered model's LongFrom costs more than this, and
// PriceTokens answers that.
//
// A missing cache price is not zero — free is the one answer that is never
// right — so a part whose rate the table does not carry is charged at the
// full input price. That overstates a cached read, which is the direction a
// spend meter is allowed to be wrong in.
func (t *Table) CostTokens(model string, tk Tokens) (inputCost, outputCost float64, found bool) {
	p, ok := t.lookup(model)
	if !ok || (p.InputCostPerToken == 0 && p.OutputCostPerToken == 0) {
		return 0, 0, false
	}
	return priceAt(tk, p.InputCostPerToken, p.OutputCostPerToken, p.CacheReadCostPerToken, p.CacheCreationCostPerToken)
}

// priceAt prices tk at one set of rates; a cache rate that is absent is the
// input rate.
func priceAt(tk Tokens, in, out, read, create float64) (inputCost, outputCost float64, found bool) {
	rate := func(cache float64) float64 {
		if cache > 0 {
			return cache
		}
		return in
	}
	inputCost = float64(tk.Input)*in + float64(tk.Cached)*rate(read) + float64(tk.Created)*rate(create)
	return inputCost, float64(tk.Output) * out, true
}

// PriceTokens prices one request by the tier its own prompt fell in, and says
// which. The prompt is Input, Cached and Created together; a model with no
// LongFrom, or a prompt below it, is priced exactly as CostTokens prices it.
// From LongFrom up the whole request, output included, is priced at the long
// rates. A missing long input or output rate is the standard one, and a
// missing long cache rate is the long input rate, as a missing standard cache
// rate is the standard input rate: each can only overstate.
// See docs/architecture.md#pricing-is-a-snapshot-table.
func (t *Table) PriceTokens(model string, tk Tokens) (inputCost, outputCost float64, tier Tier, found bool) {
	p, ok := t.lookup(model)
	if !ok || (p.InputCostPerToken == 0 && p.OutputCostPerToken == 0) {
		return 0, 0, TierStandard, false
	}
	tier = p.TierFor(tk.Input + tk.Cached + tk.Created)
	if tier == TierStandard {
		inputCost, outputCost, found = priceAt(tk, p.InputCostPerToken, p.OutputCostPerToken, p.CacheReadCostPerToken, p.CacheCreationCostPerToken)
		return inputCost, outputCost, tier, found
	}
	in, out := p.LongInputCostPerToken, p.LongOutputCostPerToken
	if in == 0 {
		in = p.InputCostPerToken
	}
	if out == 0 {
		out = p.OutputCostPerToken
	}
	inputCost, outputCost, found = priceAt(tk, in, out, p.LongCacheReadCostPerToken, p.LongCacheCreationCostPerToken)
	return inputCost, outputCost, tier, found
}

// Price is the dollar cost of one request from the counts a provider
// reports, which is what llm.Usage carries: prompt is every input token
// billed, cached and created included (both are subsets of it), and
// completion is the output. It splits the input into its three rates and
// prices it with PriceTokens, so a request that reaches a tiered model's
// threshold is priced at the long rates; found is false for a model the table
// has no price for. A pure function of the table and the counts: a caller adds
// the cost up itself and decides what to do with a request that has none.
func (t *Table) Price(model string, prompt, completion, cached, created int64) (cost float64, found bool) {
	in, out, _, found := t.PriceTokens(model, Tokens{Input: prompt - cached - created, Cached: cached, Created: created, Output: completion})
	return in + out, found
}

// SnapshotJSON is the built-in model table as the JSON document it is
// stored in, for a caller that seeds a cache with it. The slice is a copy.
func SnapshotJSON() []byte { return append([]byte(nil), snapshot...) }

// ContextWindow returns the model's context window (max input tokens) when
// the table knows it.
func (t *Table) ContextWindow(model string) (int64, bool) {
	p, ok := t.lookup(model)
	if !ok || p.MaxInputTokens <= 0 {
		return 0, false
	}
	return p.MaxInputTokens, true
}

// Entry is the model's whole entry, for the reasoning ladder that needs the
// capability flags together.
func (t *Table) Entry(model string) (ModelPricing, bool) {
	return t.lookup(model)
}

func (t *Table) lookup(model string) (ModelPricing, bool) {
	if t == nil {
		return ModelPricing{}, false
	}
	if p, ok := t.models[model]; ok {
		return p, true
	}
	lower := strings.ToLower(model)
	if p, ok := t.models[lower]; ok {
		return p, true
	}
	for k, p := range t.models {
		if strings.HasSuffix(k, "/"+lower) || strings.HasSuffix(k, "/"+model) {
			return p, true
		}
	}
	return ModelPricing{}, false
}

// shouldRefresh reports whether it is worth asking for the table again. A
// recent failure answers no on its own: the cache it would have replaced is
// still missing or still stale, so age alone would say yes forever.
func shouldRefresh(path string) bool {
	if info, err := os.Stat(failMarker(path)); err == nil && time.Since(info.ModTime()) < failTTL {
		return false
	}
	info, err := os.Stat(path)
	if err != nil {
		return true
	}
	return time.Since(info.ModTime()) > recheckAfter
}

// failMarker is the path of the marker beside the cache at path.
func failMarker(path string) string {
	return filepath.Join(filepath.Dir(path), failFile)
}

// markFailure records that a download did not land, at the marker's mtime.
// The stamp inside is for whoever finds the file in their cache directory;
// shouldRefresh reads the mtime, as it does for the cache itself.
func markFailure(path string) {
	marker := failMarker(path)
	if err := os.MkdirAll(filepath.Dir(marker), 0o700); err != nil {
		return
	}
	_ = os.WriteFile(marker, []byte(time.Now().UTC().Format(time.RFC3339)+"\n"), 0o600)
}

// download fetches the table over the cache at path, and records either
// outcome: a failure leaves the cache untouched and writes the marker, a
// success clears it. Both Load's background refresh and Refresh go through
// here, so a manual update by the app that fails is remembered too.
func download(path string) error {
	if err := fetch(path); err != nil {
		markFailure(path)
		return err
	}
	_ = os.Remove(failMarker(path))
	return nil
}

// fetch is the request and the write: everything download does apart from
// recording how it went.
func fetch(path string) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}

	resp, err := client.Get(pricingURL)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("HTTP %d", resp.StatusCode)
	}

	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return err
	}
	// A body that does not parse is not written: a broken download must
	// not replace a good cache, and the snapshot is the floor either way.
	if _, err := parse(data); err != nil {
		return err
	}
	// Written beside the cache and renamed over it, because the writer is
	// now a goroutine in a process that may exit at any moment: a half
	// written file parses as nothing and carries a fresh mtime, so the
	// table would fall back to the snapshot and stay there for a day. The
	// mode is set rather than left to CreateTemp, so the cache's 0600 is
	// stated where a reader looks for it.
	tmp, err := os.CreateTemp(filepath.Dir(path), cacheFile+".*")
	if err != nil {
		return err
	}
	defer func() { _ = os.Remove(tmp.Name()) }()
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Chmod(tmp.Name(), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

func parse(data []byte) (*Table, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("parse model data: %w", err)
	}

	models := make(map[string]ModelPricing, len(raw))
	for key, val := range raw {
		var p ModelPricing
		if err := json.Unmarshal(val, &p); err != nil {
			continue
		}
		if p.known() {
			models[key] = p
		}
	}
	return &Table{models: models}, nil
}

func cachePath() (string, error) {
	dir, err := cacheDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(dir, cacheFile), nil
}

// CacheDir is where the price table is cached. It is exported so an app can
// keep its other cached files beside it rather than deriving the rule a
// second time.
func CacheDir() (string, error) { return cacheDir() }

// cacheDirFunc is the app's answer for where the table is cached, or nil
// before it has given one.
var cacheDirFunc atomic.Pointer[func() (string, error)]

// SetCacheDir names where the app caches the price table. The app hands it a
// function once at startup rather than a path, so an app whose answer follows
// the environment keeps following it. Without one the table is cached under
// the operating system's user cache directory, in a directory named llm.
func SetCacheDir(dir func() (string, error)) {
	if dir == nil {
		cacheDirFunc.Store(nil)
		return
	}
	cacheDirFunc.Store(&dir)
}

// cacheDir is the app's directory if it set one, else <user cache dir>/llm.
func cacheDir() (string, error) {
	if f := cacheDirFunc.Load(); f != nil {
		return (*f)()
	}
	base, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(base, "llm"), nil
}

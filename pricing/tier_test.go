package pricing

import (
	"encoding/json"
	"math"
	"testing"
)

// tiered is a hand table with every rate distinct, so a part priced at the
// wrong rate shows.
func tiered() *Table {
	return NewTable(map[string]ModelPricing{
		"tiered": {
			InputCostPerToken: 1, OutputCostPerToken: 10, CacheReadCostPerToken: 0.1, CacheCreationCostPerToken: 1.25,
			LongFrom:              1000,
			LongInputCostPerToken: 2, LongOutputCostPerToken: 15, LongCacheReadCostPerToken: 0.2, LongCacheCreationCostPerToken: 2.5,
		},
		"flat": {InputCostPerToken: 1, OutputCostPerToken: 10, CacheReadCostPerToken: 0.1, CacheCreationCostPerToken: 1.25},
	})
}

func close64(a, b float64) bool { return math.Abs(a-b) <= 1e-9*math.Max(1, math.Abs(b)) }

func TestPriceTokens_TheWholeRequestPaysTheTierItsPromptFellIn(t *testing.T) {
	for _, c := range []struct {
		name string
		tk   Tokens
		tier Tier
		in   float64
		out  float64
	}{
		{"one below", Tokens{Input: 500, Cached: 300, Created: 199, Output: 100}, TierStandard,
			500*1 + 300*0.1 + 199*1.25, 100 * 10},
		{"at the threshold", Tokens{Input: 500, Cached: 300, Created: 200, Output: 100}, TierLong,
			500*2 + 300*0.2 + 200*2.5, 100 * 15},
		{"one above", Tokens{Input: 500, Cached: 300, Created: 201, Output: 100}, TierLong,
			500*2 + 300*0.2 + 201*2.5, 100 * 15},
		{"output never counts", Tokens{Input: 10, Output: 5000}, TierStandard, 10, 5000 * 10},
		{"cached alone crosses", Tokens{Input: 1, Cached: 999, Output: 1}, TierLong, 1*2 + 999*0.2, 15},
	} {
		in, out, tier, found := tiered().PriceTokens("tiered", c.tk)
		if !found || tier != c.tier || !close64(in, c.in) || !close64(out, c.out) {
			t.Errorf("%s: PriceTokens = %v, %v, %v, %v; want %v, %v, %v", c.name, in, out, tier, found, c.in, c.out, c.tier)
		}
		cost, found := tiered().Price("tiered", c.tk.Input+c.tk.Cached+c.tk.Created, c.tk.Output, c.tk.Cached, c.tk.Created)
		if !found || !close64(cost, in+out) {
			t.Errorf("%s: Price = %v, want %v", c.name, cost, in+out)
		}
	}
}

func TestCostAndCostTokens_AreTheRateCardOnATieredModel(t *testing.T) {
	in, out, found := tiered().Cost("tiered", 1_000_000, 1_000_000)
	if !found || in != 1_000_000 || out != 10_000_000 {
		t.Errorf("Cost = %v, %v, %v; want the standard rates", in, out, found)
	}
	in, out, _ = tiered().CostTokens("tiered", Tokens{Input: 5000, Cached: 5000, Output: 1})
	if !close64(in, 5000+500) || out != 10 {
		t.Errorf("CostTokens = %v, %v; want the standard rates", in, out)
	}
}

func TestPriceTokens_AnUntieredOrUnknownModelPricesAsBefore(t *testing.T) {
	tk := Tokens{Input: 2_000_000, Cached: 500, Created: 7, Output: 40}
	wantIn, wantOut, _ := tiered().CostTokens("flat", tk)
	in, out, tier, found := tiered().PriceTokens("flat", tk)
	if !found || tier != TierStandard || in != wantIn || out != wantOut {
		t.Errorf("flat model: %v, %v, %v, %v; want %v, %v", in, out, tier, found, wantIn, wantOut)
	}
	if _, _, tier, found := tiered().PriceTokens("absent", tk); found || tier != TierStandard {
		t.Error("an unknown model came back priced")
	}

	// Pinned values, so a change to the arithmetic itself is seen.
	table := NewTable(map[string]ModelPricing{
		"m": {InputCostPerToken: 2e-6, OutputCostPerToken: 8e-6, CacheReadCostPerToken: 2e-7},
	})
	for _, c := range []struct {
		prompt, completion, cached int64
		want                       float64
	}{
		{10_000, 500, 6_000, 0.0132},
		{1_000_000, 1_000, 0, 2.008},
		{0, 0, 0, 0},
	} {
		got, found := table.Price("m", c.prompt, c.completion, c.cached, 0)
		if !found || !close64(got, c.want) {
			t.Errorf("Price(%d, %d, %d) = %v, %v; want %v", c.prompt, c.completion, c.cached, got, found, c.want)
		}
	}
}

func TestPriceTokens_AMissingLongRateIsTheNearestOneThatOverstates(t *testing.T) {
	table := NewTable(map[string]ModelPricing{
		"m": {InputCostPerToken: 1, OutputCostPerToken: 10, CacheReadCostPerToken: 0.1, LongFrom: 100, LongInputCostPerToken: 3},
	})
	in, out, tier, _ := table.PriceTokens("m", Tokens{Input: 10, Cached: 10, Created: 100, Output: 2})
	// Output falls back to the standard rate; both cache parts to the long input rate.
	if tier != TierLong || in != 10*3+10*3+100*3 || out != 20 {
		t.Errorf("got %v, %v, %v", in, out, tier)
	}
}

func TestParse_ReadsTheContextTiersAndNothingElse(t *testing.T) {
	const raw = `{
	 "a": {"input_cost_per_token": 1, "output_cost_per_token": 2,
	  "input_cost_per_token_above_200k_tokens": 4, "output_cost_per_token_above_200k_tokens": 5,
	  "cache_read_input_token_cost_above_200k_tokens": 0.5, "cache_creation_input_token_cost_above_200k_tokens": 6,
	  "input_cost_per_token_priority": 9, "input_cost_per_token_above_200k_tokens_priority": 9,
	  "input_cost_per_token_batches": 9, "cache_creation_input_token_cost_above_1hr": 9,
	  "input_cost_per_token_above_1hr_above_200k_tokens": 9},
	 "b": {"input_cost_per_token": 1, "input_cost_per_token_above_300k_tokens": 7, "input_cost_per_token_above_128k_tokens": 3},
	 "c": {"input_cost_per_token": 1, "cache_creation_input_token_cost_above_1hr": 9, "input_cost_per_token_flex": 9}
	}`
	table, err := parse([]byte(raw))
	if err != nil {
		t.Fatal(err)
	}
	a, _ := table.Entry("a")
	if a.LongFrom != 200_000 || a.LongInputCostPerToken != 4 || a.LongOutputCostPerToken != 5 ||
		a.LongCacheReadCostPerToken != 0.5 || a.LongCacheCreationCostPerToken != 6 {
		t.Errorf("a = %+v", a)
	}
	b, _ := table.Entry("b")
	if b.LongFrom != 128_000 || b.LongInputCostPerToken != 3 {
		t.Errorf("two thresholds must keep the lowest: b = %+v", b)
	}
	c, _ := table.Entry("c")
	if c.Tiered() || c.LongInputCostPerToken != 0 || c.LongCacheCreationCostPerToken != 0 {
		t.Errorf("retention and service keys are not a tier: c = %+v", c)
	}
}

func TestModelPricing_LongFieldsAreNotWrittenByJSON(t *testing.T) {
	out, err := json.Marshal(ModelPricing{InputCostPerToken: 1, LongFrom: 5, LongInputCostPerToken: 2})
	if err != nil {
		t.Fatal(err)
	}
	var back map[string]any
	if err := json.Unmarshal(out, &back); err != nil {
		t.Fatal(err)
	}
	for k := range back {
		if len(k) >= 4 && (k[:4] == "Long" || k[:4] == "long") {
			t.Errorf("marshalled key %q", k)
		}
	}
}

func TestOverlay_ATierBelongsToThePriceItStepsFrom(t *testing.T) {
	table := tiered()
	// A declaration without a price keeps the table's tier.
	table.Overlay(map[string]ModelPricing{"tiered": {MaxInputTokens: 5000}})
	if p, _ := table.Entry("tiered"); p.LongFrom != 1000 || p.LongInputCostPerToken != 2 || p.InputCostPerToken != 1 {
		t.Errorf("a context-only overlay lost the tier: %+v", p)
	}
	// A flat declared price outranks a tiered entry.
	table.Overlay(map[string]ModelPricing{"tiered": {InputCostPerToken: 3, OutputCostPerToken: 30}})
	p, _ := table.Entry("tiered")
	if p.Tiered() {
		t.Errorf("a flat declaration kept the table's tier: %+v", p)
	}
	if _, _, tier, _ := table.PriceTokens("tiered", Tokens{Input: 10_000}); tier != TierStandard {
		t.Error("a flat declaration priced a request at the long rates")
	}
}

// Every model the built-in table steps is priced the same way at the
// threshold: one below pays standard, the threshold and one above pay long,
// all four token classes at their own rate.
func TestSnapshot_EveryTieredModelStepsAtItsThreshold(t *testing.T) {
	snap := Snapshot()
	for name, p := range snap.models {
		if !p.Tiered() {
			continue
		}
		if p.LongInputCostPerToken <= 0 {
			t.Errorf("%s: tiered with no long input rate", name)
			continue
		}
		if p.LongInputCostPerToken < p.InputCostPerToken || p.LongOutputCostPerToken < p.OutputCostPerToken {
			t.Errorf("%s: a long rate below the standard one: %+v", name, p)
		}
		for _, c := range []struct {
			delta int64
			tier  Tier
		}{{-1, TierStandard}, {0, TierLong}, {1, TierLong}} {
			// Split the prompt across the three input classes.
			total := p.LongFrom + c.delta
			tk := Tokens{Input: total - 2*(total/3), Cached: total / 3, Created: total / 3, Output: 1000}
			in, out, tier, found := snap.PriceTokens(name, tk)
			if !found || tier != c.tier {
				t.Errorf("%s at %+d: tier %v found %v, want %v", name, c.delta, tier, found, c.tier)
				continue
			}
			var inRate, outRate, readRate, writeRate float64
			if c.tier == TierLong {
				inRate, outRate, readRate, writeRate = p.LongInputCostPerToken, p.LongOutputCostPerToken, p.LongCacheReadCostPerToken, p.LongCacheCreationCostPerToken
				if outRate == 0 {
					outRate = p.OutputCostPerToken
				}
			} else {
				inRate, outRate, readRate, writeRate = p.InputCostPerToken, p.OutputCostPerToken, p.CacheReadCostPerToken, p.CacheCreationCostPerToken
			}
			if readRate == 0 {
				readRate = inRate
			}
			if writeRate == 0 {
				writeRate = inRate
			}
			wantIn := float64(tk.Input)*inRate + float64(tk.Cached)*readRate + float64(tk.Created)*writeRate
			if !close64(in, wantIn) || !close64(out, 1000*outRate) {
				t.Errorf("%s at %+d: priced %v, %v; want %v, %v", name, c.delta, in, out, wantIn, 1000*outRate)
			}
		}
	}
}

// The snapshot's tier for the models whose providers' pages were read
// 2026-12-02: the rates below are the pages' own figures (per token).
func TestSnapshot_PinsTheTiersOfKnownModels(t *testing.T) {
	snap := Snapshot()
	entry := func(name string) ModelPricing {
		p, ok := snap.Entry(name)
		if !ok {
			t.Fatalf("%s: not in the snapshot", name)
		}
		return p
	}
	h := entry("claude-haiku-5-5")
	if h.LongFrom != 100_000 || h.InputCostPerToken != 1e-7 || h.OutputCostPerToken != 5e-7 || h.CacheReadCostPerToken != 1e-8 ||
		h.LongInputCostPerToken != 5e-7 || h.LongOutputCostPerToken != 2.5e-6 || h.LongCacheReadCostPerToken != 5e-8 ||
		h.LongCacheCreationCostPerToken != 6.25e-7 {
		t.Errorf("claude-haiku-5-5 = %+v", h)
	}
	g := entry("gpt-6.2-sol")
	if g.LongFrom != 272_000 || g.LongInputCostPerToken != 4e-6 || g.LongOutputCostPerToken != 1.5e-5 || g.LongCacheReadCostPerToken != 2e-7 {
		t.Errorf("gpt-6.2-sol = %+v", g)
	}
	for _, c := range []struct {
		name    string
		in, out float64
	}{{"claude-sonnet-5-5", 2e-6, 1e-5}, {"gemini/gemini-4-argon", 4e-6, 2e-5}} {
		p := entry(c.name)
		if p.Tiered() || p.InputCostPerToken != c.in || p.OutputCostPerToken != c.out {
			t.Errorf("%s = %+v; want flat %v / %v", c.name, p, c.in, c.out)
		}
	}
}

// Package pricing is the model data: what a model costs, how much context
// it has, and how it spells its thinking level. One public table carries all
// three, so one download serves the spend meter, the context gauge, and the
// reasoning ladder — and one snapshot of it ships inside the binary as the
// floor under the download.
//
// Some models step their price by prompt size, and the table carries the
// step as a tier: a second set of four rates (input, output, cache read,
// cache write) and the prompt size, LongFrom, from which they apply. The rule
// is the same for every provider. A request's own prompt, every input token
// including cached reads and cache writes and never the output, is compared
// with LongFrom; at or above it the whole request is priced at the long
// rates, and no other request is touched. A model with no LongFrom has one
// set of rates. PriceTokens and Price bill a request by that rule. Cost and
// CostTokens are the rate card: they always answer the standard rates, so
// they are what to print as a model's price and not what a request cost.
//
// It prices a request and reports whether it found the model; it keeps no
// budget, and what an unpriced request means is the caller's to decide.
package pricing

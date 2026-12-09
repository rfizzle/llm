# llm · architecture

`llm` is a Go library for talking to large language models, shared by more
than one application. This document is for a person judging a structural
change: what the module holds, what it refuses to hold, and the shapes it is
built from. Where each shape lives in the tree is in `AGENTS.md`; why each
was chosen, where a reason was given, is in [decisions.md](decisions.md).

## What it holds, and what it refuses to

What any application that talks to a model needs, and nothing that differs
between applications:

- the message, tool-call, stream and usage types every backend translates to
  and from;
- the backends, one package each: Anthropic's Messages API, OpenAI's chat
  completions, OpenAI's Responses API with the ChatGPT plan route, Google
  Gemini, OpenRouter, and any OpenAI-compatible endpoint;
- the vocabularies an application reads, one package each: the failure
  classes, the bounded calls a request can be, what a model can be asked,
  the reasoning level, attachments, prompt-cache lifetimes and marking, the
  model catalog, the Decisions API and the structured part of a tool result;
- failure classification with the provider's requested wait, and the stream
  idle deadline and keep-alive;
- the model price and context table, with a snapshot built in;
- the ChatGPT plan sign-in: OAuth with PKCE, refresh, revocation and a
  file-backed credential store.

It refuses to hold an application's policy, which stays in the application:

- **The meter and any budget.** The library prices a request's usage; the
  application decides what to add up and when to stop.
- **Tool policy.** Which tools exist, which calls are allowed, and what a
  tool does.
- **Secret scrubbing and the diagnostic log.** The application hides its
  secrets from the model; the sign-in hands it the tokens it learns so that
  it can. The library writes no log file of its own.
- **Where the sign-in record lives**, and every command and screen a person
  reads.
- **The retry schedule.** The library classifies a failure, says whether it
  is one a session can come back from, and reads the wait the provider asked
  for; the loop that waits and asks again is the application's.

Nothing in the library names an application. The caller names itself once at
startup: the environment variables a key and a base URL are read from (before
the vendor's own), the prefix of every cache and routing key, the title sent
to OpenRouter, the group the plan route's tools travel in, and the sentence
that tells a person how to sign in. Until it does, the library says "llm".

## Backends resolved by name

Each backend registers its provider names, defaults and model catalog when its
package is imported, the way a `database/sql` driver does. Resolving a provider
by name answers for the imported backends and no others, and the root package
imports none of them.

Why: an application links the backends it ships and no others, and the set of
built-in providers is exactly the set it imported. An application that holds a
configured client of its own builds the provider directly instead.

## The vocabularies are packages

The root package holds only the message, tool-call, stream and usage types,
the provider registry and the caller's identity. Every vocabulary an
application or a backend reads is a package beside it.

Why: when the root held every vocabulary it carried 1,633 lines of code and
201 exported names. A vocabulary the root itself needs (an
attachment, a cache lifetime, a capability, the reasoning level, a flow) sits
below the root and never imports it.

## Failures, retry and keep-alive

Every backend's errors are classified into one closed set of failure classes,
matched by identity, never by their text. A class says whether the failure
is recoverable (a rate limit, an overloaded server, a network failure) and
carries the wait the provider named, in its message, its response headers or
its error details, if it named one. A reply the provider declined, by a
refusal, a blocked prompt or a content filter, is a class of its own on every
backend: it is not recoverable, and words that streamed before it are not a
reply to continue. The key a request was sent with is
replaced in the failure's text wherever the endpoint quoted it back, and only
that exact key is: recognising a secret by its shape is the application's.

A provider's request never follows a redirect: the client a backend is
handed is copied with that rule set, a 3xx comes back as an answer that is
not 200, and it is a failure carrying its status, so a key in a header of the
provider's own choosing and a re-posted prompt stay at the address the caller
configured.

Every stream runs under an idle deadline that each event pushes forward: a
token, a thinking delta, an argument fragment, a keep-alive comment. A
request that is accepted and then never written to again is otherwise
indistinguishable from a model thinking hard, and an unattended caller has
nobody to press a key. An expired deadline cancels the request and ends it
as a network failure, which is a class the caller's retry already waits out.

A consumer that reads until the terminal event sees exactly one; one that
stops early should cancel the context, after which the stream is released
within a few seconds, and with the idle deadline off and no cancellation a
stream nobody reads is held until the provider ends it.

A 200 whose body is no event stream, a gateway's page, a proxy's JSON or an
empty body, is a failure on every dialect: it names the content type and how
the body began, and is never read as an answer the model left empty.

A stream that ends before a tool call is finished delivers no such call, and
a call the model finished is delivered as it wrote it. A call the stream was
cut inside says nothing about what it was to be, and half of it would reach a
tool as input the model never chose, so a failure, an output ceiling, or a
body that ended with no finish reason carries only the calls whose arguments
parse. A call the model finished, a content block that received its own stop
or a chat stream that named a finish reason other than the ceiling, is
delivered with its arguments as written, parseable or not: arguments that do
not parse are the model's mistake, and the application answers the model that
they were invalid, which it cannot do for a call it never received.

A stream event that begins as a JSON object and does not decode ends the
turn as a malformed reply, on every dialect, with the calls finished before
it: skipping it could skip the one event that carried the answer, and the turn
would end as the model saying nothing. A payload that is not an object at
all, a bare ping, is noise and is skipped.

A gateway holds a quiet stream open with an SSE comment or a ping. Each
dialect hands it to the caller as an event that carries nothing, so a
surface can tell a quiet live stream from one that has said nothing.

## Chat completions share one wire

The OpenAI backend, the compatible endpoints and OpenRouter speak the same
chat-completions wire, and differ in a header, the field a reply's ceiling
goes in, and what is layered over the transport. The request, the messages and
tools it carries, the stream reader, the model list and the reading of a
refusal are written once, in a package none of the three exports, so no
backend imports another for them. A request is sent once, over `net/http`, and
a refusal the endpoint wrote is read into the failure's status, message, code,
parameter, request id and the wait it asked for. The Responses backend lists
models and reads a refusal the same way, on its key route and on the ChatGPT
plan's.

A request a chat dialect refuses is returned as the error of the call that
opened the stream, not delivered on it, because a caller reads the first
refusal there.

## Pricing is a snapshot table

One public table carries what a model costs, how much context it has and how
it spells its thinking level, so one download serves the spend meter, the
context gauge and the reasoning ladder. A snapshot of it is built into the
library as the floor under that download, and is regenerated from the public
table with `make model-data`.

Regeneration merges into the snapshot; it never replaces it. A model the
public table lists takes the new entry whole, prices, tiers and context sizes
included. A model the snapshot has and the public table no longer lists is
kept as it was, because a model that drops out of the table would become
unpriced and unpriced spend is not capped. A kept entry may therefore carry
prices that have since changed upstream; that is the cost of keeping a price
at all, and a download overlaid at runtime corrects any model it still lists.
For a model in both, a capability flag the snapshot had and the new entry
leaves out is kept, since a shipped model does not lose a capability because
a table stopped writing it; a flag the new entry sets to false is honoured.
The generator prints what it added, replaced and kept, and fails rather than
write a smaller snapshot.

The table prices; it does not budget. It answers a cost and whether it found
the model, and what an unpriced request means is the caller's call. A
request's prompt count includes what the provider served from its prompt
cache and what it wrote into it; the three are priced apart, because a cache
read costs a fraction of the input rate and a cache write a premium over it.

Some models step their price by how large a request's prompt is. The table
calls that a tier: a second set of rates for input, output, cache read and
cache write, and the prompt size from which they apply. Every provider that
does this does it the same way, so one rule serves them all: when a single
request's own prompt reaches the threshold (every input token, cached reads
and cache writes included, output never) the whole request is billed at the
long rates, and earlier and later requests are untouched. Providers differ on
whether the threshold itself is "over" or "reaching"; the table takes the
reading that cannot under-report, so a prompt of exactly the threshold pays
the long rates. A model with no threshold has one set of rates. Pricing a
request applies the rule and reports which tier it fell in; the per-token
cost lookups are the standard rate card and never apply it, so they are for
showing a model's price, not for billing a request. The public table writes
the threshold into the name of each long rate's key, and the snapshot keeps
those keys and no other "above" ones: cache-retention and service-tier rates
are a different step and are not read.

## The ChatGPT plan sign-in

A person can sign in with their ChatGPT plan so that a session spends the
plan instead of API credit. The contract is OpenAI's: an OpenID Connect
sign-in with PKCE, answered on a loopback callback at 127.0.0.1; an access
token that lasts an hour and a refresh token that rotates on every refresh;
and a revocation endpoint for signing out. Everything that can go wrong in
that exchange (a forged callback, a token minted for another client, a
different account answering, two processes spending one refresh token) is
checked before anything is written.

The record is a credential. The application chooses where it lives: the
directory-backed store is a directory in the application's data directory,
created owner-only and never the configuration directory a person commits
with their dotfiles; an application that keeps it in a keychain supplies its
own store. The tokens leave the sign-in only as the bearer a request is sent
with and through a callback that lets the application hide them from the
model; nothing logs a URL, a body or a token.

Two accounts on one record, in one process or two, refresh one at a time.
A refresh holds the account's lock and then the record's lock and reads the
record again once both are held, so the process that waited finds the token
the first one fetched instead of spending the refresh token a second time.
A token is never refreshed before the server's earliest refresh time unless
it was refused, because refreshing early rotates every other process's copy
out from under it. A caller that waits longer than thirty seconds for another
process's refresh gets a deadline error, which is a passing failure and not a
signed-out account.

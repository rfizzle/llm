GOCMD=go
GOTEST=$(GOCMD) test
GOVET=$(GOCMD) vet
# Every check runs in one environment, whether a person types the target or a
# gate runs it: no provider route or terminal palette inherited from the shell,
# no executable Git fsmonitor hook, and the tool caches under TMPDIR.
HERMETIC_ENV=env -u NO_COLOR GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.fsmonitor GIT_CONFIG_VALUE_0= TMPDIR=$${TMPDIR:-/tmp} XDG_CACHE_HOME=$${TMPDIR:-/tmp}/llm-cache GOLANGCI_LINT_CACHE=$${TMPDIR:-/tmp}/llm-golangci-lint
# The build tags the other test tiers live behind. test reads none of them, so
# a tagged file is skipped by default; vet reads them so a file that stopped
# compiling fails in the gate rather than in the one job that selects it.
TIER_TAGS=contract,integration
# gofmt ships with the toolchain but is not always on PATH; fall back to GOROOT.
GOFMT ?= $(shell command -v gofmt 2>/dev/null || echo "$$(go env GOROOT)/bin/gofmt")
GOIMPORTS=goimports
GOLANGCI_LINT=golangci-lint
PROJECT_GOFILES=$(shell find . -type f -name '*.go' -not -path "./vendor/*" -not -path "./.*")
# The gate only reads, and what it reads is what a commit would carry, so it
# asks git rather than the filesystem.
TRACKED_GOFILES=$(shell git ls-files '*.go')
PROJECT_PACKAGES=$(shell go list ./...)
SKILLS_SOURCE ?= ../skills

.PHONY: all fmt fmt-check vet lint test integration docs-check deps-check skills-sync skills-check ci model-data help

all: help

## Check:
fmt: ## Rewrite every Go file with gofmt and goimports
	@$(GOFMT) -e -s -w $(PROJECT_GOFILES)
	@if command -v $(GOIMPORTS) >/dev/null 2>&1; then \
		$(GOIMPORTS) -e -format-only -w -d $(PROJECT_GOFILES); \
	else \
		echo "goimports not found, skipping (install: go install golang.org/x/tools/cmd/goimports@latest)"; \
	fi

# Both checks are hard: this refuses to run when a formatter is missing,
# because a gate that skips itself reports the same green as one that passed.
fmt-check: ## Fail if any tracked Go file is not gofmt- and goimports-clean
	@command -v $(GOFMT) >/dev/null 2>&1 || { echo "gofmt not found at $(GOFMT)"; exit 1; }
	@drift="$$($(GOFMT) -e -s -l $(TRACKED_GOFILES))"; \
	if [ -n "$$drift" ]; then echo "Not gofmt-clean. Run make fmt:"; echo "$$drift"; exit 1; fi
	@command -v $(GOIMPORTS) >/dev/null 2>&1 || { echo "goimports not found (install: go install golang.org/x/tools/cmd/goimports@latest)"; exit 1; }
	@drift="$$($(GOIMPORTS) -e -format-only -l $(TRACKED_GOFILES))"; \
	if [ -n "$$drift" ]; then echo "Imports are not grouped as goimports leaves them. Run make fmt:"; echo "$$drift"; exit 1; fi

vet: ## Run go vet over every tier's files
	@$(HERMETIC_ENV) $(GOVET) -mod=readonly -tags $(TIER_TAGS) $(PROJECT_PACKAGES)

lint: ## Run golangci-lint
	@$(HERMETIC_ENV) $(GOLANGCI_LINT) run --modules-download-mode=readonly

docs-check: ## Verify docs links and citations resolve, paths and make targets exist, and no work-item id leaks
	@$(HERMETIC_ENV) $(GOCMD) run ./scripts/docscheck

# Every package, tests and the tiers behind build tags included, links only the
# standard library, this module and what ALLOWED_MODULES names, so a new
# dependency is one visible line here. A go list failure fails the target; it is
# not read as an empty answer. The go list output carries test variants, whose
# path is the package's with a ".test" or "_test" suffix, so those are read as
# the package they test.
ALLOWED_MODULES=github.com/rfizzle/llm golang.org/x/sys
deps-check: ## Fail if any package links something besides the standard library, this module and golang.org/x/sys
	@deps="$$($(HERMETIC_ENV) $(GOCMD) list -mod=readonly -test -tags $(TIER_TAGS) -deps -f '{{if not .Standard}}{{.ImportPath}}{{end}}' ./...)" || exit 1; \
	foreign="$$(printf '%s\n' "$$deps" | awk -v allowed="$(ALLOWED_MODULES)" 'BEGIN { n = split(allowed, ok, " ") } NF { path = $$1; sub(/(\.test|_test)$$/, "", path); found = 0; for (i = 1; i <= n; i++) if (path == ok[i] || index(path, ok[i] "/") == 1) found = 1; if (!found) print $$1 }' | sort -u)"; \
	if [ -n "$$foreign" ]; then echo "Packages outside the standard library, this module and $(ALLOWED_MODULES):"; echo "$$foreign"; exit 1; fi

skills-sync: ## Refresh the shared skills from $(SKILLS_SOURCE); add new ones with SKILLS="a b" (local only)
	@$(SKILLS_SOURCE)/scripts/sync -C . $(SKILLS)

skills-check: ## Fail if a vendored shared skill differs from the copy recorded in .agents/skills/shared.sum
	@$(HERMETIC_ENV) $(GOCMD) run ./scripts/skillscheck

ci: fmt-check vet lint test docs-check deps-check skills-check ## Run every check CI runs

## Test:
# Cacheable on purpose: nothing here adds -count=1, and a test must not chdir.
test: ## Run the hermetic tier: no listener, clipboard, daemon or network
	@$(HERMETIC_ENV) $(GOTEST) -mod=readonly $(PROJECT_PACKAGES)

integration: ## Run the tests behind the integration tag (may need the network or credentials)
	@$(HERMETIC_ENV) $(GOTEST) -mod=readonly -tags=integration -count=1 -v $(PROJECT_PACKAGES)

## Data:
model-data: ## Regenerate the built-in model-data snapshot from the public table
	@echo "Regenerating pricing/models.json..."
	@python3 scripts/model-data.py > pricing/models.json.new && mv pricing/models.json.new pricing/models.json || { rm -f pricing/models.json.new; exit 1; }

## Help:
help: ## Show this help
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?##/ {printf "  %-14s%s\n", $$1, $$2}' $(MAKEFILE_LIST)

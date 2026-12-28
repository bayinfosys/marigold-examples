# Workplan 2026-12-16-poll-by-location: poll by location

The example clients stop building poll paths, ahead of marigold's
generated inference routes, which remove `/output`.

## Goal

Every example client polls the route named by its submission's
`Location` header, so the examples run against any route layout the
marigold API serves.

## Context

- marigold's submission routes return `Location`, naming the poll
  route, on every response that carries a `message_id`, cache hits
  included (api/routes/_submit.py)
- marigold's backlog item Generated inference routes removes
  `/output`; the poll route becomes `/{mode}/{fragment}/{id}`
- four clients build `/output/...` paths:
  - benchmark-llm/run_benchmark.py: `/output/gen/instruct/{message_id}`
  - benchmark-image-gen/run_benchmark.py: `STATUS_PATH`, as the
    fallback when `Location` is missing
  - benchmark-vid-gen/run_benchmark.py: `STATUS_PATH`
  - control-plane-test/run.py: `/output/{mode}/{task}/{message_id}`,
    in the poll call, two check labels and two docstrings

## Findings

1. Four clients depend on the `/output` route layout (0000).

## Decisions

1. No fallback path: a submission without `Location` is a failed row
   or check, so a missing header shows up as an error.
2. The binary output fetch (`/output/.../{field}`) is not used by the
   examples; benchmark-vid-gen reads outputs from the cache directory.

## Tasks

0000  Poll the route named by Location

## Dropped

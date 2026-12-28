# Poll the route named by Location

The four example clients take the poll route from the submission's
`Location` header and build no `/output` path.

Effects:

- no example names `/output` or `STATUS_PATH`
- benchmark-llm and benchmark-vid-gen record a failed row, with the
  error "submit response has no Location header", when a submission
  carries no `Location`
- benchmark-image-gen's `submit` raises on a missing `Location`; its
  docstring says the poll URL is the header
- control-plane-test fails the submit check on a missing `Location`,
  and labels a failed poll with the route it polled
- control-plane-test's module docstring and `submit_and_poll`
  docstring describe polling the `Location` route

Depends: none
Change: refactor
Audience: developers

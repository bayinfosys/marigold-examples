# Breakdown

1. benchmark-llm/run_benchmark.py `run_one`: read `Location` from
   the submit response; on none, fail the row; poll
   `{base_url}{location}`.
2. benchmark-image-gen/run_benchmark.py: remove `STATUS_PATH`;
   `submit` returns `{base_url}{location}` and raises when the
   header is missing; update its docstring.
3. benchmark-vid-gen/run_benchmark.py: remove `STATUS_PATH`;
   `run_one` reads `Location`, fails the row on none, and polls it.
4. control-plane-test/run.py `submit_and_poll`: read `Location`,
   fail the submit check on none, poll it, label poll failures with
   it; update the module and function docstrings.
5. Check: `python -m py_compile` on the four files; `grep -rn
   /output` over the four scripts finds nothing.

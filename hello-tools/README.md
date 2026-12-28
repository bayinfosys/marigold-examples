# hello-tools

An application that serves an HTTP API, and the smallest starting point
for one of your own. It uses no models.

Its API answers on the platform at `/apps/hello-tools/api`:

| Operation | Route | Offered as a tool |
|---|---|---|
| `count_words` | `POST /count-words` | yes |
| `whoami` | `GET /whoami` | no |

The interactive documentation is at `/apps/hello-tools/api/docs`.

## Files

- `marigold.toml` -- the port, and the operations offered as tools.
- `main.py` -- the two operations, in FastAPI.

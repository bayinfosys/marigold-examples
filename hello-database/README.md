# hello-database

A guest book kept in the application's own Postgres database. It uses no
models.

`database = true` in `marigold.toml` is all it takes: the platform
creates the database and passes its address as
`MARIGOLD_APPLICATION_DATABASE_URL`. Entries are still there after the
application is stopped and started.

Its API answers on the platform at `/apps/hello-database/api`:

| Operation | Route | Offered as a tool |
|---|---|---|
| `write_entry` | `POST /entries` | no |
| `read_entries` | `GET /entries` | yes |

## Files

- `marigold.toml` -- the request for a database, the port, and the
  operations offered as tools.
- `main.py` -- the table and the two operations.

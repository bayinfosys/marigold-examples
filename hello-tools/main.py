"""hello-tools: an application that serves an HTTP API.

Two operations. marigold.toml lists count_words under tools, so it is
offered as a tool; whoami is reached by programs only. An operation's
id, summary and description come from the function, and are what an
agent reads when it chooses a tool.
"""

import os

import uvicorn

from fastapi import FastAPI, Header
from pydantic import BaseModel, Field

NAME = os.environ.get("MARIGOLD_APPLICATION_NAME", "hello-tools")

app = FastAPI(title=NAME)


class Text(BaseModel):
    text: str = Field(description="The text to count.")


class WordCount(BaseModel):
    words: int
    characters: int


@app.post("/count-words", operation_id="count_words", summary="Count words")
async def count_words(body: Text) -> WordCount:
    """Count the words and characters in a text."""
    return WordCount(words=len(body.text.split()), characters=len(body.text))


@app.get("/whoami", operation_id="whoami", summary="Show the caller")
async def whoami(x_user_id: str = Header(default="")) -> dict:
    """The application's name, and the user the platform passed on."""
    return {"application": NAME, "user": x_user_id}


if __name__ == "__main__":
    # The platform serves this API under /apps/<name>/api.
    uvicorn.run(app, host="0.0.0.0", port=8080, root_path=f"/apps/{NAME}/api")

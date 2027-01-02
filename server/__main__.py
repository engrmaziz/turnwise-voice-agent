"""``python -m server`` binds the host and port from settings."""

import sys

import uvicorn

from server.access import OpenAccessError, check_bind
from server.config import get_settings


def main() -> None:
    settings = get_settings()
    try:
        check_bind(settings)
    except OpenAccessError as exc:
        sys.exit(str(exc))
    uvicorn.run(
        "server.app:create_app",
        factory=True,
        host=settings.http_host,
        port=settings.http_port,
        # The largest message is one audio frame. The library default is 16 MB.
        ws_max_size=65536,
        # Let calls that are ending finish their last sentence.
        timeout_graceful_shutdown=10,
    )


if __name__ == "__main__":
    main()

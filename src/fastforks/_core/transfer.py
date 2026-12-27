"""The HTTP side of weight downloads: the redirect rule, and transfers that survive a dropped connection.

Apart from `fastforks._core.files`: only a download imports `urllib.request`.
"""

from __future__ import annotations

import http
import logging
import time
import urllib.error
import urllib.request
from http.client import HTTPException
from typing import IO, TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from http.client import HTTPMessage

__all__ = ["Download", "HttpsRedirects"]

log = logging.getLogger(__name__)

RETRY_WAIT_S = (1.0, 4.0, 15.0)  # pauses before a transfer without progress is tried again
BUSY = (429, 500, 502, 503, 504)  # HTTP answers worth another try


class HttpsRedirects(urllib.request.HTTPRedirectHandler):
    """Follows redirects, but never from `https://` to another scheme."""

    def redirect_request(  # noqa: PLR0913, PLR0917 - urllib API
        self, req: urllib.request.Request, fp: IO[bytes], code: int, msg: str, headers: HTTPMessage, newurl: str
    ) -> urllib.request.Request | None:
        if req.full_url.startswith("https://") and not newurl.startswith("https://"):
            raise urllib.error.HTTPError(req.full_url, code, f"redirect from https to {newurl!r} refused", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class Download:
    """The file at `url` as a stream: a dropped connection is resumed where it stopped, a busy server asked again.

    Args:
        url: For messages.
        get: Opens the file from a byte offset on (servers may ignore the offset).

    Attributes:
        size: The file's `Content-Length` (for the progress of a file without a recorded size), None if not sent.
    """

    def __init__(self, url: str, get: Callable[[int], IO[bytes]]) -> None:
        self.url, self.get = url, get
        self.pos = self.skip = 0  # bytes returned, and bytes to drop from a server that starts over
        self.waits = list(RETRY_WAIT_S)
        self.resp = self._open()
        length = getattr(self.resp, "headers", {}).get("Content-Length")
        self.size = int(length) if length and length.isdigit() else None

    def _open(self) -> IO[bytes]:
        while True:
            try:
                resp = self.get(self.pos)
            except urllib.error.HTTPError as e:
                # The error holds its response (also one ending a redirect chain) open; the exception often lives on in
                # a reference cycle (a skipped test, the mirror fallback), and gc may then finalize the socket first:
                # "ResourceWarning: unclosed <ssl.SSLSocket [closed]>". Redirect responses are closed by urllib itself.
                e.close()
                if e.code not in BUSY:
                    raise
                self._pause(e)
            except urllib.error.URLError as e:
                if not self.pos:  # no such host or no network: say so at once
                    raise
                self._pause(e)
            except (OSError, HTTPException) as e:  # hung up before the answer
                self._pause(e)
            else:
                self.skip = 0 if getattr(resp, "status", None) == http.HTTPStatus.PARTIAL_CONTENT else self.pos
                return resp

    def _pause(self, e: Exception) -> None:
        """Wait before the next try.

        Raises:
            OSError: `e`, after the last try.
        """
        if not self.waits:
            if isinstance(e, OSError):
                raise e
            msg = f"{type(e).__name__}: {e}"
            raise OSError(msg) from e
        wait = self.waits.pop(0)
        log.warning("download of %s: %s; trying again in %g s", self.url, e, wait)
        time.sleep(wait)

    def read(self, n: int) -> bytes:
        """The next bytes, at most `n`; empty at the end of the file."""
        while True:
            try:
                chunk = self.resp.read(n)
            except (OSError, HTTPException) as e:
                error = e
            else:
                dropped = min(self.skip, len(chunk))
                self.skip -= dropped
                if len(chunk) > dropped:
                    self.pos += len(chunk) - dropped
                    self.waits = list(RETRY_WAIT_S)
                    return chunk[dropped:]
                if chunk:
                    continue
                if self.size is None or self.pos >= self.size:
                    return b""
                error = OSError(f"connection closed after {self.pos} of {self.size} bytes")
            self.close()
            self._pause(error)
            self.resp = self._open()

    def close(self) -> None:
        self.resp.close()

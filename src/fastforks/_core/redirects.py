"""The redirect rule of weight downloads, apart from `fastforks._core.files`: only a download imports urllib.request."""

from __future__ import annotations

import urllib.error
import urllib.request
from typing import IO, TYPE_CHECKING

if TYPE_CHECKING:
    from http.client import HTTPMessage

__all__ = ["HttpsRedirects"]


class HttpsRedirects(urllib.request.HTTPRedirectHandler):
    """Follows redirects, but never from `https://` to another scheme."""

    def redirect_request(  # noqa: PLR0913, PLR0917 - urllib API
        self, req: urllib.request.Request, fp: IO[bytes], code: int, msg: str, headers: HTTPMessage, newurl: str
    ) -> urllib.request.Request | None:
        if req.full_url.startswith("https://") and not newurl.startswith("https://"):
            raise urllib.error.HTTPError(req.full_url, code, f"redirect from https to {newurl!r} refused", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)

# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""The name of the chosen video. It is kept with the job on this PC, to tell jobs and saved files apart."""
from __future__ import annotations

import re
import unicodedata
from urllib.parse import quote, unquote, urlsplit

LONGEST = 120
VIDEO = re.compile(r"\.(mp4|m4v|mov|qt|webm|mkv|og[gmv]|avi|mpe?g|m?ts|3gp)$", re.I)


def clean(name):
    """A name without its folder, its ending and what Windows allows in no file name. None when nothing is left."""
    if not isinstance(name, str):
        return None
    name = " ".join(re.split(r"[/\\]", unicodedata.normalize("NFC", name))[-1].split())
    # Category C: control characters, marks that turn the text around or cannot be seen, halves of a character.
    name = "".join(c for c in name if unicodedata.category(c)[0] != "C" and c not in '<>:"|?*\ufffd')
    return VIDEO.sub("", name).strip(". ")[:LONGEST].rstrip(". ") or None


def from_url(url):
    """The last part of the path. Never the host or the query, which can hold a key."""
    try:
        path = urlsplit(url).path
    except ValueError:
        return None
    return clean(unquote(path, errors="replace").rstrip("/"))


def saved(name, file):
    """What a result is called on the user's disk. Linux and macOS count the name in bytes, up to 255."""
    return name.encode()[:254 - len(file)].decode(errors="ignore") + "_" + file if name else file


def header(file):
    """Content-Disposition. Only the second form can hold letters outside ASCII, and every current browser reads it."""
    plain = "".join(c for c in file if " " <= c <= "~")
    return f"attachment; filename=\"{plain}\"; filename*=UTF-8''{quote(file, safe='')}"

# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Release gate. Scan the checkout, exact source archive and optional reachable Git history."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RECORD = "tools/public-files.json"
BINARY = {"assets/mannequin/mannequin.blend": b"BLENDER", "assets/mannequin/mannequin.fbx": b"Kaydara FBX Binary",
          "assets/mannequin/mannequin_hands.blend": b"BLENDER", "assets/mannequin/mannequin_hands.fbx": b"Kaydara FBX Binary"}
# The pictures of the room behind the mannequin, worked out by tools/make_room.py.
KNOWN = {**BINARY, **{f"assets/room/{name}.jpg": b"\xff\xd8\xff" for name in ("ceiling", "front", "left", "right", "sweep")}}
# Reviewed files that were deleted since. The Git history still holds them, and their contents are still scanned there.
DELETED = {"web/sample.js", "assets/mannequin/face.py", "assets/mannequin/make_mannequin.py"}
# Result videos for the project page. They keep their source licenses and stay out of the source zip.
MEDIA = re.compile(r"docs/media/[a-z0-9]+(?:-[a-z0-9]+)*\.(?:mp4|webp)")
PICTURE_LIMIT, MEDIA_LIMIT = 5_000_000, 25_000_000
# Any other file, and the four files of the mannequin, which hold the pictures of its skin and its clothes.
FILE_LIMIT, MODEL_LIMIT = 10 * 1024 ** 2, 48 * 1024 ** 2
# Allowed children of the MP4 boxes that can describe the movie, such as the encoder name.
MOVIE_BOXES = {b"moov": {b"mvhd", b"trak", b"udta"}, b"udta": {b"meta"}, b"meta": {b"hdlr", b"ilst"},
               b"ilst": {b"\xa9too"}}
EMAIL = re.compile(r"[\w.!#$%&'*+/=?^{}|~-]+@[\w.-]+\.[A-Za-z]{2,}", re.ASCII)
PRIVATE = re.compile(
    r"(?<![\w.])(?:(?:10|100)\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01])|169\.254)"
    r"(?:\.\d{1,3}){2}(?![\d.])|(?<!\w)(?:f[cd][0-9a-f]{2}|fe[89ab][0-9a-f]):[0-9a-f:]*:", re.I)
PERSONAL = re.compile(r"(?<![a-z0-9])(?:[A-Za-z]:[\\/]+(?=[\w. ~-])|"
                      r"[/\\](?:users|home|mnt|media|volumes|private/var|root|tmp)[\\/]+[\w.-]+|"
                      r"\\\\[a-zA-Z0-9_.-]+\\[\w$.-]+|file:///[a-z]:|(?:[\w.-]+\.)+ts\.net\b)", re.I)
# The packed numbers of a model spell a drive and a slash about once a megabyte. In a binary file
# that is a path only when five more characters of one follow, as in the Windows home folder.
CHANCE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]+(?![\\/\w. ~-]{5})", re.ASCII)
SECRETS = [
    re.compile(r"\b(?:gh[porsu]_|github_pat_|hf_|xox[baprs]-|sk-(?:proj-)?|AKIA|ASIA|AIza|glpat-)[\w-]{12,}"),
    re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"),
    re.compile(r"(?i)\b(?:bearer|authorization\s*:\s*basic)\s+[A-Za-z0-9+/._-]{12,}"),
    re.compile(r"(?i)\b(?:[\w-]*token|password|passwd|api[_-]?key|[\w-]*secret|access[_-]?key)"
               r"""["']?\s*[:=]\s*["'][^\s"'{}]{6,}["']"""),
    re.compile(r"(?im)^\s*(?:export\s+)?(?:[\w-]*token|password|passwd|api[_-]?key|[\w-]*secret)"
               r"\s*=\s*[\w+./=-]{12,}\s*$"),
    re.compile(r"(?i)https?://[^/\s@]+:[^/\s@]+@|[?&](?:signature|token|api_key|x-amz-signature)=[\w%+-]+"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
]
FORBIDDEN = re.compile(r"(?i)(?:^|/)(?:\.env(?:\.|$)|\.git/|config\.owner|work/|\.venv/|"
                       r"mhr_(?:rig|face)\.json|[^/]+\.(?:pt|ckpt|safetensors|task|pem|pfx|key|npz|mp4|blend1)$)")


def findings(text: str) -> set[str]:
    issues = set()
    if PERSONAL.search(text):
        issues.add("path")
    # The pinned Windows cuRAND release has four numeric version components.
    if PRIVATE.search(re.sub(r"(?im)^\s*[\x22']?nvidia-curand==\d+\.\d+\.\d+\.\d+(?=[.*\s])", "", text)):
        issues.add("private-address")
    if any(m.group().lower().split("@")[-1] != "users.noreply.github.com" for m in EMAIL.finditer(text)):
        issues.add("email")
    if any(expr.search(text) for expr in SECRETS):
        issues.add("credential")
    return issues


def is_media(name: str) -> bool:
    return MEDIA.fullmatch(name) is not None


def boxes(data, start, end):
    while start < end:
        size, kind, head = int.from_bytes(data[start:start + 4], "big"), data[start + 4:start + 8], 8
        if size == 1:
            size, head = int.from_bytes(data[start + 8:start + 16], "big"), 16
        if size < head or start + size > end:
            raise ValueError("box")
        yield kind, start + head, start + size
        start += size


def mp4_texts(data):
    """Refuse unexpected containers and tags. Return the text worth scanning."""
    def movie(kind, start, end):
        if kind in MOVIE_BOXES:
            for child, body, stop in boxes(data, start + (4 if kind == b"meta" else 0), end):
                if child not in MOVIE_BOXES[kind]:
                    raise ValueError("tag")
                movie(child, body, stop)
        elif kind in (b"trak", b"mdia", b"minf", b"stbl"):
            for child, body, stop in boxes(data, start, end):
                if child in (b"udta", b"meta", b"uuid"):
                    raise ValueError("tag")
                movie(child, body, stop)

    top = list(boxes(data, 0, len(data)))
    kinds = [kind for kind, _, _ in top]
    if kinds[:1] != [b"ftyp"] or set(kinds) - {b"ftyp", b"moov", b"mdat", b"free"} or kinds.count(b"moov") != 1:
        raise ValueError("layout")
    texts = []
    for kind, body, stop in top:
        if kind == b"moov":
            movie(kind, body, stop)
        # Compressed picture data holds short printable runs by chance, so require long ones there.
        shortest = 32 if kind == b"mdat" else 4
        texts += [m.group().decode("ascii") for m in re.finditer(rb"[\x20-\x7e]{%d,}" % shortest, data[body:stop])]
    return texts


def webp_texts(data):
    """Refuse metadata chunks (EXIF, XMP, color profile) and trailing bytes. Pictures carry no text."""
    def chunks(start, end, allowed):
        while start < end:
            kind, size = data[start:start + 4], int.from_bytes(data[start + 4:start + 8], "little")
            if kind not in allowed or start + 8 + size > end:
                raise ValueError("chunk")
            if kind == b"ANMF":
                chunks(start + 24, start + 8 + size, {b"ALPH", b"VP8 ", b"VP8L"})
            start += 8 + size + (size & 1)
        if start != end:
            raise ValueError("chunk")

    if data[:4] != b"RIFF" or data[8:12] != b"WEBP" or int.from_bytes(data[4:8], "little") != len(data) - 8:
        raise ValueError("layout")
    chunks(12, len(data), {b"VP8X", b"ANIM", b"ANMF", b"VP8 ", b"VP8L", b"ALPH"})
    return []


def scan(name: str, data: bytes) -> set[str]:
    issues = findings(name)
    if is_media(name):
        try:
            texts = mp4_texts(data) if name.endswith(".mp4") else webp_texts(data)
        except ValueError:
            return issues | {"bad-media"}
        for text in texts:
            issues.update(findings(text))
        return issues
    if FORBIDDEN.search(name):
        issues.add("forbidden-file")
    if name in KNOWN or b"\0" in data:
        if name not in KNOWN or not data.startswith(KNOWN[name]):
            issues.add("unknown-binary")
        # Published BLEND is uncompressed. Reject a replacement compressed file.
        # Inspect printable byte strings and both alignments of wide strings.
        for pattern in (rb"[\x20-\x7e]{4,}", rb"(?:[\x20-\x7e]\x00){4,}", rb"(?:\x00[\x20-\x7e]){4,}"):
            for m in re.finditer(pattern, data):
                issues.update(findings(CHANCE.sub(" ", m.group().replace(b"\0", b"").decode("ascii"))))
        return issues
    try:
        issues.update(findings(data.decode("utf-8")))
    except UnicodeDecodeError:
        issues.add("encoding")
    return issues


def manifest(root=ROOT):
    file = root / RECORD
    if file.is_symlink() or not file.resolve().is_relative_to(root.resolve()):
        raise ValueError("unsafe manifest")
    pins = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(pins, dict) or RECORD in pins or not pins:
        raise ValueError("invalid manifest")
    for name, digest in pins.items():
        path = PurePosixPath(name)
        if (path.is_absolute() or path.as_posix() != name or "\\" in name or ":" in name
                or ".." in path.parts or ".git" in path.parts or not re.fullmatch("[0-9a-f]{64}", digest)):
            raise ValueError("invalid entry")
    return pins


def listed_file(root, name):
    p = root / name
    limit = MODEL_LIMIT if name in BINARY else FILE_LIMIT
    if p.is_symlink() or not p.is_file() or p.resolve() != root.resolve() / name or p.stat().st_size > limit:
        raise ValueError("unsafe path")
    return p.read_bytes()


def archive(root=ROOT):
    """Never pack Git data, work folders, cached models, result videos or arbitrary local edits."""
    pins = {name: digest for name, digest in manifest(root).items() if not is_media(name)}
    result = io.BytesIO()
    with zipfile.ZipFile(result, "w", compression=zipfile.ZIP_DEFLATED) as out:
        for name, expected in pins.items():
            data = listed_file(root, name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("stale source list")
            out.writestr(name, data)
        out.writestr(RECORD, canonical(pins))
    return result.getvalue()


def canonical(pins):
    return (json.dumps(pins, indent=2, sort_keys=True) + "\n").encode()


def checkout(root, pins, refresh=False):
    issues = []
    names = set()
    for p in root.rglob("*"):
        rel = p.relative_to(root)
        if rel.parts[0] == ".git":
            continue
        name = rel.as_posix()
        if p.is_symlink() or getattr(p, "is_junction", lambda: False)():
            issues.append((name, "link"))
            continue
        if p.is_dir():
            continue
        names.add(name)
        if name not in pins and name != RECORD:
            issues.append((name, "unlisted"))
            issues.extend((name, item) for item in findings(name))
            continue
        try:
            data = listed_file(root, name)
        except (ValueError, OSError):
            issues.append((name, "unsafe-file"))
            continue
        issues.extend((name, item) for item in scan(name, data))
        actual = hashlib.sha256(data).hexdigest()
        if name == RECORD:
            if not refresh and data != canonical(pins):
                issues.append((name, "noncanonical"))
        elif actual != pins[name]:
            if refresh and name not in KNOWN and not is_media(name):
                pins[name] = actual
            else:
                issues.append((name, "unreviewed-change"))
    issues.extend((name, "missing") for name in pins.keys() - names)
    media = {name: (root / name).stat().st_size for name in names if is_media(name)}
    issues.extend((name, "media-too-large") for name, size in media.items()
                  if name.endswith(".webp") and size > PICTURE_LIMIT)
    if sum(media.values()) > MEDIA_LIMIT:
        issues.append(("docs/media", "media-too-large"))
    if not issues and refresh:
        (root / RECORD).write_bytes(canonical(pins))
    return issues


def git_bytes(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL)


def history(pins):
    issues = []
    seen = set()
    commits = git_bytes("rev-list", "--all").decode().splitlines()
    for commit in commits:
        info = git_bytes("cat-file", "commit", commit).decode("utf-8", "replace")
        issues.extend((commit[:10], item) for item in findings(info))
        for record in git_bytes("ls-tree", "-rz", commit).split(b"\0"):
            if not record:
                continue
            meta, path = record.split(b"\t", 1)
            mode, kind, oid = meta.decode().split()
            name = path.decode("utf-8", "replace")
            if kind != "blob" or mode not in ("100644", "100755") or name not in {*pins, *DELETED, RECORD}:
                issues.append((name, "git-unlisted"))
                continue
            if (name, oid) not in seen:
                seen.add((name, oid))
                issues.extend((name, "git-" + item) for item in scan(name, git_bytes("cat-file", "blob", oid)))
    print(f"Git: {len(commits)} commits, {len(seen)} unique file revisions")
    return issues


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--refresh", action="store_true", help="Refresh reviewed, already listed text files")
    args = parser.parse_args()
    try:
        pins = manifest()
        issues = checkout(ROOT, pins, args.refresh)
        if args.history:
            issues += history(pins)
        if not issues:
            with zipfile.ZipFile(io.BytesIO(archive())) as zipped:
                for name in zipped.namelist():
                    issues.extend((name, "zip-" + item) for item in scan(name, zipped.read(name)))
    except (ValueError, OSError, subprocess.CalledProcessError, zipfile.BadZipFile, TypeError):
        print("Could not validate release files.", file=sys.stderr)
        return 1
    for name, tag in sorted(issues):
        label = name if not findings(name) else "<redacted>"
        print(f"{tag}: {label}")
    print(f"Release: {len(pins)+1} files, {len(KNOWN)} binaries, {sum(map(is_media, pins))} result videos, "
          f"{len(issues)} findings")
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())

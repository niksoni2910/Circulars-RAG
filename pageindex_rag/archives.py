"""PDFs from zip downloads.

Some NPCI circulars are published as a zip file: the circular and its annexures or
user manual, sometimes in a folder or in a further zip inside. Each PDF inside is
indexed as a document of its own, named after the download so its circular number
and financial year can still be read from the name.

Downloads are untrusted: names inside the zip are never used as paths (only a
cleaned file name is), sizes are capped, and nested zips are read in memory.
"""

import hashlib
import io
import json
import logging
import re
import shutil
import zipfile
from pathlib import Path, PurePosixPath
from typing import List, Tuple

logger = logging.getLogger(__name__)

MAX_MEMBER_BYTES = 200 * 1024 * 1024
MAX_TOTAL_BYTES = 500 * 1024 * 1024
MAX_NESTING = 3
NAME_SEPARATOR = " - "
# Unpacked file names are kept to about this length, so full paths stay under
# the Windows limit of 260 characters. A long download name is shortened first,
# keeping its manifest id ("_667"), so the PDF names inside stay whole.
MAX_NAME_CHARS = 140
MAX_PREFIX_CHARS = 70
_STAMP_FILE = ".unpacked.json"


def is_archive(path: Path) -> bool:
    return path.suffix.lower() == ".zip"


def _prefix(archive: Path) -> str:
    stem = archive.stem
    if len(stem) <= MAX_PREFIX_CHARS:
        return stem
    record_id = re.search(r"_\d+$", stem)
    suffix = record_id.group(0) if record_id else ""
    return stem[: MAX_PREFIX_CHARS - len(suffix) - 1].rstrip(" -_") + "~" + suffix


def unpacked_name(archive: Path, member_name: str) -> str:
    """File name for a PDF taken from an archive: "<download name> - <PDF name>.pdf"."""
    stem = PurePosixPath(member_name.replace("\\", "/")).stem
    stem = re.sub(r"[^\w\-. ()&,]+", " ", stem)
    stem = re.sub(r"\s+", " ", stem).strip(" .") or "document"
    prefix = _prefix(archive)
    room = MAX_NAME_CHARS - len(prefix) - len(NAME_SEPARATOR) - len(".pdf")
    return f"{prefix}{NAME_SEPARATOR}{stem[:room].rstrip(' .')}.pdf"


def name_inside(filename: str, archive_name: str) -> str:
    """The PDF's own name, without the download name added by unpacked_name."""
    prefix = f"{_prefix(Path(archive_name))}{NAME_SEPARATOR}"
    name = filename[len(prefix):] if filename.startswith(prefix) else filename
    return re.sub(r"\.pdf$", "", name, flags=re.IGNORECASE)


def belongs_to_archive(filename: str, archive: Path) -> bool:
    """True if filename is a PDF unpacked from this archive."""
    return filename.startswith(f"{_prefix(archive)}{NAME_SEPARATOR}")


def _read_pdfs(source, depth: int, budget: List[int]) -> List[Tuple[str, bytes]]:
    """(member name, bytes) of every PDF in a zip, including zips inside it."""
    found: List[Tuple[str, bytes]] = []
    with zipfile.ZipFile(source) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = info.filename.lower()
            if not (name.endswith(".pdf") or name.endswith(".zip")):
                continue
            if info.file_size > MAX_MEMBER_BYTES or info.file_size > budget[0]:
                logger.warning("Skipping %s: too large to unpack (%d bytes)", info.filename, info.file_size)
                continue
            data = archive.read(info)
            budget[0] -= len(data)
            if name.endswith(".pdf"):
                found.append((info.filename, data))
            elif depth < MAX_NESTING:
                found.extend(_read_pdfs(io.BytesIO(data), depth + 1, budget))
            else:
                logger.warning("Skipping %s: zips nested too deep", info.filename)
    return found


def unpack_pdfs(archive: Path, dest_root: Path) -> List[Path]:
    """Write the PDFs inside archive to a folder of their own under dest_root and return their paths.

    The result is reused while the archive's size and modification time are
    unchanged. PDFs with identical content are written once.
    """
    # A short folder name keeps paths under the Windows limit of 260 characters.
    slug = re.sub(r"[^A-Za-z0-9]+", "_", archive.stem).strip("_")[:24].rstrip("_")
    dest = dest_root / f"{slug}_{hashlib.sha1(archive.name.encode('utf-8')).hexdigest()[:8]}"
    stat = archive.stat()
    stamp = {"source": archive.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    stamp_path = dest / _STAMP_FILE
    if stamp_path.is_file():
        try:
            saved = json.loads(stamp_path.read_text(encoding="utf-8"))
            files = [dest / name for name in saved.get("files", [])]
            if {k: saved.get(k) for k in stamp} == stamp and all(f.is_file() for f in files):
                return files
        except (OSError, ValueError):
            pass

    members = _read_pdfs(archive, depth=1, budget=[MAX_TOTAL_BYTES])
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    written: List[Path] = []
    seen_content = set()
    for member_name, data in sorted(members, key=lambda item: item[0].lower()):
        digest = hashlib.sha1(data).hexdigest()
        if digest in seen_content:
            continue
        seen_content.add(digest)
        target = dest / unpacked_name(archive, member_name)
        counter = 2
        while target in written:
            target = target.with_name(f"{target.stem} ({counter}).pdf")
            counter += 1
        target.write_bytes(data)
        written.append(target)
    stamp_path.write_text(json.dumps({**stamp, "files": [p.name for p in written]}, indent=2), encoding="utf-8")
    return written

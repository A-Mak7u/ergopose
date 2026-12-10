"""Read exact ZIP members from the official Zenodo file endpoint.

The ZIP central directory and member CRC validate structure and extracted
contents. A range-based extraction cannot verify the entire archive's MD5.
"""
import argparse
import json
import os
import random
import re
import shutil
import time
from email.utils import parsedate_to_datetime
from io import RawIOBase
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import ZipFile


class ZenodoFile(RawIOBase):
    def __init__(self, record, filename):
        super().__init__()
        self.url = f"https://zenodo.org/records/{int(record)}/files/{quote(filename, safe='')}?download=1"
        self.size = None
        self.offset = 0
        self.cache_offset = 0
        self.cache = self._fetch(0, 1)

    def _fetch(self, start, stop):
        request = Request(
            f"{self.url}&start={start}&stop={stop}",
            headers={"Range": f"bytes={start}-{stop-1}", "Accept-Encoding": "identity",
                     "User-Agent": "ErgoPose research file retrieval/1.0"},
        )
        for attempt in range(4):
            try:
                with urlopen(request, timeout=30) as response:
                    actual = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if response.status != 206 or not actual:
                        raise OSError(f"Expected a partial response for range {start}:{stop}")
                    first, last, size = map(int, actual.groups())
                    if (first, last+1) != (start, stop) or (self.size is not None and self.size != size):
                        raise OSError(f"Unexpected Content-Range: {actual[0]}")
                    contents = response.read(stop-start+1)
                    if len(contents) != stop-start:
                        raise OSError(f"Truncated data for range {start}:{stop}")
                    self.size = size
                    return contents
            except (HTTPError, URLError, TimeoutError) as exc:
                if attempt == 3 or (isinstance(exc, HTTPError) and exc.code not in {429, 500, 502, 503, 504}):
                    raise
                server_delay = 0.0
                if isinstance(exc, HTTPError):
                    retry_after = exc.headers.get("Retry-After", "") if exc.headers else ""
                    if exc.code == 429:
                        server_delay = 60.0
                    if retry_after.isdecimal():
                        server_delay = int(retry_after)
                    elif retry_after:
                        try:
                            server_delay = parsedate_to_datetime(retry_after).timestamp() - time.time()
                        except (ValueError, OverflowError):
                            pass
                time.sleep(max(2**attempt, server_delay) + random.uniform(0, 1))
        raise RuntimeError("Unreachable retry state")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=os.SEEK_SET):
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self.offset, os.SEEK_END: self.size}[whence]
        new_offset = base + offset
        if new_offset < 0:
            raise ValueError("Negative stream position")
        self.offset = new_offset
        return new_offset

    def read(self, size=-1):
        start = self.offset
        stop = self.size if size < 0 else min(self.size, start+size)
        if stop <= start:
            return b""
        if not (self.cache_offset <= start and stop <= self.cache_offset + len(self.cache)):
            self.cache_offset = start
            self.cache = self._fetch(start, min(self.size, max(stop, start + 65536)))
        self.offset = stop
        return self.cache[start-self.cache_offset:stop-self.cache_offset]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=int)
    parser.add_argument("archive")
    parser.add_argument("--member", action="append", default=[], help="Exact member path")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    if bool(args.member) != bool(args.out_dir):
        parser.error("--member and --out-dir are required together")
    with ZenodoFile(args.record, args.archive) as stream, ZipFile(stream) as archive:
        if not args.member:
            print(json.dumps([{"member": info.filename, "compressed_size": info.compress_size,
                               "bytes": info.file_size, "crc32": f"{info.CRC:08x}"} for info in archive.infolist()
                              if not info.is_dir()], ensure_ascii=False, indent=2))
            return
        args.out_dir.mkdir(parents=True, exist_ok=True)
        seen = set()
        for member in args.member:
            filename = Path(member).name
            if filename in seen or not filename or filename in {".", ".."}:
                raise ValueError(f"Unsafe or duplicate destination name for {member!r}")
            seen.add(filename)
            dest = args.out_dir / filename
            temporary = dest.with_name(dest.name + ".partial")
            try:
                with archive.open(member) as source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1 << 20)
                temporary.replace(dest)
            finally:
                temporary.unlink(missing_ok=True)
            print(dest)


if __name__ == "__main__":
    main()

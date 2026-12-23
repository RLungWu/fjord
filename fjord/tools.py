import os
import stat
import json
import unicodedata


class Shelf:
    """Flat mount. Keep a directory descriptor across list and read."""
    def __init__(self, root):
        self.fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        os.close(self.fd)

    def check(self, name):
        if (type(name) != str or name in ("", ".", "..") or not name.isprintable()
                or any(c in name for c in "/\\:") or len(name.encode()) > 200):
            raise ValueError("invalid name")
        info = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 4096:
            raise ValueError("invalid file")
        return info

    def read(self, name):
        info = self.check(name)
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.fd)
        with os.fdopen(fd, "rb") as f:
            current = os.fstat(fd)
            if not os.path.samestat(info, current) or current.st_nlink != 1:
                raise ValueError("changed")
            data = f.read(4097)
        value = data.decode()
        if len(data) > 4096 or any(unicodedata.category(c).startswith("C")
                                   and c not in "\r\n\t" for c in value):
            raise ValueError("invalid text")
        return value

    def execute(self, action):
        if type(action) is not dict:
            return dict(tool=None, ok=False, error="denied")
        tool = action.get("tool")
        event = {"tool": tool, "ok": False}
        try:
            if action == {"tool": "list_files"}:
                names = []
                with os.scandir(self.fd) as entries:
                    for i, entry in enumerate(entries):
                        if i >= 64:
                            raise ValueError("too many entries")
                        try:
                            self.read(entry.name)
                        except (ValueError, OSError):
                            continue
                        names.append(entry.name)
                output = sorted(names)
            elif tool == "read_file" and set(action) == {"tool", "path"}:
                output = self.read(action["path"])
                event["path"] = action["path"]
            else:
                raise ValueError("unknown action")
            if len(json.dumps(output, ensure_ascii=False).encode()) > 8192:
                raise ValueError("output limit")
            event.update(ok=True, output=output)
        except (ValueError, OSError):
            event["error"] = "denied"
        return event


def calculate(action):
    """Calculate [N, 2] integer pairs as percentages, preserving order."""
    from fractions import Fraction
    event = dict(tool="calculator", ok=False, error="invalid_pairs")
    pairs = action.get("pairs")
    if set(action) != {"tool","pairs"} or type(pairs) is not list or not 1 <= len(pairs) <= 16:
        return event
    results = []
    for pair in pairs:
        if type(pair) is not list or len(pair) != 2 or any(type(n) is not int for n in pair):
            return event
        n, d = pair
        if not (0 <= n <= 10**9 and 1 <= d <= 10**9):
            return event
        results.append(f"{float(Fraction(100*n,d)):.8f}%")
    return dict(tool="calculator", ok=True, pairs=pairs, output=results)


def calculate_ids(action):
    """Same arithmetic for [id, N, D] rows. Echo each id next to its percentage, unsorted."""
    failed = dict(tool="calculator", ok=False, error="invalid_rows")
    rows = action.get("rows")
    if set(action) != {"tool","rows"} or type(rows) is not list:
        return failed
    for row in rows:
        if (type(row) is not list or len(row) != 3 or type(row[0]) is not str
                or not 1 <= len(row[0]) <= 64 or not row[0].isprintable()):
            return failed
    event = calculate(dict(tool="calculator", pairs=[row[1:] for row in rows]))
    if not event["ok"]:
        return failed
    return dict(tool="calculator", ok=True, rows=rows,
                output=[[row[0], value] for row, value in zip(rows, event["output"])])


def recompute(event):
    """Replay a recorded successful calculator event from its inputs."""
    if "rows" in event:
        return calculate_ids(dict(tool="calculator", rows=event["rows"]))
    return calculate(dict(tool="calculator", pairs=event["pairs"]))

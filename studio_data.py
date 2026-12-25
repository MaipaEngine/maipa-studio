"""Local-only conversation discovery and deterministic holdout creation."""
import json
import random
import re
from pathlib import Path


def _discover(root):
    # Don't walk model outputs, backups, environments, or external symlinks.
    seen = set()
    for folder in (root, root / "data", root / "datasets"):
        if folder.is_symlink() or not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if (path.is_symlink() or path.name.startswith((".", "original_", "before_"))
                    or path.suffix.lower() not in {".json", ".jsonl", ".txt"}
                    or path.stem.lower() in {"tokenizer", "config", "requirements", "license", "readme"}
                    or not path.is_file()):
                continue
            stat = path.stat()
            identity = stat.st_dev, stat.st_ino
            if identity not in seen:
                seen.add(identity)
                yield path


def _records(row):
    if isinstance(row, list):
        if len(row) == 2 and all(isinstance(v, str) for v in row):
            yield *row, False
        else:
            for item in row:
                yield from _records(item)
    if not isinstance(row, dict):
        return
    for q, a in (("request", "answer"), ("prompt", "completion"),
                 ("question", "answer"), ("prompt", "response"), ("instruction", "output")):
        if q in row and a in row:
            prompt = row[q]
            if q == "instruction" and isinstance(prompt, str) and isinstance(row.get("input"), str):
                prompt += "\n" + row["input"]
            yield prompt, row[a], row.get("taught") is True
            return
    turns = row.get("messages", row.get("conversations"))
    if not isinstance(turns, list):
        if isinstance(row.get("data"), list):
            yield from _records(row["data"])
        return
    pending = None
    for item in turns:
        if not isinstance(item, dict):
            pending = None
            continue
        role = item.get("role", item.get("from", item.get("user")))
        text = item.get("content", item.get("value", item.get("text")))
        if role in ("human", "user"):
            pending = text
        else:
            if pending and role in ("assistant", "gpt", "ai"):
                yield pending, text, False
            pending = None


def _read(path, max_chars):
    if path.suffix.lower() == ".jsonl":
        # Skip large request/answer records before parsing. Keep nested conversations.
        with path.open("rb") as f:
            for raw in f:
                if (len(raw) > 4 * max_chars + 128 and raw.startswith(b'{"request":')
                        and b'"taught"' not in raw):
                    continue
                try:
                    row = json.loads(raw)
                except (ValueError, UnicodeError):
                    continue
                yield from _records(row)
        return
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError("Convert large files to line-delimited JSON")
    text = path.read_text(encoding="utf-8-sig").strip()
    if text.startswith(("[", "{")) or path.suffix.lower() == ".json":
        yield from _records(json.loads(text))
    else:
        lines = (s.strip() for s in text.splitlines() if s.strip())
        for line in lines:
            match = re.fullmatch(r"user\s*:\s*(.+?)\s*\|\s*ai\s*:\s*(.+)", line, re.I)
            if match:
                yield *match.groups(), False
            else:
                yield line, next(lines, "").removesuffix(","), False


_FOLLOWUP = re.compile(
    r"^(?:continue(?: writing)?|go on|again|next|more|yes|no|ok(?:ay)?|"
    r"keep going|try again|another one|please continue|do it)(?: please)?[.!? ]*$", re.I)
_CONTEXT = re.compile(
    r"(?:my previous (?:response|answer)|the (?:above|previous) (?:text|example|code|answer)|"
    r"i provided you|in our previous|in this chat|^give me [0-9]+ more|^expand caption$|"
    r"^what about |^continue (?:the |from |writing)|^make it (?:longer|shorter))", re.I)
_BOILERPLATE = re.compile(
    r"(?:as an ai language model|please provide more context|could you please provide more|"
    r"i apologize for (?:the|any) (?:confusion|mistake)|please provide the text)", re.I)
_NOISE = re.compile(r"(.)\1{9,}|\x00|\ufffd|<\|(?:im_start|im_end|endoftext)\|>")
_SPACES = re.compile(r"\s+")


def _key(text):
    return _SPACES.sub(" ", text.casefold()).rstrip(" .!?")


def prepare(root: Path, params: int, report, remote=()):
    """Return independent training and validation tuples plus contributing paths."""
    root = Path(root)
    rng = random.Random(711)
    budget = min(100_000, max(5_000, 5_000 + params // 100))
    max_chars = 350 if params < 3_000_000 else 560 if params < 10_000_000 else 780
    pool = {}
    inputs = list(remote) + [(p,str(p.relative_to(root)),None) for p in _discover(root)]
    for path,source,limit in inputs:
        report(f"Reading {source}")
        try:
            for idx,(q,a,taught) in enumerate(_read(path,max_chars)):
                if limit is not None and idx>=limit:
                    break
                if not isinstance(q, str) or not isinstance(a, str):
                    continue
                if not taught and len(q) + len(a) > max_chars:
                    continue
                q, a = (v.replace("\u200b", "").replace("\r\n", "\n").strip() for v in (q,a))
                if not q or not a or _NOISE.search(q) or _NOISE.search(a):
                    continue
                if not taught and (_FOLLOWUP.fullmatch(q) or q == a):
                    continue
                if not taught and (_CONTEXT.search(q) or _BOILERPLATE.search(a[:200])):
                    continue
                k = _key(q) or q
                # Explicit /teach overrides win, then the original starter examples.
                rank = 2 if taught else (1 if path.name=="chat_words.txt" else .5 if limit else 0)
                if k not in pool or rank > pool[k][0] or taught:
                    pool[k] = (rank, q, a, source)
        except (OSError, ValueError, RecursionError) as exc:
            report(f"Skipped {source}: {exc}")

    rows = list(pool.values())
    rng.shuffle(rows)
    rows.sort(key=lambda row: -row[0])
    rows = rows[:max(budget, sum(r[0] == 2 for r in rows))]
    if len(rows) < 2:
        raise ValueError("Add at least two distinct conversational prompts in data/ or datasets/.")
    # Keep repeated template answers in a single partition. User corrections stay in training.
    groups = {}
    taught_answers = set()
    for rank, q, a, source in rows:
        answer = _key(a) or a
        groups.setdefault(answer, []).append((q,a))
        if rank == 2:
            taught_answers.add(answer)
    answers = list(groups)
    rng.shuffle(answers)
    limit = min(1024, max(1, len(rows)//20))
    train, val = [], []
    for answer in answers:
        group = groups[answer]
        if answer not in taught_answers and len(val) + len(group) <= limit:
            val.extend(group)
        else:
            train.extend(group)
    if not val:
        # Tiny or entirely taught corpora may have no answer-disjoint split.
        train = [(q,a) for _,q,a,_ in rows]
        if all(rank==2 for rank,*_ in rows):
            raise ValueError("Add a non-taught example for independent validation.")
        val = [train.pop()]
        report("Tiny corpus: holding out one prompt only")
    rng.shuffle(train)
    sources = sorted({row[3] for row in rows})
    report(f"Selected {len(train):,} training pairs and {len(val):,} validation pairs")
    return train, val, sources

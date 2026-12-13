"""In-browser Pyodide runner for the chatlog-cleaner static GitHub Pages demo."""

import inspect
import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from chatlog_cleaner import (
    _layout,
    load_chat,
    mask_pii,
    normalize_time,
    parse_messages,
    remove_system_messages,
    sort_messages,
)
from chatlog_cleaner import core


def sortable(value):
    """Only compare complete, valid timestamps already in canonical form."""
    try:
        return datetime.fromisoformat(value).isoformat(" ", "minutes") == value
    except (TypeError, ValueError):
        return False


def run_load_file(path):
    """Decode raw bytes from a file path via load_chat."""
    source = Path(path)
    if not source.is_file() or source.stat().st_size == 0:
        raise ValueError("请选择非空文件或粘贴原文。")
    lines = load_chat(source)
    return json.dumps(
        {
            "lines": lines,
            "output": json.dumps(lines, ensure_ascii=False, indent=2) + "\n",
        },
        ensure_ascii=False,
    )


def run_load_bytes(raw_bytes):
    """Decode raw uploaded bytes via load_chat without altering original bytes."""
    data = bytes(raw_bytes)
    if not data:
        raise ValueError("请选择非空文件或粘贴原文。")
    with TemporaryDirectory() as tmpdir:
        source = Path(tmpdir) / "input.txt"
        source.write_bytes(data)
        return run_load_file(source)


def run_parse(lines_json, mode="default"):
    """Run parse_messages in 'normalized' or 'default' (auto-route) mode."""
    lines = json.loads(lines_json)
    review = {"version": 10}
    messages = parse_messages(lines, mode=mode, review=review)
    return json.dumps(
        {
            "output": json.dumps(messages, ensure_ascii=False, indent=2) + "\n",
            "review_full": json.dumps(review, ensure_ascii=False, indent=2) + "\n",
            "review": review,
        },
        ensure_ascii=False,
    )


def run_finish(messages_json):
    """Run normalize_time -> sort_messages -> remove_system_messages -> mask_pii."""
    messages = json.loads(messages_json)
    for row in messages:
        try:
            row["time"] = normalize_time(row["time"])
        except ValueError:
            continue
    normalized_json = json.dumps(messages, ensure_ascii=False, indent=2) + "\n"

    ordered = bool(messages) and all(sortable(row.get("time")) for row in messages)
    if ordered:
        messages = sort_messages(messages)
        sorted_json = json.dumps(messages, ensure_ascii=False, indent=2) + "\n"
    else:
        sorted_json = None

    kept = remove_system_messages(messages)
    kept_ids = {id(message) for message in kept}
    removed = [message for message in messages if id(message) not in kept_ids]
    system_json = json.dumps(kept, ensure_ascii=False, indent=2) + "\n"
    removed_json = json.dumps(removed, ensure_ascii=False, indent=2) + "\n"

    output = []
    changed = pending = 0
    for row in kept:
        if row.get("status") and row.get("raw"):
            fields = ["", "", row["raw"]]
        else:
            fields = [row.get(key, "") for key in ("time", "speaker", "text")]
        time, speaker, text = masked = [mask_pii(value) for value in fields]
        changed += fields != masked
        pending += bool(row.get("status"))
        prefix = (f"[{time}] " if time else "") + (f"{speaker}: " if speaker else "")
        output.append(prefix + text)
    clean_text = "".join(line + "\n" for line in output)

    return json.dumps(
        {
            "ordered": ordered,
            "normalized": normalized_json,
            "sorted": sorted_json,
            "system": system_json,
            "removed": removed_json,
            "output": clean_text,
            "total": len(messages),
            "kept": len(kept),
            "uncertain": sum(bool(message.get("status")) for message in removed),
            "changed": changed,
            "pending": pending,
        },
        ensure_ascii=False,
    )


def get_sources():
    """Return real Python source snippets directly from the loaded modules."""
    core_src = inspect.getsource(core)
    mask_patterns = core_src[core_src.index("_EMAIL_RE = "):core_src.index("def load_chat(")]
    sys_block = core_src[
        core_src.index("SYSTEM_PATTERNS = ") : core_src.index("def remove_system_messages(")
    ] + inspect.getsource(core.remove_system_messages)

    parse_block = "\n\n".join(
        inspect.getsource(obj)
        for obj in (
            core.parse_messages,
            core._route_messages,
            core._physical_lines,
            _layout.infer_layout,
            _layout._candidates,
            _layout._score,
            _layout.Layout,
            _layout._shape,
        )
    )
    sort_block = "\n\n".join(inspect.getsource(obj) for obj in (sortable, core.sort_messages))
    pipeline_block = "\n\n".join(
        inspect.getsource(obj)
        for obj in (
            core.normalize_time,
            sortable,
            core.sort_messages,
            core.remove_system_messages,
            core.mask_pii,
            run_finish,
        )
    )
    return json.dumps(
        {
            "load_chat": inspect.getsource(core.load_chat),
            "parse_messages": parse_block,
            "normalize_time": inspect.getsource(core.normalize_time),
            "sort_messages": sort_block,
            "remove_system_messages": sys_block,
            "mask_pii": mask_patterns + inspect.getsource(core.mask_pii),
            "pipeline": pipeline_block,
        },
        ensure_ascii=False,
    )

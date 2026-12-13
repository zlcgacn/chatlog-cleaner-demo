"""In-browser Pyodide runner for the chatlog-cleaner static GitHub Pages demo."""

from contextlib import nullcontext
import inspect
import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from chatlog_cleaner import (
    _ai,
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


class _NeedCompletion(BaseException):
    def __init__(self, key, payload_json):
        self.key = key
        self.payload_json = payload_json


class _BrowserModelUnavailable(RuntimeError):
    pass


async def run_parse_async(lines_json, mode="default", js_infer=None):
    """Drive real chatlog_cleaner._ai asynchronously via browser LLM (WebLLM/WASM/API)."""
    if js_infer is None:
        return run_parse(lines_json, mode=mode)

    lines = json.loads(lines_json)
    cache = {}

    orig_exec = _ai.llama_executable
    orig_model = _ai.local_model_path
    orig_server = _ai.qwen_server
    orig_req = _ai.request_completion

    def patched_exec():
        return Path("browser-llm")

    def patched_model():
        return Path("browser-qwen")

    def patched_server(_exe, _weights):
        return nullcontext("browser://llm")

    def patched_req(_url, text, instructions=_ai.INSTRUCTIONS):
        key = (instructions, text)
        if key in cache:
            return cache[key]
        if instructions == _ai.INSTRUCTIONS:
            data = json.loads(text) if text.lstrip().startswith("{") else {"target": text}
            msgs = [{"role": "system", "content": instructions}]
            if data.get("examples"):
                msgs.extend(data["examples"])
            msgs.append({"role": "user", "content": data["target"]})
            kind = "rows"
            max_tokens = min(_ai.OUTPUT_TOKENS, 200 + len(data["target"].encode("utf8")))
        else:
            msgs = [
                {"role": "system", "content": instructions},
                {"role": "user", "content": text},
            ]
            kind = "yesno"
            max_tokens = 32
        payload = json.dumps({"kind": kind, "messages": msgs, "max_tokens": max_tokens}, ensure_ascii=False)
        raise _NeedCompletion(key, payload)

    _ai.llama_executable = patched_exec
    _ai.local_model_path = patched_model
    _ai.qwen_server = patched_server
    _ai.request_completion = patched_req
    try:
        while True:
            review = {"version": 10}
            try:
                messages = parse_messages(lines, mode=mode, review=review)
                break
            except _NeedCompletion as need:
                try:
                    reply_json = await js_infer(need.payload_json)
                    cache[need.key] = (str(reply_json), False)
                except Exception as exc:
                    if mode != "ai":
                        # Fall back cleanly to original ModelUnavailable behavior if browser model cannot run.
                        _ai.llama_executable = orig_exec
                        _ai.local_model_path = orig_model
                        _ai.qwen_server = orig_server
                        _ai.request_completion = orig_req
                        review = {"version": 10}
                        messages = parse_messages(lines, mode=mode, review=review)
                        review["browser_ai_error"] = str(exc)
                        break
                    raise
        return json.dumps(
            {
                "output": json.dumps(messages, ensure_ascii=False, indent=2) + "\n",
                "review_full": json.dumps(review, ensure_ascii=False, indent=2) + "\n",
                "review": review,
            },
            ensure_ascii=False,
        )
    finally:
        _ai.llama_executable = orig_exec
        _ai.local_model_path = orig_model
        _ai.qwen_server = orig_server
        _ai.request_completion = orig_req


def _rows(messages):
    return json.dumps(messages, ensure_ascii=False, indent=2) + "\n"


def run_normalize(messages_json):
    messages = json.loads(messages_json)
    for row in messages:
        try:
            row["time"] = normalize_time(row["time"])
        except ValueError:
            continue
    return json.dumps({"output": _rows(messages)})


def run_sort(messages_json):
    messages = json.loads(messages_json)
    ordered = bool(messages) and all(sortable(row.get("time")) for row in messages)
    if ordered:
        messages = sort_messages(messages)
    return json.dumps({"output": _rows(messages), "ordered": ordered})


def run_system(messages_json):
    messages = json.loads(messages_json)
    kept = remove_system_messages(messages)
    kept_ids = {id(message) for message in kept}
    removed = [message for message in messages if id(message) not in kept_ids]
    return json.dumps({
        "output": _rows(kept),
        "removed": _rows(removed),
        "total": len(messages),
        "kept": len(kept),
        "uncertain": sum(bool(message.get("status")) for message in removed),
    })


def run_mask(messages_json):
    kept = json.loads(messages_json)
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

    return json.dumps({"output": clean_text, "changed": changed, "pending": pending})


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
            run_normalize, run_sort, run_system, run_mask,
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

"""Core functions of chatlog_cleaner.

Input format:
    The parser learns recurring field boundaries from the input document.
    The project's writer uses one message per line, for example
    ``[2026-11-09 14:05] 민수: 안녕``.

Processing order:
    1. ``load_chat``: read the file into lines.
    2. ``parse_messages``: turn the lines into message dicts.
    3. ``normalize_time``: rewrite the ``time`` of every message.
    4. ``sort_messages``: sort by time. This step needs step 3 first,
       because times are compared as strings.
    5. ``remove_system_messages``: drop join and leave notices.
    6. ``mask_pii``: mask the ``text`` of every message.

Not provided yet:
    ``clean_chat(src, dst)``: runs steps 1 to 6 and writes the result
    to a new UTF-8 file in the input format, without changing the
    original file. ``normalize_time`` only raises ``ValueError`` and
    never skips anything itself. Skipping is the job of
    ``clean_chat``: when ``normalize_time`` raises ``ValueError`` for
    one message, ``clean_chat`` skips only that message and shows a
    warning, so that one bad line does not stop the whole file.

Out of scope:
    Masking names, addresses, and other personal data besides phone
    numbers and emails; translation; images and file attachments.
"""

import re
from datetime import datetime

from ._layout import infer_layout

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+82[-.\s]?0?|0)(?:1[016789]|2|[3-6][1-5]|70)"
    r"[-.\s]?\d{3,4}[-.\s]?\d{4}(?!\d)"
)


def load_chat(path):  # 读取
    """Read a chat log file and return its lines.

    The file is read as UTF-8 first. A byte order mark (BOM) at the
    start is removed. If the file is not valid UTF-8, it is read again
    as CP949.

    Args:
        path (str): Path to the chat log file. Encoded in UTF-8
            (with or without BOM) or CP949.

    Returns:
        list[str]: One string per line, without trailing newlines.
        ``\\n``, ``\\r\\n`` and ``\\r`` line endings are handled. Other
        characters, such as ``\\u2028``, stay inside the line. An empty
        file gives an empty list. The original file is not modified.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        UnicodeDecodeError: If the file is neither UTF-8 nor CP949.

    Note:
        The example below reads ``examples/chat.txt``. This file must be
        added to the repository together with the implementation, and
        its first line must be ``[2026-11-09 14:05] 민수: 안녕하세요``.

    Examples:
        >>> load_chat("examples/chat.txt")[0]
        '[2026-11-09 14:05] 민수: 안녕하세요'
    """
    with open(path, "rb") as f:
        data = f.read()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp949")
    # str.splitlines() would also break lines at characters such as
    # \u2028 or \x0c, which can appear inside a message. Only \r\n,
    # \n and \r end a line here.
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if lines[-1] == "":
        lines.pop()
    return lines


_KOREAN_DATE = re.compile(r"\d{4}년\s+\d{1,2}월\s+\d{1,2}일(?:\s+[월화수목금토일]요일)?")
_LINE_END = re.compile(r"\r\n|\r|\n")


def _strict_header(line):  # 旧版项目格式的消息头
    if not line.startswith("["):
        return None
    stamp, close, rest = line[1:].partition("]")
    if not close:
        return None
    speaker, separator, body = rest.partition(": ")
    return (stamp, speaker.strip(), body) if separator else (stamp, "", rest)


def _physical_lines(lines):  # 统一输入
    for item in (lines,) if isinstance(lines, str) else lines:
        if not isinstance(item, str):
            raise TypeError(f"each line must be str, not {type(item).__name__}")
        parts = _LINE_END.split(item)
        if len(parts) > 1 and parts[-1] == "":
            parts.pop()
        yield from parts


class _MessageBuffer:  # 暂存正在拼的消息
    """Track whether continuations have a current message to attach to."""

    def __init__(self):
        self.messages = []
        self.current = None
        self.parts = []

    def flush(self):
        if self.current is not None:
            self.current["text"] = "\n".join(self.parts).strip()
            self.messages.append(self.current)
        self.current = None
        self.parts = []

    def start(self, stamp, speaker, body):
        self.flush()
        self.current = {"time": stamp, "speaker": speaker}
        self.parts = [body]


def _parse_strict(lines):  # 旧版项目格式的主循环
    buffer = _MessageBuffer()
    for line in lines:
        if not line.strip() or _KOREAN_DATE.fullmatch(line.strip(" -\t")):
            continue
        fields = _strict_header(line)
        if fields is not None:
            buffer.start(*fields)
        elif buffer.current is not None:
            buffer.parts.append(line)
    buffer.flush()
    return buffer.messages


def _route_messages(lines, force_ai, review, progress):
    """Fit one layout per input. Adjacent matches are context, not AI targets."""
    layout = None if force_ai else infer_layout(lines)
    direct = [layout.extract(line) if layout and line.strip() else None for line in lines]
    if any(row is None and line.strip() for row, line in zip(direct, lines)):
        from ._ai import parse_ai_messages

        return parse_ai_messages(
            lines, direct=None if force_ai else direct, review=review, progress=progress
        )
    rows = [row for row in direct if row is not None]
    if review is not None:
        review.update(
            source_line_count=len(lines),
            normalized_count=len(rows),
            ai_line_count=0,
            fallback_count=0,
            batches=0,
            verified_count=len(rows),
            unconfirmed_count=0,
            issues=[],
            sources=[
                {"route": "normalized", "lines": [i]}
                for i, row in enumerate(direct, 1)
                if row is not None
            ],
        )
    if progress is not None:
        progress(len(lines), len(lines))
    return rows


def parse_messages(lines, *, mode="default", review=None, progress=None):
    """Infer the document's layout and extract messages in source order.

    The default and normalized modes share the same routing. Repeated
    separators, numeric structure and speaker recurrence are estimated
    anew for each document. Matching lines bypass the model. Nonblank
    lines without a matching layout go to the local model. Neighbouring
    text can help resolve continuations. If no layout can be established,
    every nonblank line needs inference. Without an installed runtime or
    weights, automatic modes keep unresolved nonblank lines verbatim
    with status, raw and source_lines. A structural match cannot
    guarantee the semantic correctness of a field.

    Args:
        lines (str | Iterable[str]): Chat text or lines from load_chat.
        mode (str): "default" or "normalized" for document inference,
            "ai" for explicit full-document model review.
        review (dict | None): Optional routing counts and source references.
        progress: Optional callback receiving completed and total physical lines.

    Returns:
        list[dict]: Messages containing time, speaker and text. Unconfirmed
        rows include status, raw and source_lines. An empty speaker alone
        does not confirm a notice. is_system marks independently checked notices.
        The extracted time is not converted to a different format.

    Raises:
        TypeError: If an input line is not a string.
        ValueError: If the mode is unsupported.
        RuntimeError, OSError: If explicit AI is unavailable or inference fails.

    Examples:
        >>> lines = ["[10:00] A: hello", "[10:01] B: bye", "[10:02] A: ok"]
        >>> rows = parse_messages(lines, mode="normalized")
        >>> rows[0]
        {'time': '10:00', 'speaker': 'A', 'text': 'hello'}
        >>> [row["speaker"] for row in rows]
        ['A', 'B', 'A']
    """
    if mode not in ("default", "normalized", "ai"):
        raise ValueError(f"unsupported parsing mode: {mode!r}")
    return _route_messages(list(_physical_lines(lines)), mode == "ai", review, progress)


def normalize_time(raw):
    """Convert a time string into the format ``YYYY-MM-DD HH:MM``.

    Supported formats:

    - ``2026-11-09 14:05``
    - ``2026.11.9 14:05``
    - ``2026.11.9 오후 2:05`` or ``2026.11.9 PM 2:05``
    - ``2026년 11월 9일 오후 2:05`` or ``2026년 11월 9일 14:05``
    - ``11/09/2026 14:05`` (month/day/year)

    ``오전``/``오후`` and ``AM``/``PM`` can be used in every format.
    ``오전``/``오후`` comes before the time. ``AM``/``PM`` may come before
    or after it, as in ``11/09/2026 2:05 PM``. With one of these, the
    hour must be 1 to 12, so ``오후 14:05`` is an error.
    ``오전 12:30`` is ``00:30`` and ``오후 12:30`` is ``12:30``.
    Month, day, and hour may have one or two digits. Minutes must have
    two digits, so ``2:5`` is an error. Spaces at the
    start and end are ignored. Seconds are not supported.

    A time in no supported format is not guessed, because a wrong
    guess gives a wrong order without any warning. A date that does
    not exist, such as ``2026.13.40``, is also an error.

    Args:
        raw (str): A time in one of the supported formats.

    Returns:
        str: The same moment written as ``YYYY-MM-DD HH:MM``.

    Raises:
        ValueError: If ``raw`` matches none of the supported formats,
            or the date or time does not exist.

    Examples:
        >>> normalize_time("2026.11.9 오후 2:05")
        '2026-11-09 14:05'
        >>> normalize_time("2026년 11월 9일 오전 9:30")
        '2026-11-09 09:30'
    """
    raw = raw.strip()

    date_patterns = [
        (r"([0-9]{4})-([0-9]{1,2})-([0-9]{1,2})", "ymd"),
        (r"([0-9]{4})\.([0-9]{1,2})\.([0-9]{1,2})", "ymd"),
        (r"([0-9]{4})년\s*([0-9]{1,2})월\s*([0-9]{1,2})일", "ymd"),
        (r"([0-9]{1,2})/([0-9]{1,2})/([0-9]{4})", "mdy"),
    ]

    date_match = None
    date_format = None
    time_text = None

    for pattern, fmt in date_patterns:
        match = re.fullmatch(pattern + r"\s+(.+)", raw)

        if match:
            date_match = match
            date_format = fmt
            time_text = match.group(4)
            break

    if date_match is None:
        raise ValueError(f"Unsupported time format: {raw}")

    if date_format == "ymd":
        year, month, day = map(int, date_match.group(1, 2, 3))
    else:
        month, day, year = map(int, date_match.group(1, 2, 3))

    time_pattern = (
        r"(?:(오전|오후|AM|PM)\s*)?"
        r"([0-9]{1,2}):([0-9]{2})"
        r"(?:\s*(AM|PM))?"
    )

    time_match = re.fullmatch(time_pattern, time_text, re.IGNORECASE)

    if time_match is None:
        raise ValueError(f"Unsupported time format: {raw}")

    before, hour, minute, after = time_match.groups()

    if before and after:
        raise ValueError(f"Multiple AM/PM indicators: {raw}")

    hour = int(hour)
    minute = int(minute)

    marker = before or after

    if marker:
        marker = marker.upper()

        if not 1 <= hour <= 12:
            raise ValueError(f"Invalid hour with AM/PM: {raw}")

        if marker in ("오전", "AM"):
            hour = hour % 12
        else:
            hour = hour % 12 + 12

    try:
        result = datetime(year, month, day, hour, minute)
    except ValueError as exc:
        raise ValueError(f"Invalid date or time: {raw}") from exc

    return (
        f"{result.year:04d}-{result.month:02d}-{result.day:02d} "
        f"{result.hour:02d}:{result.minute:02d}"
    )


def sort_messages(messages):
    """Sort messages by time, keeping the original order for equal times.

    Args:
        messages (list[dict]): Messages with a ``time`` key. Every
            ``time`` must already be converted by ``normalize_time``.
            Times are compared as strings, so a time in another format
            is put in a wrong place without any error.

    Returns:
        list[dict]: A new sorted list. The input list is not changed.
        The dicts are not copied: the new list holds the same dicts.

    Examples:
        >>> msgs = [{'time': '2026-11-09 14:06', 'text': 'b'},
        ...         {'time': '2026-11-09 14:05', 'text': 'a'}]
        >>> [m['text'] for m in sort_messages(msgs)]
        ['a', 'b']
    """
    return sorted(messages, key=lambda message: message["time"])

SYSTEM_PATTERNS = (
    "님이 들어왔습니다",
    "님이 나갔습니다",
    "님을 초대했습니다",
    "님을 내보냈습니다",
)


SYSTEM_PATTERNS = (
    "님이 들어왔습니다",
    "님이 나갔습니다",
    "님을 초대했습니다",
    "님을 내보냈습니다",
)


def _notice_candidate(message):
    return message.get("speaker", "") == "" and any(
        pattern in message["text"] for pattern in SYSTEM_PATTERNS
    )


def remove_system_messages(messages):
    """Remove system messages such as join and leave notices.

    A message is removed only when all conditions hold:

    - Its ``speaker`` is ``''`` or it has no ``speaker`` key.
    - Unconfirmed rows require independent confirmation (is_system=True).
      Explicit is_system=False always protects a row. Legacy rows without
      either field retain the original filtering behavior.
    - Its ``text`` contains one of the known system patterns:
      ``님이 들어왔습니다``, ``님이 나갔습니다``, ``님을 초대했습니다``,
      ``님을 내보냈습니다``.

    Because of the first rule, a person who writes one of these
    patterns in a normal message is not removed. A system message with
    a pattern that is not in the list is kept, so users must check the
    result.

    Args:
        messages (list[dict]): Parsed messages with a ``text`` key.

    Returns:
        list[dict]: A new list without the system messages, in the same
        order. The input list is not changed.

    Examples:
        >>> msgs = [{'text': '민수님이 들어왔습니다.'}, {'text': 'hi'}]
        >>> remove_system_messages(msgs)
        [{'text': 'hi'}]
    """
    result = []
    for message in messages:
        eligible = message.get("is_system", not message.get("status"))
        if eligible is not True or not _notice_candidate(message):
            result.append(message)
    return result


def mask_pii(text):
    """Mask phone numbers and email addresses in one message.

    Masked:

    - Emails such as ``kim@example.com``.
    - Korean mobile numbers (010, 011, 016 to 019), Seoul numbers (02),
      area numbers (031 to 035, 041 to 045, 051 to 055, 061 to 065),
      and internet phone numbers (070).
      The parts may be joined by ``-``, ``.``, a space, or nothing,
      as in ``010-1234-5678`` or ``01012345678``. A ``+82`` prefix
      with or without the first ``0`` also works, as in
      ``+82 10-1234-5678``.

    Not masked:

    - Numbers such as ``1588-1234``, foreign numbers such as
      ``+1 212-555-1234``, and resident registration numbers such as
      ``901010-1234567``.
    - Names, addresses, and any other personal data.

    Emails are masked before phone numbers. If phone numbers were
    masked first, an email such as ``01012345678@naver.com`` would
    become ``[PHONE]@naver.com``. Digits that are part of a longer
    number, such as an order number, are not masked.

    Args:
        text (str): Message content. May mix Korean and English.

    Returns:
        str: The text with phone numbers replaced by ``[PHONE]`` and
        emails by ``[EMAIL]``. Everything else is unchanged.

    Examples:
        >>> mask_pii("연락처 010-1234-5678, mail kim@example.com")
        '연락처 [PHONE], mail [EMAIL]'
    """
    text = _EMAIL_RE.sub("[EMAIL]", text)
    text = _PHONE_RE.sub("[PHONE]", text)
    return text

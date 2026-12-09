"""PEP 440-compatible version parsing, ordering, and specifier matching (stdlib-only)."""

from __future__ import annotations

import re
from dataclasses import dataclass

_VERSION_RE = re.compile(
    r"^v?"
    r"(?P<release>[0-9]+(?:\.[0-9]+)*)"
    r"(?:[-_.]?(?P<pre_l>a|alpha|b|beta|rc|c)[-_.]?(?P<pre_n>[0-9]+))?"
    r"(?:[-_.]?post[-_.]?(?P<post_n>[0-9]+))?"
    r"(?:[-_.]?dev(?P<dev_n>[0-9]+))?"
    r"(?:\+(?P<local>[A-Za-z0-9][A-Za-z0-9._-]*))?$",
    re.IGNORECASE,
)

_SPEC_ITEM_RE = re.compile(r"^\s*(==|!=|>=|<=|~=|@|>|<)\s*([^\s,]+)\s*$")
_REQ_SPLIT_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]{0,63})\s*(.*)$")

_PRE_RANK = {"a": 0, "alpha": 0, "b": 1, "beta": 1, "c": 2, "rc": 2}


@dataclass(frozen=True)
class ParsedVersion:
    """Normalized, totally-ordered PEP 440 version."""

    raw: str
    release: tuple[int, ...]
    pre: tuple[int, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[tuple[int, int | str], ...] = ()

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    def _sort_key(self) -> tuple[object, ...]:
        # Pad/trim trailing zeros on release for numeric equivalence (1.0 == 1.0.0)
        rel = list(self.release)
        while len(rel) > 1 and rel[-1] == 0:
            rel.pop()
        # Ordering per PEP 440:
        # 1.0.dev1 < 1.0a1.dev1 < 1.0a1 < 1.0a1.post1 < 1.0 < 1.0.post1.dev1 < 1.0.post1 < 1.0+local
        if self.pre is None and self.post is None and self.dev is not None:
            pre_key: tuple[int, int, int] = (0, 0, 0)
        elif self.pre is not None:
            pre_key = (1, self.pre[0], self.pre[1])
        else:
            pre_key = (2, 0, 0)

        post_key = (0, 0) if self.post is None else (1, self.post)
        dev_key = (0, self.dev) if self.dev is not None else (1, 0)
        local_key = (0, ()) if not self.local else (1, self.local)
        return (tuple(rel), pre_key, post_key, dev_key, local_key)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, ParsedVersion):
            return NotImplemented
        return self._sort_key() < other._sort_key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, ParsedVersion):
            return NotImplemented
        return self._sort_key() <= other._sort_key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, ParsedVersion):
            return NotImplemented
        return self._sort_key() > other._sort_key()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, ParsedVersion):
            return NotImplemented
        return self._sort_key() >= other._sort_key()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ParsedVersion):
            return NotImplemented
        return self._sort_key() == other._sort_key()


def parse_version(raw: str) -> ParsedVersion:
    """Parse ``raw`` into a comparable :class:`ParsedVersion`."""
    text = raw.strip()
    m = _VERSION_RE.match(text)
    if not m:
        raise ValueError(f"invalid version string {raw!r}")
    release = tuple(int(part) for part in m.group("release").split("."))
    pre_l = m.group("pre_l")
    pre = (_PRE_RANK[pre_l.lower()], int(m.group("pre_n"))) if pre_l is not None else None
    post = int(m.group("post_n")) if m.group("post_n") is not None else None
    dev = int(m.group("dev_n")) if m.group("dev_n") is not None else None
    local_raw = m.group("local")
    local_parts: list[tuple[int, int | str]] = []
    if local_raw:
        for seg in re.split(r"[._-]", local_raw):
            if seg.isdigit():
                local_parts.append((1, int(seg)))
            else:
                local_parts.append((0, seg.lower()))
    return ParsedVersion(
        raw=text,
        release=release,
        pre=pre,
        post=post,
        dev=dev,
        local=tuple(local_parts),
    )


def version_sort_key(raw: str) -> tuple[int, ParsedVersion | str]:
    """Safe sort key that orders valid PEP 440 versions above unparseable strings."""
    try:
        return (1, parse_version(raw))
    except ValueError:
        return (0, raw)


def is_prerelease(raw: str) -> bool:
    try:
        return parse_version(raw).is_prerelease
    except ValueError:
        return False


def parse_requirement(spec: str) -> tuple[str, str]:
    """Split a package requirement like ``qwen38``, ``qwen38@0.1.0``, or ``qwen38>=0.1.0,<0.3.0``.

    Returns ``(package_name, version_specifier)`` where ``version_specifier`` is ``""`` when
    unconstrained, ``"==<ver>"`` for ``name@<ver>``, or the raw comma-separated specifier string.
    """
    text = spec.strip()
    if not text:
        return "", ""
    if "@" in text and not any(op in text for op in ("==", "!=", ">=", "<=", "~=", ">", "<")):
        name, _, ver = text.partition("@")
        ver_clean = ver.strip()
        if ver_clean:
            parse_version(ver_clean)
        return name.strip(), (f"=={ver_clean}" if ver_clean else "")
    m = _REQ_SPLIT_RE.match(text)
    if not m:
        return text, ""
    name = m.group(1).strip()
    rest = m.group(2).strip()
    if not rest:
        return name, ""
    if rest.startswith("@"):
        ver_clean = rest[1:].strip()
        if ver_clean:
            parse_version(ver_clean)
        return name, (f"=={ver_clean}" if ver_clean else "")
    # Validate syntax and version operands eagerly so malformed specs produce clear errors.
    for clause in rest.split(","):
        if not clause.strip():
            continue
        cm = _SPEC_ITEM_RE.match(clause)
        if not cm:
            raise ValueError(f"invalid version specifier {rest!r} in requirement {spec!r}")
        op, rhs = cm.group(1), cm.group(2)
        if op in ("==", "@") and rhs.endswith(".*"):
            parse_version(rhs[:-2])
        else:
            parse_version(rhs)
    return name, rest


def is_exact_pin(spec: str) -> str | None:
    """If ``spec`` is a single exact pin (``==X`` or ``@X`` or bare ``X``), return ``X``."""
    s = spec.strip()
    if not s:
        return None
    if "," in s:
        return None
    if s.startswith("=="):
        return s[2:].strip()
    if s.startswith("@"):
        return s[1:].strip()
    if not any(s.startswith(op) for op in ("!=", ">=", "<=", "~=", ">", "<")):
        return s
    return None


def specifier_allows_prerelease(spec: str) -> bool:
    """Return True if any clause in ``spec`` explicitly mentions a pre/dev version."""
    s = spec.strip()
    if not s:
        return False
    for clause in s.split(","):
        clause = clause.strip()
        if not clause:
            continue
        m = _SPEC_ITEM_RE.match(clause)
        ver_str = m.group(2) if m else clause
        if is_prerelease(ver_str):
            return True
    return False


def version_matches(candidate: str, spec: str) -> bool:
    """Return True if ``candidate`` satisfies ``spec`` (empty spec matches everything)."""
    s = spec.strip()
    if not s:
        return True
    # Bare version string (legacy exact pin from resolver)
    if "," not in s and not _SPEC_ITEM_RE.match(s):
        return candidate.strip() == s or _safe_eq(candidate, s)

    cand_v = _try_parse(candidate)
    for clause in s.split(","):
        clause = clause.strip()
        if not clause:
            continue
        m = _SPEC_ITEM_RE.match(clause)
        if not m:
            raise ValueError(f"invalid version specifier clause {clause!r}")
        op, rhs = m.group(1), m.group(2)
        if op in ("==", "@"):
            if rhs.endswith(".*"):
                prefix = rhs[:-2]
                if not (candidate == prefix or candidate.startswith(prefix + ".")):
                    return False
            elif not _safe_eq(candidate, rhs):
                return False
            continue
        if op == "!=":
            if _safe_eq(candidate, rhs):
                return False
            continue
        rhs_v = _try_parse(rhs)
        if cand_v is None or rhs_v is None:
            return False
        if op == ">=" and not (cand_v >= rhs_v):
            return False
        elif op == "<=" and not (cand_v <= rhs_v):
            return False
        elif op == ">" and not (cand_v > rhs_v):
            return False
        elif op == "<" and not (cand_v < rhs_v):
            return False
        elif op == "~=":
            if cand_v < rhs_v:
                return False
            # ~=X.Y.Z means >=X.Y.Z, <X.(Y+1).0 ; ~=X.Y means >=X.Y, <(X+1).0
            rel = list(rhs_v.release)
            if len(rel) <= 1:
                upper_rel = (rel[0] + 1,)
            else:
                upper_rel = (*rel[:-2], rel[-2] + 1, 0)
            if cand_v >= ParsedVersion(raw=".".join(str(x) for x in upper_rel), release=upper_rel):
                return False
    return True


def _try_parse(raw: str) -> ParsedVersion | None:
    try:
        return parse_version(raw)
    except ValueError:
        return None


def _safe_eq(a: str, b: str) -> bool:
    if a.strip() == b.strip():
        return True
    va, vb = _try_parse(a), _try_parse(b)
    return va is not None and vb is not None and va == vb

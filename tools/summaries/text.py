"""Words for counts and lists, and numbers in a table, as a summary writes them."""

from typing import Sequence

import numpy as np


#: Names before a count, per the project's reporting rule.
NAME_LIMIT = 3


def summarise(items: Sequence, limit: int = NAME_LIMIT, sep: str = ", ") -> str:
    """The first few names, then how many are left.

    One name over the limit is named rather than counted: "and 1 more" costs
    the reader a lookup and saves no space. ``sep`` is for items that carry
    commas of their own.
    """
    items = [str(i) for i in items]
    if len(items) <= limit + 1:
        return sep.join(items)
    return f"{sep.join(items[:limit])} and {len(items) - limit} more"


#: Plurals that are not the singular plus "s".
_PLURALS = {"country": "countries"}


def plural(count: int, word: str) -> str:
    """'1 country', '16 countries' -- a count with its noun in the right number."""
    if int(count) == 1:
        return f"{count} {word}"
    return f"{count} {plurals(word)}"


def plurals(word: str) -> str:
    """'zones', 'countries'."""
    return _PLURALS.get(word, word + "s")


def and_join(items: Sequence[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def md_table(headers: Sequence[str], rows: Sequence[Sequence]) -> str:
    """A markdown table. Returns '' for no rows, so a caller can skip a section."""
    if not rows:
        return ""
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join("" if v is None else str(v) for v in row) + " |")
    return "\n".join(out)


def _num(value, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "-"
    return f"{value:,.{digits}f}"

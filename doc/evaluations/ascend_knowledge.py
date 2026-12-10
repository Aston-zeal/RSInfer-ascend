"""Offline retrieval of curated Ascend tuning notes and pinned upstream evidence."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

INDEX = Path(__file__).with_suffix(".json")


def entries():
    catalog = json.loads(INDEX.read_bytes())
    for card in catalog["cards"]:
        source = catalog["sources"][card["source"]]
        yield {**card, "revision": source["revision"],
               "url": f"{source['url']}/blob/{source['revision']}/{card['path']}"}


def search(query):
    query = query.casefold()
    tokens = set(re.findall(r"[a-z0-9_/-]+", query))
    hits = []
    for card in entries():
        terms = {card["id"], card["source"], *card["terms"]}
        matched = sorted(term for term in terms if term in tokens or
                         (not term.isascii() and term.casefold() in query))
        if matched:
            hits.append({**card, "matched": matched})
    return sorted(hits, key=lambda item: (-len(item["matched"]), item["id"]))


def read_source(card, checkout):
    """Read the Git object from the pinned tree, including on a dirty checkout."""
    data = subprocess.check_output(["git", "--no-lazy-fetch", "-C", str(checkout), "show",
                                    card["revision"] + ":" + card["path"]])
    actual = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    if actual != card["blob"]:
        raise ValueError("source content differs from the indexed Git blob")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--search", nargs="+", metavar="TERM")
    action.add_argument("--list", action="store_true")
    action.add_argument("--read", metavar="CARD", help="read original source from a local Git checkout")
    parser.add_argument("--checkout", type=Path)
    args = parser.parse_args()
    if args.read:
        cards = {card["id"]: card for card in entries()}
        if args.read not in cards or not args.checkout:
            parser.error("--read requires a known card ID and --checkout")
        sys.stdout.buffer.write(read_source(cards[args.read], args.checkout))
        return
    if args.checkout:
        parser.error("--checkout requires --read")
    results = search(" ".join(args.search)) if args.search else list(entries())
    sys.stdout.buffer.write((json.dumps(results, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()

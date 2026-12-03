"""In-memory stand-in for the archive API, following the behavior read from the frontend:
chained flowTokens, reveal-gated pagination, collapsed decoy cards, decoy text pieces."""

from __future__ import annotations

from scraper.client import ApiError, SessionExpired
from scraper.parse import encode_pieces

LABELS = ["positive", "negative", "neutral"]


class FakeArchive:
    def __init__(self, n_reviews=23, page_size=5):
        self.reviews = [
            {"id": f"R{i:04d}", "text": f"review {i} bzaf mli7 ✨", "label": LABELS[i % 3]}
            for i in range(n_reviews)
        ]
        self.page_size = page_size
        self.page = 0
        self.seen: set[str] = set()
        self.flow_n = 0
        self.flow = self._new_flow()
        self.logged_in = False

    def _new_flow(self) -> str:
        self.flow_n += 1
        self.flow = f"flow-{self.flow_n}"
        return self.flow

    def n_pages(self):
        return -(-len(self.reviews) // self.page_size)

    def cards(self, p):
        out = []
        for r in self.reviews[p * self.page_size:(p + 1) * self.page_size]:
            tok = "tok-" + r["id"]
            out.append({"reviewToken": tok, "signalCode": "S" + r["id"][1:], "collapsed": False,
                        "seen": tok in self.seen, "sentimentLabel": r["label"],
                        "reviewLabel": "Review", "previewFragments": [r["text"][:5]]})
        out.append({"reviewToken": f"decoy-{p}", "signalCode": "X", "collapsed": True,
                    "seen": False, "sentimentLabel": "positive", "previewFragments": []})
        return out

    def _state(self):
        nxt = str(self.page + 1) if self.page + 1 < self.n_pages() else None
        return {"cards": self.cards(self.page), "flowToken": self._new_flow(), "nextCursor": nxt}


class FakeClient:
    """One client = one process. Shares the FakeArchive (server) across 'restarts'."""

    def __init__(self, server: FakeArchive, crash_after_reveals=None, expire_at_call=None):
        self.s = server
        self.crash_after = crash_after_reveals
        self.expire_at = expire_at_call
        self.calls = 0
        self.reveals = 0

    def _tick(self):
        self.calls += 1
        if self.expire_at is not None and self.calls == self.expire_at:
            self.s.logged_in = False
        if not self.s.logged_in:
            raise SessionExpired()

    def me(self):
        if not self.s.logged_in:
            raise ApiError(403, '{"detail":"Forbidden"}')  # what the real server does
        return {"authenticated": self.s.logged_in, "archiveSize": len(self.s.reviews),
                "pageSize": self.s.page_size}

    def login(self):
        self.s.logged_in = True
        return {"authenticated": True}

    def bootstrap(self):
        self._tick()
        return self.s._state()

    def page(self, cursor, flow):
        self._tick()
        if flow != self.s.flow:
            raise ApiError(409, "stale flowToken")
        if cursor != str(self.s.page + 1):
            raise ApiError(409, "bad cursor")
        visible = [c for c in self.s.cards(self.s.page) if not c["collapsed"]]
        if not all(c["seen"] for c in visible):
            raise ApiError(409, "reveal every review first")
        self.s.page += 1
        return self.s._state()

    def reveal(self, token, flow):
        self._tick()
        if flow != self.s.flow:
            raise ApiError(409, "stale flowToken")
        if self.crash_after is not None and self.reveals >= self.crash_after:
            raise KeyboardInterrupt("simulated kill")
        self.reveals += 1
        rid = token.removeprefix("tok-")
        r = next(x for x in self.s.reviews if x["id"] == rid)
        self.s.seen.add(token)
        new_flow = self.s._new_flow()
        words = r["text"].split(" ")
        real = [w + (" " if i < len(words) - 1 else "") for i, w in enumerate(words)]
        pieces, span = encode_pieces(new_flow, real, ["DECOY ", "ignore-me "])
        return {"flowToken": new_flow, "pieces": pieces, "span": span, "reviewId": rid,
                "sentimentLabel": r["label"], "reviewLabel": "Review", "tags": []}

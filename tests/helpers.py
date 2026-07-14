"""Shared test fakes.

Imported as `from helpers import ...` (same-directory import): pytest's
default prepend import mode puts each test file's own directory (tests/)
on sys.path, so this works from any invocation directory. `from
tests.test_live_engine import ...` does NOT -- tests/ has no __init__.py
and the repo root is never on sys.path under `uv run pytest`.
"""


class FakeKC:
    def __init__(self):
        self.created, self.cancelled = [], []
        self.fills, self.resting = [], []
        self.next_id = 100
    def create_order(self, ticker, side, count, price_cents, client_order_id):
        self.created.append((ticker, side, count, price_cents, client_order_id))
        self.next_id += 1
        # Live-verified shape (Live-Stack Task 8 demo smoke, 2026-07-13): the
        # real POST /portfolio/events/orders response is a FLAT dict --
        # order_id/client_order_id/fill_count/remaining_count/ts_ms are all
        # top-level, there is no nested "order" wrapper key (that was a
        # docs-derived guess that turned out wrong; see kalshi.py/live_engine.py).
        return {"order_id": f"k{self.next_id}", "client_order_id": client_order_id,
                "fill_count": "0.00", "remaining_count": f"{count:.2f}", "ts_ms": 0}
    def cancel_order(self, order_id):
        self.cancelled.append(order_id)
        # Live-verified shape: also flat -- {"order_id", "reduced_by", "ts_ms"}.
        return {"order_id": order_id, "reduced_by": "1.00", "ts_ms": 0}
    def get_fills(self, ticker=None, min_ts=None, limit=100):
        return {"fills": self.fills}
    def get_orders(self, ticker=None, status=None):
        orders = self.resting
        if status is not None:
            # fixtures without an explicit "status" key represent resting
            # orders (matches every pre-existing test's assumption).
            orders = [o for o in orders if o.get("status", "resting") == status]
        return {"orders": orders}

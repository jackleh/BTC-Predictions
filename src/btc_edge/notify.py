"""Best-effort macOS desktop notifications (operator visibility for the live
daemon: order placed, fill recorded, money halt tripped, an order reconcile
flagged 'lost', daemon started).

Cosmetic only -- nothing in the trading path may ever depend on a
notification actually landing. `notify()` is therefore exception-hardened
end to end: any failure (no `osascript` on this platform, a hung/timed-out
subprocess, whatever) is swallowed and reported as a plain `False` return,
never raised.
"""
import subprocess

# Module-level kill switch. Default True; tests flip this False globally via
# the autouse fixture in tests/conftest.py so the test suite never pops a
# real macOS notification. Hooks also check `cfg.mode == "live"` before
# calling notify() at all -- this flag is a second, independent gate.
enabled: bool = True

# title/body are passed as trailing `osascript` positional arguments (picked
# up inside the script via AppleScript's `argv`) rather than interpolated
# into the script source text -- so arbitrary title/body content (quotes,
# backslashes, whatever) never has anything to escape or break out of. No
# f-string/string-concatenation shell interpolation anywhere in this module.
_SCRIPT = (
    "on run argv\n"
    "  display notification (item 2 of argv) with title (item 1 of argv)\n"
    "end run"
)


def notify(title: str, body: str) -> bool:
    """Fire a macOS notification. Returns True if `osascript` was invoked
    without raising, False if disabled or any error occurred (missing
    binary, timeout, non-macOS host, etc.) -- never raises."""
    if not enabled:
        return False
    try:
        subprocess.run(["osascript", "-e", _SCRIPT, title, body],
                       timeout=2, capture_output=True, check=False)
        return True
    except Exception:
        return False

from btc_edge import notify


def test_notify_never_raises(monkeypatch):
    notify.enabled = True
    monkeypatch.setattr(notify.subprocess, "run",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("no osascript")))
    assert notify.notify("t", "b") is False


def test_notify_disabled_short_circuits(monkeypatch):
    notify.enabled = False
    called = []
    monkeypatch.setattr(notify.subprocess, "run", lambda *a, **k: called.append(1))
    assert notify.notify("t", "b") is False and called == []


def test_notify_success_passes_title_body_as_args_not_interpolated(monkeypatch):
    # title/body must travel as trailing osascript ARGS (picked up via
    # AppleScript's argv), never spliced into the script text -- otherwise a
    # title/body containing a quote or backslash could corrupt the script.
    notify.enabled = True
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        class R: returncode = 0
        return R()

    monkeypatch.setattr(notify.subprocess, "run", fake_run)
    tricky_title = 'quote " and backslash \\ and newline\n'
    tricky_body = "another ' quote"
    assert notify.notify(tricky_title, tricky_body) is True
    assert len(calls) == 1
    cmd = calls[0]
    assert cmd[0] == "osascript"
    assert tricky_title not in cmd[2]   # not embedded in the script source
    assert tricky_body not in cmd[2]
    assert cmd[-2] == tricky_title      # passed verbatim as a trailing arg
    assert cmd[-1] == tricky_body

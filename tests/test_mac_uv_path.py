from pathlib import Path

from gammeldansk.compute.mac import find_uv, plist


def test_plist_uses_absolute_uv(monkeypatch, tmp_path):
    fake = tmp_path / "uv"
    fake.write_text("")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")  # like launchd
    monkeypatch.setenv("UV", str(fake))
    assert find_uv() == str(fake.resolve())
    spec = plist("r", "c.toml", tmp_path, tmp_path)
    assert Path(spec["ProgramArguments"][0]).is_absolute()

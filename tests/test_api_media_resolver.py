from __future__ import annotations

from pathlib import Path

import src.api.server as server


def test_video_resolver_supports_nested_collection_layout(tmp_path, monkeypatch) -> None:
    root = tmp_path / "videos"
    nested = root / "L26" / "collection_e"
    nested.mkdir(parents=True)
    target = nested / "L26_V406.mp4"
    target.write_bytes(b"x")
    monkeypatch.setattr(server, "VIDEOS_DIR", root)
    resolver = server.MediaResolver()
    assert resolver.video_path("L26_V406") == target.resolve()
    # Cached lookup remains valid without another filesystem scan.
    assert resolver.video_path("L26_V406.mp4") == target.resolve()


def test_video_resolver_prefers_flat_layout(tmp_path, monkeypatch) -> None:
    root = tmp_path / "videos"
    root.mkdir()
    flat = root / "L21_V030.mkv"
    flat.write_bytes(b"x")
    nested = root / "old" / "L21_V030.mp4"
    nested.parent.mkdir()
    nested.write_bytes(b"x")
    monkeypatch.setattr(server, "VIDEOS_DIR", root)
    resolver = server.MediaResolver()
    assert resolver.video_path("L21_V030") == flat.resolve()

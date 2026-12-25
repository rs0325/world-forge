"""state_store (楽観ロック・原子的保存・nextPartSeq 不変発番・InspectionState) と output_lock の単体テスト。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from worldforge.model import WorldForgeError
from worldforge.storage import (
    BuildState,
    InspectionState,
    RevisionConflict,
    StateStore,
    atomic_write,
    lock_paths,
)


def test_state_store_optimistic_lock_and_monotonic_source_id(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "state", lock_dir=tmp_path / "locks")
    assert store.load("cottage_01") is None
    assert store.load("cottage_01", expected_revision=0) is None

    # 初回保存 (expected_revision=0 -> revision=1)
    s1 = BuildState(
        build_id="cottage_01",
        revision=1,
        ir={"style": "medieval_cottage"},
        inspection=InspectionState(
            revision=1,
            rendered_shots={"overview": "sha256:aaa"},
            delivered_shots=["overview"],
        ),
    )
    id1 = s1.allocate_source_id("cottage.s1", "window")
    id2 = s1.allocate_source_id("cottage.s1", "window")
    id3 = s1.allocate_source_id("cottage.roof", "corbel")
    assert id1 == "cottage.s1.window_1"
    assert id2 == "cottage.s1.window_2"
    assert id3 == "cottage.roof.corbel_1"
    assert s1.next_part_seq == {"cottage.s1": 2, "cottage.roof": 1}

    store.save(s1, expected_revision=0)
    loaded = store.load("cottage_01", expected_revision=1)
    assert loaded is not None
    assert loaded.revision == 1
    assert loaded.minecraft_version == "26.4.1"
    assert loaded.data_version == 5141
    assert loaded.next_part_seq == {"cottage.s1": 2, "cottage.roof": 1}
    assert loaded.inspection.rendered_shots == {"overview": "sha256:aaa"}
    assert loaded.inspection.delivered_shots == ["overview"]

    # 古い expected_revision=0 での競合保存は RevisionConflict
    conflict_state = BuildState(build_id="cottage_01", revision=1)
    with pytest.raises(RevisionConflict) as exc_info:
        store.save(conflict_state, expected_revision=0)
    assert exc_info.value.revision == 1

    # 連続しない revision は拒否
    with pytest.raises(WorldForgeError):
        store.save(BuildState(build_id="cottage_01", revision=3), expected_revision=1)

    # 兄弟削除後も既存スコープの nextPartSeq は巻き戻せず、新規発番は単調増加する
    rolled_back = BuildState(
        build_id="cottage_01",
        revision=2,
        next_part_seq={"cottage.s1": 1, "cottage.roof": 1},
    )
    with pytest.raises(WorldForgeError, match="単調増加"):
        store.save(rolled_back, expected_revision=1)

    loaded.revision = 2
    id4 = loaded.allocate_source_id("cottage.s1", "door")
    assert id4 == "cottage.s1.door_3"
    loaded.inspection = InspectionState(
        revision=2,
        rendered_shots={"overview": "sha256:bbb", "roi_1": "sha256:ccc"},
        delivered_shots=["overview", "roi_1"],
    )
    store.save(loaded, expected_revision=1)

    loaded2 = store.load("cottage_01", expected_revision=2)
    assert loaded2 is not None
    assert loaded2.next_part_seq["cottage.s1"] == 3
    assert loaded2.inspection.revision == 2


def test_state_store_rejects_invalid_build_id_and_atomic_write(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "state", lock_dir=tmp_path / "locks")
    with pytest.raises(WorldForgeError):
        store.load("../escape")
    with pytest.raises(WorldForgeError):
        BuildState(build_id="CON", revision=1)

    target = tmp_path / "atomic" / "data.json"
    atomic_write(target, b'{"v": 1}')
    assert target.read_bytes() == b'{"v": 1}'
    atomic_write(target, b'{"v": 2}')
    assert target.read_bytes() == b'{"v": 2}'
    # 一時ファイルが残っていないこと
    assert [p.name for p in target.parent.iterdir()] == ["data.json"]


def test_output_lock_contention_same_process_and_cross_process(tmp_path: Path) -> None:
    lock_dir = tmp_path / "locks"
    schem = tmp_path / "out" / "house.schem"
    litematic = tmp_path / "out" / "house.litematic"

    # 同一出力 stem の .schem と .litematic は排他を共有する
    with lock_paths(schem, lock_dir=lock_dir):
        with pytest.raises(BlockingIOError):
            with lock_paths(litematic, lock_dir=lock_dir):
                pass

        # 別プロセスからもロック競合を検知できること
        code = (
            "from pathlib import Path; "
            "from worldforge.storage.output_lock import lock_paths; "
            f"lock_paths(Path({str(litematic)!r}), lock_dir=Path({str(lock_dir)!r})).__enter__()"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0
        assert "BlockingIOError" in proc.stderr

    # 解放後は再取得できる
    with lock_paths(litematic, lock_dir=lock_dir):
        pass

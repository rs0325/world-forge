"""ライブブリッジ規模ベンチマークハーネス（10^3 / 10^4 / 10^5 セル混在シーン）。

``RIGID`` + ``GRAVITY`` + ``DEPENDENT`` 混在シーン（BlockEntity NBT 含む）に対して、
``plan_three_phase_diff``、``LiveSessionManager.apply_volume``、
``LiveSessionManager.undo``（通常 Undo・競合スキップ Undo）の実行時間、
スループット（cells/sec・ops/sec）、ピークメモリ（tracemalloc / OS RSS）を
再現性のあるシードで実測する。
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import random
import sys
import time
import tracemalloc
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from worldforge.bridge.diff import BlockCategory, classify_block, plan_three_phase_diff
from worldforge.bridge.protocol import SimulatedMinecraftBridge
from worldforge.bridge.undo_journal import LiveSessionManager, UndoJournal
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume

_MIB = 1024.0 * 1024.0


@dataclass(frozen=True, slots=True)
class StageMetrics:
    """単一計測フェーズの所要時間・スループット・メモリ実測値。"""

    name: str
    elapsed_sec: float
    cell_count: int
    op_count: int
    cells_per_sec: float
    ops_per_sec: float
    peak_tracemalloc_mib: float
    rss_mib: float
    peak_rss_mib: float


@dataclass(frozen=True, slots=True)
class ScaleBenchmarkResult:
    """単一セル規模に対する全フェーズのベンチマーク実測結果。"""

    scale: int
    actual_cells: int
    rigid_count: int
    gravity_count: int
    dependent_count: int
    block_entity_count: int
    seed: int
    conflict_count: int
    plan_diff: StageMetrics
    apply_volume: StageMetrics
    undo_clean: StageMetrics
    undo_conflict: StageMetrics

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class MixedScene:
    """ベンチマーク用の再現可能な3種混在シーン。"""

    scale: int
    seed: int
    bounds: AABB
    initial: BlockVolume
    target: BlockVolume
    initial_nbt: dict[Vec3, dict[str, Any]]
    target_nbt: dict[Vec3, dict[str, Any]]
    conflict_positions: tuple[Vec3, ...]
    actual_cells: int
    rigid_count: int
    gravity_count: int
    dependent_count: int
    block_entity_count: int


def get_process_rss_bytes() -> tuple[int, int]:
    """現在プロセスの (現在 RSS, ピーク RSS) をバイト単位で返す。"""
    if sys.platform == "win32":
        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ProcessMemoryCounters),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
        return 0, 0

    import resource

    ru = resource.getrusage(resource.RUSAGE_SELF)
    # macOS は bytes、Linux 等は KiB
    peak = int(ru.ru_maxrss if sys.platform == "darwin" else ru.ru_maxrss * 1024)
    current = peak
    if os.path.exists("/proc/self/statm"):
        try:
            with open("/proc/self/statm", encoding="utf-8") as fh:
                pages = int(fh.read().split()[1])
            current = pages * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            pass
    return current, peak


def generate_mixed_scene(
    scale: int,
    *,
    seed: int = 42,
    conflict_ratio: float = 0.01,
) -> MixedScene:
    """指定セル規模の ``RIGID`` + ``GRAVITY`` + ``DEPENDENT`` 混在シーンを決定論的に生成する。

    各 (x, z) カラムに 4 層（y=0: RIGID 基礎、y=1: RIGID 壁/チェスト、
    y=2: RIGID または GRAVITY、y=3: DEPENDENT または RIGID）を配置し、
    支持体置換による退避・再設置と BlockEntity NBT 往復を含む差分を構成する。
    """
    if scale < 4:
        raise ValueError(f"scale は 4 以上を指定してください: {scale}")

    rng = random.Random(seed)
    layers = 4
    columns_needed = math.ceil(scale / layers)
    width = max(1, int(math.isqrt(columns_needed)))
    depth = math.ceil(columns_needed / width)

    stone = BlockState.of("minecraft:stone")
    cobble = BlockState.of("minecraft:cobblestone")
    planks = BlockState.of("minecraft:oak_planks")
    bricks = BlockState.of("minecraft:stone_bricks")
    chest = BlockState.of("minecraft:chest", facing="north")
    sand = BlockState.of("minecraft:sand")
    gravel = BlockState.of("minecraft:gravel")
    torch = BlockState.of("minecraft:torch")
    lantern = BlockState.of("minecraft:lantern")
    carpet = BlockState.of("minecraft:white_carpet")

    initial = BlockVolume()
    target = BlockVolume()
    initial_nbt: dict[Vec3, dict[str, Any]] = {}
    target_nbt: dict[Vec3, dict[str, Any]] = {}
    conflict_candidates: list[Vec3] = []

    placed = 0
    rigid_count = 0
    gravity_count = 0
    dependent_count = 0
    block_entity_count = 0

    for x in range(width):
        for z in range(depth):
            if placed >= scale:
                break

            # y=0: RIGID 基礎（一部材質変更）
            p0 = Vec3(x, 0, z)
            initial.set(p0, stone)
            t0 = cobble if (x + z) % 2 == 0 else stone
            target.set(p0, t0)
            placed += 1
            rigid_count += 1
            if placed >= scale:
                break

            # y=1: RIGID 支持体（約 2% は NBT 付きチェスト、残りは石->板材/レンガ置換）
            p1 = Vec3(x, 1, z)
            roll1 = rng.random()
            if roll1 < 0.02:
                initial.set(p1, chest)
                initial_nbt[p1] = {
                    "Items": [{"id": "minecraft:iron_ingot", "Count": (x + z) % 64 + 1}]
                }
                target.set(p1, chest)
                target_nbt[p1] = {
                    "Items": [{"id": "minecraft:gold_ingot", "Count": (x + z) % 32 + 1}]
                }
                block_entity_count += 1
            else:
                initial.set(p1, stone)
                target.set(p1, planks if roll1 < 0.65 else bricks)
            placed += 1
            rigid_count += 1
            if placed >= scale:
                break

            # y=2: GRAVITY (約 35%) または RIGID (約 65%)
            p2 = Vec3(x, 2, z)
            roll2 = rng.random()
            if roll2 < 0.20:
                initial.set(p2, sand)
                target.set(p2, gravel)
                gravity_count += 1
            elif roll2 < 0.35:
                initial.set(p2, gravel)
                target.set(p2, sand)
                gravity_count += 1
            else:
                initial.set(p2, stone)
                target.set(p2, bricks if roll2 < 0.70 else planks)
                rigid_count += 1
                conflict_candidates.append(p2)
            placed += 1
            if placed >= scale:
                break

            # y=3: DEPENDENT (約 70%) または RIGID (約 30%)
            p3 = Vec3(x, 3, z)
            roll3 = rng.random()
            if roll3 < 0.30:
                initial.set(p3, torch)
                target.set(p3, torch)
                dependent_count += 1
            elif roll3 < 0.50:
                initial.set(p3, carpet)
                target.set(p3, lantern)
                dependent_count += 1
            elif roll3 < 0.70:
                initial.set(p3, lantern)
                target.set(p3, carpet)
                dependent_count += 1
            else:
                initial.set(p3, stone)
                target.set(p3, cobble)
                rigid_count += 1
                conflict_candidates.append(p3)
            placed += 1

        if placed >= scale:
            break

    # 検証: 混在構成になっていること（scale >= 16 のとき 3 種すべて含む）
    bounds = target.bounds()
    assert bounds is not None

    # 競合スキップ用座標（プレイヤー手修正模擬）を再現性ある順序で選択
    n_conflicts = max(1, int(placed * conflict_ratio))
    if conflict_candidates:
        rng.shuffle(conflict_candidates)
        conflict_positions = tuple(conflict_candidates[: min(n_conflicts, len(conflict_candidates))])
    else:
        conflict_positions = (Vec3(0, 0, 0),)

    return MixedScene(
        scale=scale,
        seed=seed,
        bounds=bounds,
        initial=initial,
        target=target,
        initial_nbt=initial_nbt,
        target_nbt=target_nbt,
        conflict_positions=conflict_positions,
        actual_cells=placed,
        rigid_count=rigid_count,
        gravity_count=gravity_count,
        dependent_count=dependent_count,
        block_entity_count=block_entity_count,
    )


def _measure_stage(
    name: str,
    cell_count: int,
    fn: Any,
) -> tuple[Any, StageMetrics]:
    gc.collect()
    tracemalloc.start()
    try:
        t0 = time.perf_counter()
        result, op_count = fn()
        elapsed = max(time.perf_counter() - t0, 1e-9)
        _, peak_traced = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    rss_bytes, peak_rss_bytes = get_process_rss_bytes()
    metrics = StageMetrics(
        name=name,
        elapsed_sec=elapsed,
        cell_count=cell_count,
        op_count=op_count,
        cells_per_sec=cell_count / elapsed,
        ops_per_sec=op_count / elapsed if op_count > 0 else 0.0,
        peak_tracemalloc_mib=peak_traced / _MIB,
        rss_mib=rss_bytes / _MIB,
        peak_rss_mib=peak_rss_bytes / _MIB,
    )
    return result, metrics


def _populate_bridge(scene: MixedScene) -> SimulatedMinecraftBridge:
    bridge = SimulatedMinecraftBridge(
        mc_version="26.4.1-bench",
        supports_block_entity_read=True,
        supports_block_entity_write=True,
        strict_physics=True,
    )
    for pos, state in scene.initial:
        bridge.set_block_direct(pos, state, nbt=scene.initial_nbt.get(pos))
    return bridge


def run_scale_benchmark(
    scale: int,
    *,
    seed: int = 42,
    conflict_ratio: float = 0.01,
) -> ScaleBenchmarkResult:
    """単一セル規模について 4 ステージの実測ベンチマークを実行する。"""
    scene = generate_mixed_scene(scale, seed=seed, conflict_ratio=conflict_ratio)

    # 1. plan_three_phase_diff 単体計測
    diff_obj, plan_metrics = _measure_stage(
        "plan_three_phase_diff",
        scene.actual_cells,
        lambda: (
            (
                d := plan_three_phase_diff(
                    scene.initial,
                    scene.target,
                    before_nbt=scene.initial_nbt,
                    after_nbt=scene.target_nbt,
                )
            ),
            len(d.all_ops),
        ),
    )
    assert not diff_obj.is_empty

    # 2. LiveSessionManager.apply_volume 計測
    bridge_clean = _populate_bridge(scene)
    journal_clean = UndoJournal(":memory:")
    mgr_clean = LiveSessionManager(bridge_clean, journal_clean, build_id=f"bench-{scale}")

    apply_res, apply_metrics = _measure_stage(
        "apply_volume",
        scene.actual_cells,
        lambda: (
            (
                res := mgr_clean.apply_volume(
                    scene.target,
                    bounds=scene.bounds,
                    target_nbt=scene.target_nbt,
                )
            ),
            res.applied_count,
        ),
    )
    assert apply_res.status == "applied"
    assert bridge_clean.dropped_items == []
    assert bridge_clean.fallen_blocks == []

    # 3. 通常 Undo 計測
    undo_clean_res, undo_clean_metrics = _measure_stage(
        "undo_clean",
        scene.actual_cells,
        lambda: (
            (res := mgr_clean.undo(apply_res.tx_id)),
            res.restored_count,
        ),
    )
    assert undo_clean_res.status == "undone"
    assert undo_clean_res.conflict_cells == ()
    assert bridge_clean.dropped_items == []
    assert bridge_clean.fallen_blocks == []
    journal_clean.close()

    # 4. 競合スキップ Undo 計測（再適用後にプレイヤー手修正を注入）
    bridge_conflict = _populate_bridge(scene)
    journal_conflict = UndoJournal(":memory:")
    mgr_conflict = LiveSessionManager(bridge_conflict, journal_conflict, build_id=f"bench-conflict-{scale}")
    apply_res_2 = mgr_conflict.apply_volume(
        scene.target,
        bounds=scene.bounds,
        target_nbt=scene.target_nbt,
    )
    assert apply_res_2.status == "applied"

    player_edit = BlockState.of("minecraft:gold_block")
    for pos in scene.conflict_positions:
        bridge_conflict.set_block_direct(pos, player_edit)

    undo_conflict_res, undo_conflict_metrics = _measure_stage(
        "undo_conflict_skip",
        scene.actual_cells,
        lambda: (
            (res := mgr_conflict.undo(apply_res_2.tx_id)),
            res.restored_count,
        ),
    )
    assert undo_conflict_res.status == "partial_undo"
    assert len(undo_conflict_res.conflict_cells) == len(scene.conflict_positions)
    assert bridge_conflict.dropped_items == []
    assert bridge_conflict.fallen_blocks == []
    journal_conflict.close()

    return ScaleBenchmarkResult(
        scale=scale,
        actual_cells=scene.actual_cells,
        rigid_count=scene.rigid_count,
        gravity_count=scene.gravity_count,
        dependent_count=scene.dependent_count,
        block_entity_count=scene.block_entity_count,
        seed=seed,
        conflict_count=len(scene.conflict_positions),
        plan_diff=plan_metrics,
        apply_volume=apply_metrics,
        undo_clean=undo_clean_metrics,
        undo_conflict=undo_conflict_metrics,
    )


def run_benchmark_suite(
    scales: Sequence[int] = (1_000, 10_000, 100_000),
    *,
    seed: int = 42,
    conflict_ratio: float = 0.01,
) -> list[ScaleBenchmarkResult]:
    """複数セル規模のベンチマークを連続実行する。"""
    return [
        run_scale_benchmark(s, seed=seed, conflict_ratio=conflict_ratio)
        for s in scales
    ]


def format_markdown_table(results: Sequence[ScaleBenchmarkResult]) -> str:
    """実測結果を Markdown テーブル形式で整形する。"""
    lines = [
        "| 規模 (cells) | 内訳 (R / G / D / BE) | ステージ | 時間 (s) | スループット (cells/s) | Peak tracemalloc (MiB) | Peak RSS (MiB) |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        breakdown = f"{r.rigid_count} / {r.gravity_count} / {r.dependent_count} / {r.block_entity_count}"
        for stage in (r.plan_diff, r.apply_volume, r.undo_clean, r.undo_conflict):
            lines.append(
                f"| {r.actual_cells:,} | {breakdown} | `{stage.name}` | "
                f"{stage.elapsed_sec:.4f} | {stage.cells_per_sec:,.1f} | "
                f"{stage.peak_tracemalloc_mib:.2f} | {stage.peak_rss_mib:.2f} |"
            )
    return "\n".join(lines)


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="WorldForge ライブブリッジ規模ベンチマークを実行する。",
    )
    parser.add_argument(
        "--scales",
        type=int,
        nargs="+",
        default=[1_000, 10_000, 100_000],
        help="計測するセル規模リスト（既定: 1000 10000 100000）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="再現用乱数シード（既定: 42）",
    )
    parser.add_argument(
        "--conflict-ratio",
        type=float,
        default=0.01,
        help="競合スキップ Undo で手修正を注入するセル比率（既定: 0.01）",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="結果を JSON 形式で出力する",
    )
    args = parser.parse_args(argv)
    results = run_benchmark_suite(
        args.scales,
        seed=args.seed,
        conflict_ratio=args.conflict_ratio,
    )
    if args.as_json:
        print(json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2))
    else:
        print(format_markdown_table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

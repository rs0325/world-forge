"""開発用ブロック属性レポートを生成する。"""

import argparse
from pathlib import Path

from worldforge.blockdata.html_report import generate_block_attribute_report
from worldforge.blockdata.index import representative_block_index
from worldforge.storage._export_utils import DEFAULT_MINECRAFT_VERSION


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=DEFAULT_MINECRAFT_VERSION, help="Minecraft バージョン")
    parser.add_argument("--output", type=Path, help="出力 HTML パス")
    parser.add_argument("--top-mix-k", type=int, default=8, help="混合候補数（0 で省略）")
    parser.add_argument("--representative", action="store_true", help="検証用代表データを使用")
    args = parser.parse_args()
    if args.top_mix_k < 0:
        parser.error("--top-mix-k は 0 以上で指定してください")
    index = representative_block_index(args.version) if args.representative else None
    print(generate_block_attribute_report(
        args.output, version=args.version, index=index, top_mix_k=args.top_mix_k
    ))


if __name__ == "__main__":
    main()

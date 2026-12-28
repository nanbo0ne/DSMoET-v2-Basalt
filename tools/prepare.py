"""Prepare, test, then activate a user's own checkpoint. Never fetches a model."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Fidelity"))
from format_v2 import NAME, G, REVISION, disk_bytes, ensure, inspect_pack
from snapshot import check


def save_text(target, text):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=ROOT, delete=False) as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, target)


def read_path(value):
    if isinstance(value, Path):
        return value.expanduser().absolute()
    s = value.strip().strip('"').strip("'")
    if not s:
        raise ValueError("A path is required. No files were changed.")
    return Path(s).expanduser().absolute()


def enough_space(out):
    folder = out.parent
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    partial = out.with_name(out.name + ".partial")
    partial_bytes = partial.stat().st_size if partial.is_file() else 0
    need = disk_bytes() + 10 * G - min(disk_bytes(), partial_bytes)
    return folder.exists() and shutil.disk_usage(folder).free > need


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "source", type=Path, nargs="?", help="Extracted Preview directory (or existing v2 .basalt file)"
    )
    p.add_argument(
        "--output", type=Path, help="Destination .basalt file, default: models next to the launcher"
    )
    p.add_argument(
        "--context",
        type=int,
        default=204800,
        help="Acceptance context. Default 204800, in multiples of 128.",
    )
    p.add_argument(
        "--allow-drift",
        action="store_true",
        help="Permit different text on another CUDA build, still require functional tests",
    )
    args = p.parse_args()
    ensure(2048 <= args.context <= 204800 and not args.context % 128, "Invalid context")
    if not args.source:
        print("只读取本地文件，不会下载模型。可粘贴带引号的路径。")
        args.source = read_path(
            input("请输入首发版 46 个分片所在文件夹，或已转换的 v2 .basalt 文件路径：")
        )
    source = read_path(args.source)
    ensure(source.exists(), f"Path not found: {source}")
    if source.is_file() and source.suffix.lower() == ".basalt":
        ensure(not args.output, "Do not set --output when reusing an existing pack")
        output = source
    else:
        ensure(source.is_dir(), "Choose the folder containing the 46 .safetensors files")
        check(source, hashes=False)
        output = read_path(args.output) if args.output else ROOT / "models" / NAME
        if not output.is_file() and not enough_space(output):
            if args.output or not sys.stdin.isatty():
                raise OSError(
                    "Allow 118.17 GiB plus 10 GiB margin. Use --output X:\\models\\Preview.basalt."
                )
            print("默认位置空间不足，需要 118.17 GiB，并预留 10 GiB。")
            output = read_path(input("请输入有足够空间的输出文件夹路径：")) / NAME
    ensure(output.suffix.lower() == ".basalt", "The output filename must end in .basalt")
    print("目标模型文件", output, flush=True)
    # Run conversion in a child so even the offline GPU allocator is gone before acceptance.
    cmd = [sys.executable, "-B", "-u", str(ROOT / "tools/convert.py")]
    if output.exists():
        ensure(output.is_file(), "Invalid destination")
        print("文件已存在，将重新校验和实测。不会覆盖它。", flush=True)
        cmd.extend(["--verify", str(output)])
    else:
        cmd.extend([str(source), "--output", str(output), "--resume"])
    env = dict(os.environ, PYTHONUTF8="1", TOKENIZERS_PARALLELISM="false")
    subprocess.run(cmd, check=True, cwd=ROOT, env=env)
    pack = inspect_pack(output)
    stat = output.stat()
    print("准备在临时回环端口加载模型，测试普通对话、流式对话和思考分离。", flush=True)
    from check_inference import run

    report = asyncio.run(run(output, args.context, strict=not args.allow_drift))
    ensure(
        output.stat() == stat
        or (output.stat().st_size, output.stat().st_mtime_ns, output.stat().st_ino)
        == (stat.st_size, stat.st_mtime_ns, stat.st_ino),
        "File changed during testing",
    )
    report.update(
        revision=REVISION,
        strict=not args.allow_drift,
        bytes=pack.total_bytes,
        sections={k: d.hex() for k, (_, _, d) in pack.sections.items()},
    )
    selection = os.path.relpath(output, ROOT) if output.is_relative_to(ROOT) else str(output)
    save_text(ROOT / "acceptance.json", json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    save_text(ROOT / "model.path", selection + "\n")
    print("已通过验收。双击 Start-DSMoET-v2.cmd 打开浏览器和本机 API。", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("已中止，本次未切换模型。可重新运行以继续转换。")
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print(f"准备失败，未切换默认模型。{exc}", file=sys.stderr)
        raise SystemExit(1)

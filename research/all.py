"""PCで残りの計算をまとめて動かす。VALUE-001(6案)→ COMBO-001(決算を足した総当たり)の順。
  python research/all.py
終わった分は飛ばす。Ctrl+C で止めても、同じ行で続きから動く。~/stock-research は読むだけ。"""
import shutil, subprocess, sys
from pathlib import Path
H = Path(__file__).resolve().parent
DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "~/stock-research/data_std").expanduser()
JOBS = [("1/2 決算・割安さの6案", "value/pc.py", ["run", str(DATA)]), ("2/2 組み合わせの総当たり", "combo/grid.py", ["pc", str(DATA)])]


def busy():
    """lab.run が動いているか。"""
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if b"lab.run" in p.read_bytes().split(b"\0"): return True
        except OSError: pass
    return False


if __name__ == "__main__":
    if not (DATA / "bars").is_dir(): sys.exit(f"データが見つかりません: {DATA}")
    if busy(): sys.exit("lab.run go がまだ動いています。その画面で Ctrl+C を押して止めてから、もう一度この行を貼ってください。")
    if shutil.disk_usage(H).free < 1.2e9: sys.exit("空き容量が足りません(1.2GB 必要)。この行をそのまま貼って知らせてください。")
    for name, prog, args in JOBS:
        if (H / prog).with_name("result.txt").exists(): print(f"{name}: もう終わっているので飛ばします", flush=True); continue
        print(f"\n===== {name} =====", flush=True)
        try: code = subprocess.run([sys.executable, str(H / prog), *args]).returncode
        except KeyboardInterrupt: sys.exit("\n止めました。同じ行で続きから動きます。")
        if code: sys.exit(f"\n{name} が途中で止まりました。この画面の最後の20行を貼ってください。同じ行で続きから動きます。")
    print("\n===== ここから下を全部貼ってください =====")
    for name, prog, _ in JOBS: print(f"--- {name}\n" + (H / prog).with_name("result.txt").read_text(encoding="utf-8"))

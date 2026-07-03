import argparse
import importlib.util
import sys
from pathlib import Path


FM1_PARAMS_TEMPLATE = '''"""FM-1 MIDI 参数映射表 — 由 vaver test promote 自动生成，请勿手动编辑。"""


FM1_CC_MAP: dict[str, int] = {{
{cc_entries}
}}


FM1_NRPN_PARAMS: dict[str, tuple[int, int, int, int]] = {{
{nrpn_entries}
}}


FM1_PROGRAM_NAMES: dict[int, str] = {{
{program_entries}
}}
'''


def _load_csv(path: str) -> list[dict]:
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def promote_cc_coarse(csv_path: str) -> tuple[str, str]:
    rows = _load_csv(csv_path)
    cc_map: dict[str, int] = {}
    for row in rows:
        if row.get("has_effect", "").strip().lower() == "y":
            desc = row.get("description", "").strip()
            cc_num = int(row["cc_number"])
            if desc:
                key = desc.upper().replace(" ", "_").replace("-", "_")
                cc_map[key] = cc_num
    entries = ",\n".join(f'    "{k}": {v}' for k, v in sorted(cc_map.items()))
    return entries, ""


def promote_cc_fine(csv_path: str) -> tuple[str, str]:
    rows = _load_csv(csv_path)
    cc_map: dict[str, int] = {}
    param_map: dict[str, tuple] = {}
    for row in rows:
        cc_num = int(row["cc_number"])
        if cc_num not in cc_map:
            desc = row.get("sound_description", "").strip()
            if desc:
                key = desc.upper().replace(" ", "_").replace("-", "_")
                cc_map[key] = cc_num
    entries = ",\n".join(f'    "{k}": {v}' for k, v in sorted(cc_map.items()))
    return entries, ""


def promote_pc(csv_path: str) -> str:
    rows = _load_csv(csv_path)
    entries = []
    for row in rows:
        pc = int(row["sent_pc"])
        screen = row.get("screen_display", "").strip()
        if screen and screen != "SKIP":
            entries.append(f"    {pc}: \"{screen}\"")
    return ",\n".join(entries)


def run_promote(csv_file: str, target: str, dry_run: bool = False) -> None:
    csv_path = Path(csv_file)
    if not csv_path.exists():
        print(f"Error: {csv_file} not found.")
        return

    stem = csv_path.stem
    if "cc_coarse" in stem or "cc_fine" in stem:
        cc_entries, _ = promote_cc_coarse(str(csv_path))
        nrpn_entries = ""
        program_entries = ""
    elif "program_change" in stem:
        cc_entries = ""
        nrpn_entries = ""
        program_entries = promote_pc(str(csv_path))
    else:
        print(f"Unrecognized CSV: {csv_file}")
        return

    source = FM1_PARAMS_TEMPLATE.format(
        cc_entries=cc_entries,
        nrpn_entries=nrpn_entries,
        program_entries=program_entries,
    )

    if dry_run:
        print(source)
    else:
        target_path = Path(target)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(source, encoding="utf-8")
        print(f"Written to {target}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv_file")
    p.add_argument("--target", required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    run_promote(args.csv_file, args.target, args.dry_run)

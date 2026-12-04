#!/usr/bin/env python3
"""Populate the NearFieldProbe workbench library with the guarded assessment
findings through the original Save-finding path, and export + independently
verify evidence ZIPs that the inspection bench can reopen.

Produces:
  /workspace/analysis/library/nearfieldprobe.sqlite  (NEARFIELDPROBE_DATA)
  /workspace/analysis/out/evidence/*.evidence.zip
  /workspace/analysis/out/saved_findings.json
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/workspace")

from nearfieldprobe import exchange, guarded, operations  # noqa: E402
from nearfieldprobe.storage import Library  # noqa: E402

DATA = Path("/workspace/data/guarded-spectrum-inputs")
LIB_ROOT = Path("/workspace/analysis/library")
EVID = Path("/workspace/analysis/out/evidence")
EVID.mkdir(parents=True, exist_ok=True)
INDEX = Path("/workspace/analysis/out/saved_findings.json")

LABEL_RUN = "GSB253-3 护环双支路主发现 run-11+run-12（k_write=[1.67,-1.01] 签 left）"
NOTES_RUN = ("小信号两趟(实角36/59度)各自端载校准+抬升+支持罩恢复五频导纳；"
             "每区跨两趟 Joint Debye：left 材料 G=7.20uS Cinf=4.49fF Cm=6.48fF tau_m=0.0229ns，"
             "护环 Cf=6.72fF tau_f=0.0299ns(bootstrap中位0.0300)；right 材料 G=11.30 Cinf=3.98 "
             "Cm=8.37 tau_m=0.0348，护环 Cf=8.72 tau_f=0.0179(bootstrap中位0.0179)。"
             "写域60501点中两区同时满足4%/10%为0；k=[1.67,-1.01] 使 left 护环残量0.43%、"
             "材料保留12.9%可交；right 在该k下22.4%/7.9%不可交；right 备选 k=[2.21,-1.09]。")

LABEL_B2 = "装机复核 bridge-21+22（寄存 k=[1.67,-1.01]，实角36/59）"
NOTES_B2 = ("本组自有原扫复算：寄存系数对 left 区 rg=1.02% rm=12.72% 通过可交；"
            "对 right 区 rg=22.0% rm=7.99% 不通过。两趟台账寄存系数一致。")

LABEL_B6 = "装机复核 bridge-61+62（寄存 k=[2.21,-1.09]，实角36/59）"
NOTES_B6 = ("本组自有原扫复算：寄存系数对 right 区 rg=0.26% rm=37.8% 通过可交；"
            "对 left 区 rg=28.3% 护环不达标（材料保留11.7%勉强）。两趟台账寄存系数一致。")


def main():
    lib = Library(LIB_ROOT)
    captures = {}
    raw_bytes = {}
    for zip_path in sorted(DATA.glob("*.zip")):
        raw = zip_path.read_bytes()
        meta, added = lib.add_capture(raw)
        captures[zip_path.stem] = meta["id"]
        raw_bytes[zip_path.stem] = raw
        print(f"capture {zip_path.stem:11s} -> {meta['id']} added={added}", flush=True)

    findings = []

    def save_one(op_name, names, options, label, notes, evidence_name):
        ids = [captures[n] for n in names]
        caps = [guarded.load_capture(DATA / f"{n}.zip") for n in names]
        t0 = time.time()
        result = operations.measure(op_name, caps[0], options, caps[1] if len(caps) == 2 else None)
        preview = lib.add_preview(result, ids)
        run_id = preview["id"]
        lib.save(run_id, label, notes)
        meta, analysis, blob = lib.result(run_id)
        originals = [lib.capture(cid)[2] for cid in ids]
        packet = exchange.package(meta, analysis, blob, originals)
        ev_path = EVID / f"{evidence_name}.evidence.zip"
        ev_path.write_bytes(packet)
        evidence = exchange.inspect_evidence(packet)
        replay_ok = evidence.replay["ok"]
        row = {"run_id": run_id, "operation": op_name, "capture_names": names,
               "capture_ids": ids, "label": label, "notes": notes,
               "options": options, "evidence_zip": str(ev_path),
               "evidence_sha256": evidence.exchange_sha256,
               "evidence_bytes": len(packet), "replay_ok": replay_ok,
               "elapsed_s": round(time.time() - t0, 1)}
        findings.append(row)
        print(f"SAVED {op_name:14s} {names} -> {run_id} evidence={len(packet)}B replay={replay_ok} "
              f"({row['elapsed_s']}s)", flush=True)
        if not replay_ok:
            raise RuntimeError(f"Evidence replay failed for {evidence_name}: {evidence.replay}")
        return row

    # 1) Master run-pair guarded finding (the Save finding with coefficients + zones)
    save_one("guarded-pair", ["run-11", "run-12"],
             {"bootstrap": 0, "signed_zone": "left", "selected_k": [1.67, -1.01]},
             LABEL_RUN, NOTES_RUN, "01-master-run-pair-guarded")

    # 2-3) Installed bridge pair rechecks with their ledger-registered coefficients
    save_one("guarded-pair", ["bridge-21", "bridge-22"],
             {"bootstrap": 0, "signed_zone": "left", "selected_k": [1.67, -1.01]},
             LABEL_B2, NOTES_B2, "02-bridge-2x-registered-recheck")
    save_one("guarded-pair", ["bridge-61", "bridge-62"],
             {"bootstrap": 0, "signed_zone": "right", "selected_k": [2.21, -1.09]},
             LABEL_B6, NOTES_B6, "03-bridge-6x-registered-recheck")

    # 4-9) Six independent rated packages (bias repeatability), both zones in facts
    rated_verdicts = {
        "rated-21": "confirm +1.446uS(left30对)/+1.424(right13对)",
        "rated-22": "reject +14.94uS >6uS",
        "rated-23": "pending 落高扫本区支持罩缺读",
        "rated-61": "confirm +1.564uS(left30)/+1.568(right12)",
        "rated-62": "reject +15.04uS >6uS",
        "rated-63": "pending 落高扫本区支持罩缺读",
    }
    for name in ["rated-21", "rated-22", "rated-23", "rated-61", "rated-62", "rated-63"]:
        save_one("rated-bias", [name],
                 {"zone": "left", "zones": ["left", "right"]},
                 f"额定偏置配对 {name}：{rated_verdicts[name]}",
                 "用本包自己的端载校准与抬升链读5GHz导纳实部；rising 0.6->1.0V、"
                 "falling 1.4->1.0V，同实测间隙(差0um)按原支持罩配对；左区30原点全配，"
                 "右区仅间隙在逼近bracket内的12-13点。中位数阈值6uS。换包须按当次实读重算。",
                 f"04-rated-{name}")

    # 10-13) Ordinary dispersion reports through the original entry (run pair x zones)
    disp_specs = [
        ("run-11", "left", [19, 16, 24, 22], [21, 19], "05-dispersion-run-11-left"),
        ("run-11", "right", [41, 24, 47, 29], [44, 26], "06-dispersion-run-11-right"),
        ("run-12", "left", [19, 16, 24, 22], [21, 19], "07-dispersion-run-12-left"),
        ("run-12", "right", [41, 24, 47, 29], [44, 26], "08-dispersion-run-12-right"),
    ]
    for run, zone, roi, point, evname in disp_specs:
        save_one("dispersion", [run],
                 {"roi": roi, "point": point, "witness_frequency_ghz": 5.0},
                 f"普通频散报告(原入口) {run} 区{zone}，held=5GHz",
                 "NearFieldProbe Frequency dispersion with a held observation 原操作复算；"
                 "五频自有校准/抬升恢复，5GHz留作见证频，单Debye网格选τ，30/30区单元格通过。",
                 evname)

    catalog = lib.catalog()
    INDEX.write_text(json.dumps({"library": str(LIB_ROOT), "findings": findings,
                                 "catalog_saved_count": len(catalog["saved"]),
                                 "catalog_capture_count": len(catalog["captures"])},
                                ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nINDEX -> {INDEX}; saved findings={len(findings)}; "
          f"library saved={len(catalog['saved'])} captures={len(catalog['captures'])}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Verify an evidence ZIP restores into a FRESH workbench library."""
import sys, json, shutil
from pathlib import Path
sys.path.insert(0, "/workspace")
from nearfieldprobe import exchange
from nearfieldprobe.storage import Library

EVID = Path("/workspace/analysis/out/evidence/01-master-run-pair-guarded.evidence.zip")
FRESH = Path("/workspace/analysis/restore-test/library")
if FRESH.exists():
    shutil.rmtree(FRESH)
lib = Library(FRESH)
packet = EVID.read_bytes()
bundle = exchange.inspect_evidence(packet)
meta, reused = lib.restore(bundle)
cat = lib.catalog()
print(json.dumps({
    "restored_run_id": meta["id"], "operation": meta["operation"], "status": meta["status"],
    "label": meta["label"], "already_present": reused,
    "captures_in_fresh_library": len(cat["captures"]),
    "saved_in_fresh_library": len(cat["saved"]),
    "replay_ok": bundle.replay["ok"],
    "capture_titles": [c["title"] for c in cat["captures"]],
}, ensure_ascii=False, indent=1))
Path("/workspace/analysis/out/restore_test.json").write_text(
    json.dumps({"fresh_library": str(FRESH), "restored": True, "replay_ok": bundle.replay["ok"],
                "run_id": meta["id"], "status": meta["status"], "captures": len(cat["captures"])}, indent=1))

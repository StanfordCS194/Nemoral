from __future__ import annotations

import json
import os
from pathlib import Path

from src.data_curation.graph import invoke_data_curation_graph


DEFAULT_HANDOFF_PATH = (
    Path("artifacts")
    / "data_generator"
    / "test_mode_c_web_robust"
    / "raw_handoff_data.json"
)
DEFAULT_OUTPUT_DIR = Path("artifacts") / "data_curation" / "live_mode_c_qwen_run"


def main() -> int:
    handoff_path = Path(os.getenv("DATA_CURATION_HANDOFF_PATH", str(DEFAULT_HANDOFF_PATH)))
    output_dir = Path(os.getenv("DATA_CURATION_ARTIFACT_DIR", str(DEFAULT_OUTPUT_DIR)))

    if not handoff_path.exists():
        raise FileNotFoundError(f"Missing handoff artifact: {handoff_path}")

    os.environ.setdefault("DATA_CURATION_ARTIFACT_DIR", str(output_dir))
    os.environ.setdefault("DATA_CURATION_CONTINUE_ON_CHUNK_ERROR", "1")

    result = invoke_data_curation_graph(str(handoff_path))
    manifest_path = output_dir / "manifest.json"

    print("")
    print("[live-run] Data curation completed.")
    print(f"[live-run] Handoff:   {handoff_path}")
    print(f"[live-run] Output:    {output_dir}")
    print(f"[live-run] Manifest:  {manifest_path}")
    print(f"[live-run] Passed:    {result['validation_report']['passed']}")
    print(f"[live-run] Dataset:   {json.dumps(result['dataset'], ensure_ascii=True)}")
    print(f"[live-run] Issues:    {json.dumps(result['validation_report']['issues'], ensure_ascii=True)}")
    print("")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

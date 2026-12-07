"""Run the sole pipeline in an isolated process owned by the web queue."""

import sys
import traceback
from pathlib import Path

from .io_utils import read_json, write_json
from .pipeline import transcribe
from .runtime.output import write_result


def main():
    root, run_id = Path(sys.argv[1]), sys.argv[2]
    folder = root / ".web-data/runs" / run_id
    request = read_json(folder / "request.json")
    try:
        if request["config"]["pipeline"] != "cohere-gipformer":
            raise ValueError("Web chỉ chạy pipeline Cohere + Gipformer + Pyannote")
        result = transcribe(
            folder / "source" / request["source_name"],
            folder / "pipeline",
            models_dir=root / "models",
            progress_file=folder / "progress.json",
        )
        result["source"] = request["source_name"]
        paths = write_result(result, Path("result"), folder, overwrite=False)
        assert all(path.is_file() for path in paths)
        write_json(
            folder / "progress.json",
            {
                "stage": "completed",
                "completed": len(result["segments"]),
                "total": len(result["segments"]),
            },
        )
        return 0
    except Exception as error:  # noqa: BLE001 -- worker error is reported to the UI.
        write_json(folder / "error.json", {"message": f"{type(error).__name__}: {error}"})
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

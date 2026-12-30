"""Start a loopback-only browser session without a conflicting fixed port."""

import json
import sys
import time
import webbrowser
from pathlib import Path
from threading import Timer

import torch
from werkzeug.serving import make_server

from app import create_app

if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    t = time.monotonic()
    app = create_app()
    if "--diagnose" in sys.argv:
        path = Path("PC_Compatibility.json")
        record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        from PIL import Image

        score = app.extensions["detector"].score(Image.new("RGB", (256, 256), "gray"))
        if not 0 <= score <= 1:
            raise RuntimeError("Model self-test failed")
        record.update(
            torch_version=str(torch.__version__),
            inference_device="CPU",
            model_load_and_test_seconds=round(time.monotonic() - t, 2),
        )
        path.write_text(json.dumps(record, indent=2), encoding="utf8")
        print("IMAGEGUARD 4 verified on", record["inference_device"], flush=True)
        if "--check-only" in sys.argv:
            sys.exit(0)
    with make_server("127.0.0.1", 0, app, threaded=True) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"IMAGEGUARD 4 is available at {url}", flush=True)
        Timer(0.5, webbrowser.open, args=(url,)).start()
        server.serve_forever()

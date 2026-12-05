"""Bundle the already trained causal implementation and exact weight file for transfer."""

import hashlib, io, tarfile, json, os, gzip
from pathlib import Path

D = Path(__file__).resolve().parent


def package():
    raw = D.parents[1] / "cfa-restoration/raw_camera"
    files = {p: D / p for p in ("camera.py", "publish.py", "kernels.cpp", "DEPLOY.md")}
    files.update(
        {
            "raw_camera/" + p: raw / p
            for p in (
                "__init__.py",
                "runtime.py",
                "history.py",
                "mosaic.py",
                "weights.pt",
                "calibration.json",
            )
        }
    )
    files["selection.json"] = D.parent / "selection.json"
    dest = D / "mosaic-rggb12-runtime.tar.gz"
    with (
        dest.open("wb") as stream,
        gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as f,
    ):
        content = {name: path.read_bytes() for name, path in files.items()}
        content["SHA256SUMS"] = "".join(
            hashlib.sha256(data).hexdigest() + "  " + name + "\n"
            for name, data in sorted(content.items())
        ).encode()
        for name, data in sorted(content.items()):
            info = tarfile.TarInfo("mosaic_runtime/" + name)
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o644
            f.addfile(info, io.BytesIO(data))
    (D / "package.sha256").write_text(
        hashlib.sha256(dest.read_bytes()).hexdigest() + "  " + dest.name + "\n"
    )


if __name__ == "__main__":
    package()

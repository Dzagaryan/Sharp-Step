"""Make a relocatable runtime and recheck it in an isolated interpreter."""
from pathlib import Path
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
FILES = ("camera-fp16.onnx", "camera-fp32.onnx", "graphs.json", "history.py", "mosaic.py",
         "camera.py", "device_bench.py", "fixture.npz")
GUIDE = """# SharpStep compact RGGB12 camera

Run from this directory. CPU requires NumPy and OpenCV DNN with DIS optical flow.
Run sha256sum -c SHA256SUMS before use.

python device_bench.py --backend opencv --model camera-fp32.onnx --output cpu.json

On a Jetson with CUDA-enabled PyTorch, TensorRT and OpenCV, use the device's trtexec.
TensorRT 10: trtexec --onnx=camera-fp16.onnx --stronglyTyped --saveEngine=camera.plan --skipInference
TensorRT 11: trtexec --onnx=camera-fp16.onnx --saveEngine=camera.plan --skipInference
python device_bench.py --backend tensorrt --model camera.plan --hz 30 --output jetson.json

Input is one unpacked linear RGGB12 plane, 216 rows by 384 columns, uint16. The --input npz
contains raw[N,H,W], centers[N] in increasing seconds, light (white photoelectrons per 8ms),
ms (exposure duration), black and white (native 12-bit code values). Scalar settings can be arrays[N].
The optional expected[N,H,W,3] is an independently generated RGB8 reference.
The bundled fixture contains simulated RAW and outputs from the released CPU TorchScript.
Each replay resets causal history. RAW-ready to receiver timing includes host preprocessing,
on-device inference, returning full RGB8 to host, and transport to a separate host process.
"""


def main():
    archive = HERE / "sharpstep-camera-onnx.tar.gz"
    files = {f:(HERE/f).read_bytes() for f in FILES}
    files["README.md"] = GUIDE.encode()
    digest = lambda b: hashlib.sha256(b).hexdigest()
    files["SHA256SUMS"] = "".join(f"{digest(blob)}  {name}\n" for name, blob in sorted(files.items())).encode()
    with tarfile.open(archive, "w:gz") as ar:
        for name, blob in sorted(files.items()):
            info = tarfile.TarInfo(f"camera-onnx/{name}")
            info.size = len(blob)
            ar.addfile(info, io.BytesIO(blob))
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)/"camera-onnx"
        with tarfile.open(archive) as ar:
            ar.extractall(work,filter="data")
        subprocess.run(["sha256sum","-c","SHA256SUMS"],cwd=root, check=True, stdout=subprocess.DEVNULL)
        env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
        env.pop("PYTHONPATH",None)
        for tag in ("fp32","fp16"):
            subprocess.run([sys.executable,"device_bench.py","--backend","opencv","--model",f"camera-{tag}.onnx",
                            "--repeats","1","--output",tag+".json"],cwd=root,env=env,check=True)
        checks = {tag:json.loads((root/(tag+".json")).read_text()) for tag in ("fp32","fp16")}
        assert all(c["frames"]==12 and c["reference_max_lsb"]<=1 for c in checks.values())
    (HERE/"package-check.json").write_text(json.dumps({"sha256":digest(archive.read_bytes()),
             "bytes":archive.stat().st_size,"isolated":checks},indent=2)+"\n")


if __name__ == "__main__":
    main()

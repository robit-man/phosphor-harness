"""Prepare the pinned Neural Commits native CPU runner for this GGUF installation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from sophon_harness.control import read_json, write_file
from sophon_harness.neural_memory import fingerprint
from sophon_harness.voice_enrollment import fingerprint as sha_file


def prepare(root, sources, llama, model, voice_python, origin, pins=None):
    binary_dir = llama.resolve().parent
    native = root / "neural-runtime"
    native.mkdir(parents=True, exist_ok=True, mode=0o700)
    dependencies = ["libllama.so", "libggml.so", "libggml-base.so", "libggml-cpu.so"]
    for name in dependencies:
        if not (binary_dir / name).is_file():
            raise RuntimeError(f"Native Neural Commits requires {name} from the model runtime")
    base = sources / "neural_commits"
    bridge = sources / "neural_commits_bridge"
    if pins is not None:
        for name, checkout in (("neural_commits", base), ("neural_commits_bridge", bridge)):
            revision = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"],
                                      capture_output=True, text=True).stdout.strip()
            if revision != pins[name]["commit"]:
                raise RuntimeError(f"Pinned source {name} is unavailable; authorize Git access and retry the installer")
    source = base / "tools/ncq2_gguf.c"
    hashes = {name: sha_file(binary_dir / name) for name in dependencies}
    hashes["runner"] = sha_file(source)
    hashes["python_runner"] = sha_file(base / "tools/ncq2_gguf.py")
    hashes["projector"] = sha_file(bridge / "src/neural_commits_bridge/projector.py")
    binding = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    path = root / "neural-commits-runtime.json"
    previous = read_json(path, {})
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": os.pathsep.join(
        [str(base / "src"), str(base / "tools"), str(bridge / "src")])}
    subprocess.run([str(voice_python), "-c", "from ncq2_gguf import GgufRunner; from neural_commits_bridge.projector import consensus"],
                   env=environment, check=True, timeout=60, stdout=subprocess.DEVNULL)
    runtime = native / binding[:24]
    runtime.mkdir(mode=0o700, exist_ok=True)
    for name in dependencies:
        link = runtime / name
        if not link.exists():
            link.symlink_to(binary_dir / name)
        # The loader resolves the SONAME as well as the unversioned filename.
        actual = (binary_dir / name).resolve()
        soname = name + ".0"
        soname_link = runtime / soname
        if not soname_link.exists():
            soname_link.symlink_to(actual)
    for dependency in binary_dir.glob("libggml-*.so*"):
        link = runtime / dependency.name
        if not link.exists():
            link.symlink_to(dependency.resolve())
    library = runtime / "libncq2.so"
    if not library.is_file():
        llama_source = sources / "llama_cpp"
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-I", str(llama_source / "include"),
                        "-I", str(llama_source / "ggml/include"), str(source), "-L", str(binary_dir),
                        "-Wl,-rpath,$ORIGIN", "-lllama", "-lggml", "-lggml-base", "-o", str(library)], check=True)
    model_stat = fingerprint(model)
    model_sha = previous.get("model_sha256") if previous.get("model_stat") == model_stat else None
    if not model_sha:
        model_sha = "sha256:" + sha_file(model)
    identity = hashlib.sha256((model_sha + binding + sha_file(library)).encode()).hexdigest()[:32]
    config = {"binding": identity, "model": str(model.resolve()), "model_sha256": model_sha, "model_stat": model_stat,
              "library": str(library), "cpu_plugin": str(runtime / "libggml-cpu.so"), "source": str(base / "src"),
              "tools": str(base / "tools"), "bridge": str(bridge / "src"), "origin": origin,
              "voice_python": str(voice_python), "model_alias": "phosphor"}
    write_file(path, json.dumps(config, indent=2) + "\n")
    (root / "neural-commits-unavailable.json").unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--llama", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--voice-python", type=Path, required=True)
    parser.add_argument("--pins", type=Path, required=True)
    parser.add_argument("--origin", default="http://127.0.0.1:18215")
    args = parser.parse_args()
    try:
        prepare(args.root, args.sources, args.llama, args.model, args.voice_python, args.origin,
                json.loads(args.pins.read_text()))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        (args.root / "neural-commits-runtime.json").unlink(missing_ok=True)
        write_file(args.root / "neural-commits-unavailable.json", json.dumps({"reason": str(error)[:400]}) + "\n")
        raise


if __name__ == "__main__":
    main()

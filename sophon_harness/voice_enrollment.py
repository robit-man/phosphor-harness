"""Bake the original Sophon codec, mel and speaker conditioning on CPU."""

from argparse import ArgumentParser
import hashlib
import os
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


FRONTEND_REVISION = "5b0a4d19ff6f896c69e1752fb33dfc7ebe34ab6a"
FRONTEND_URL = f"https://huggingface.co/adventists-ai/Sophon-Realtime-32B-Tag/resolve/{FRONTEND_REVISION}/talker/"
ASSETS = {
    "speech_tokenizer_v3.onnx": (969451503, "23236a74175dbdda47afc66dbadd5bcb41303c467a57c261cb8539ad9db9208d"),
    "campplus.onnx": (28303423, "a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73"),
}


def fingerprint(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for data in iter(lambda: stream.read(1024**2), b""):
            digest.update(data)
        return digest.hexdigest()


def frontend_assets(directory, names=None):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in names or ASSETS:
        size, expected = ASSETS[name]
        path = directory / name
        if path.is_file() and path.stat().st_size == size and fingerprint(path) == expected:
            continue
        if shutil.disk_usage(directory).free < size:
            raise ValueError("Free at least 1 GB of disk to download the Sophon clone frontend.")
        with NamedTemporaryFile(dir=directory, prefix=f".{name}-", delete=False) as temporary:
            staging = Path(temporary.name)
            try:
                digest = hashlib.sha256()
                remaining = size
                with urlopen(FRONTEND_URL + name, timeout=30) as response:
                    while data := response.read(min(1024**2, remaining + 1)):
                        remaining -= len(data)
                        if remaining < 0:
                            raise ValueError("Unexpected Sophon clone asset size.")
                        temporary.write(data)
                        digest.update(data)
                if remaining or digest.hexdigest() != expected:
                    raise ValueError("Sophon clone frontend verification failed.")
                temporary.close()
                staging.replace(path)
            finally:
                staging.unlink(missing_ok=True)


def require_memory():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1]) * 1024
            break
    else:
        raise ValueError("Could not measure available memory for clone preparation.")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            mount = Path("/sys/fs/cgroup")
            scope = mount / line[3:].lstrip("/")
            for group in (scope, *scope.parents):
                if not group.is_relative_to(mount):
                    break
                limit = group / "memory.max"
                if limit.is_file():
                    cap = limit.read_text().strip()
                    if cap != "max":
                        available = min(available, int(cap) - int((group / "memory.current").read_text()))
            break
    if available < 4 * 1024**3:
        raise ValueError("Phosphor needs 4 GiB of available system memory to prepare a new clone.")


def bake(reference, upstream, model, frontend, output):
    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    from safetensors import safe_open
    from safetensors.torch import save_file
    import torch
    from torch.nn import functional as F
    from torchaudio import functional as audio
    from torchaudio.compliance.kaldi import fbank

    from training_suite.sophon_voice_profiles import VoicePrompt

    sys.path.insert(0, str(upstream))
    from sophon_expressive.cosyvoice_lite.prelookahead import PreLookaheadLayer

    torch.set_num_threads(2)
    speech, rate = sf.read(reference, dtype="float32")
    if rate != 16000 or speech.ndim != 1 or not 80000 <= len(speech) <= 192000:
        raise ValueError("Expected a five-to-twelve-second 16 kHz mono voice reference.")
    if np.sqrt(np.mean(speech**2)) < 1e-4:
        raise ValueError("The voice clip is silent.")
    wav = torch.from_numpy(speech)[None]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.add_session_config_entry("session.disable_prepacking", "1")

    def session(asset):
        return ort.InferenceSession(str(frontend / asset), sess_options=options, providers=["CPUExecutionProvider"])

    # Match the original CosyVoice frontend's Slaney filter banks and time bases.
    def mel_bank(sr, n_fft, n_mels):
        return audio.melscale_fbanks(n_fft // 2 + 1, 0., sr / 2, n_mels, sr, norm="slaney", mel_scale="slaney").T

    spectrum = torch.stft(wav, 400, 160, window=torch.hann_window(400), return_complex=True)
    token_mel = (mel_bank(16000, 400, 128) @ spectrum[..., :-1].abs().square()).clamp_min(1e-10).log10()
    token_mel = ((torch.maximum(token_mel, token_mel.max() - 8.) + 4.) / 4.).numpy()
    tokenizer = session("speech_tokenizer_v3.onnx")
    token_input, length_input = tokenizer.get_inputs()
    codes = tokenizer.run(None, {token_input.name: token_mel,
                                 length_input.name: np.array([token_mel.shape[-1]], dtype=np.int32)})[0]
    del tokenizer
    count = 108
    if codes.size < count or int(codes.min()) < 0 or int(codes.max()) >= 6561:
        raise ValueError("The reference did not produce enough valid Sophon speech frames.")

    wav24 = audio.resample(wav, 16000, 24000)
    padded = F.pad(wav24[None], (720, 720), mode="reflect")[0]
    spectrum = torch.stft(padded, 1920, 480, window=torch.hann_window(1920), center=False, return_complex=True)
    magnitudes = (torch.view_as_real(spectrum).square().sum(-1) + 1e-9).sqrt()
    prompt_mel = (mel_bank(24000, 1920, 80) @ magnitudes).clamp_min(1e-5).log()
    features = fbank(wav, num_mel_bins=80, dither=0, sample_frequency=16000)
    features -= features.mean(0, keepdim=True)
    speaker = session("campplus.onnx")
    embedding = torch.tensor(speaker.run(None, {speaker.get_inputs()[0].name: features[None].numpy()})[0],
                             dtype=torch.float32).reshape(1, -1)
    layer = PreLookaheadLayer(in_channels=80, channels=1024, pre_lookahead_len=3).eval()
    with safe_open(model / "e2/model.safetensors", framework="pt", device="cpu") as weights:
        table = weights.get_tensor("adapter.emb.weight").float()
        layer.load_state_dict({key.removeprefix("adapter.pla."): weights.get_tensor(key)
                               for key in weights.keys() if key.startswith("adapter.pla.")})
    with torch.inference_mode():
        tokens = torch.from_numpy(codes.reshape(1, -1)[:, :count]).long()
        projected = layer(F.embedding(tokens, table)).repeat_interleave(2, dim=1).transpose(1, 2)
        save_file({"prompt_mu.en": projected.contiguous(), "prompt_mel.en": prompt_mel[..., :2 * count].contiguous(),
                   "spk.en": F.normalize(embedding, dim=-1)}, output)
    VoicePrompt.from_baked_payload(output.read_bytes())


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ("reference", "upstream", "model", "frontend", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("voice enrollment requires a CPU-only subprocess")
    try:
        require_memory()
        frontend_assets(args.frontend)
        require_memory()
        bake(args.reference, args.upstream, args.model, args.frontend, args.output)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

"""Exercise the plugin over its real stdio RPC with synthetic, non-speech clips.

python tests/profile_smoke.py target/debug/plugin ../YaJarvis/models
"""
import base64
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np


def check_features(models):
    # Compare against YaJarvis's streaming reference, excluding the padded tail.
    golden = models.parent / "jarvisd/testdata/oww-stream.bin"
    if not golden.is_file():
        return
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib/assets"))
    from finetune_oww import Features
    seed = 17
    signal = []
    for _ in range(80 * 1280):
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        signal.append(seed >> 16)
    pcm = np.array(signal, dtype="<u2").view("<i2").astype(np.float32) / 32768
    expected = np.fromfile(golden, "<f4").reshape(-1, 97)[:, :96]
    actual = Features(models / "oww.bin", "cpu").windows(pcm, 1, context=0)
    np.testing.assert_allclose(actual[:len(expected)].numpy(), expected, atol=0.05, rtol=0)


def exercise(plugin, models, root):
    data = root / "plugins/training/data"
    profiles = data / "wake-profiles"
    profiles.mkdir(parents=True)
    shutil.copy(models / "oww.bin", root)
    shutil.copy(models / "wake.bin", root)
    profile = "ab" * 16
    phrase = "Орион".encode()
    # Exactly the linear two-unit head used by local enrollment.
    params = [0.5] * 10 + [0.0] * (16 * 96) + [-0.0] * (16 * 96)
    params += [0.0, -0.0, 1, 0, 0, 1, 0, 0, 1, -1, 0]
    head = struct.pack("<4sIII", b"OWWH", 16, 96, 2) + np.array(params, "<f4").tobytes()
    header = b"JWP1" + struct.pack("<H", len(phrase)) + phrase
    (profiles / (profile + ".bin")).write_bytes(header + head)
    proc = subprocess.Popen([plugin], cwd=data, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def call(method, **args):
        if method.startswith("training."):
            args.update(operation=method, profile_id=profile)
            method = "training.profile"
        request = json.dumps(dict(id=1, method=method, params=args)).encode()
        proc.stdin.write(struct.pack("<I", len(request)) + request)
        proc.stdin.flush()
        size, = struct.unpack("<I", proc.stdout.read(4))
        reply = json.loads(proc.stdout.read(size))
        assert "error" not in reply, reply.get("error")
        return reply["result"]

    try:
        call("init", api=2, id="training", core_data=str(root))
        for i in range(12):
            freq = (350 if i % 2 else 1200) + i * 2
            x = np.sin(np.arange(48000) * (2 * np.pi * freq / 16000)) * 3000
            x[:32000] = 0
            pcm = base64.b64encode(x.astype("<i2").tobytes()).decode()
            call("training.review_wake", wake_id=f"w{i}", label="pos" if i % 2 else "false",
                 limit=10, pcm=pcm)
        snap = call("training.records")
        assert snap["can_refine"] and snap["counts"]["pos"] == snap["counts"]["false"] == 6
        tuned = base64.b64decode(call("training.refine", sensitivity=5))
        assert len(tuned) == len(head) and tuned[:56] == head[:56] and tuned != head
        # New profiles start with their own dataset.
        original = profiles / (profile + ".bin")
        profile = "cd" * 16
        (profiles / (profile + ".bin")).write_bytes(header + tuned)
        assert call("training.records")["local"] == 0
        for model in (head, (models / "wake_oww.bin").read_bytes(), (models / "wake.bin").read_bytes()):
            profile = "ab" * 16
            original.write_bytes(header + model)
            archive = root / "records.zip"
            archive.touch()
            call("training.archive", sensitivity=5, file=str(archive))
            dest = root / model[:4].decode()
            with zipfile.ZipFile(archive) as z:
                assert z.read("wake.bin") == model
                assert json.loads(z.read("wake.json"))["phrase"].encode() == phrase
                z.extractall(dest)
            subprocess.run([sys.executable, str(dest / "finetune.py"), "--steps", "2",
                            "--batch", "4"], check=True)
            out = (dest / "wake_new.bin").read_bytes()
            assert out != model and out.startswith((b"OWWH", b"JKWS1"))
            if out.startswith(b"OWWH"):
                assert np.isfinite(np.frombuffer(out[16:], "<f4")).all()
        call("shutdown")
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)


if __name__ == "__main__":
    check_features(Path(sys.argv[2]))
    with tempfile.TemporaryDirectory() as tmp:
        exercise(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(tmp))

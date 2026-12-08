"""ORT session cache for serving exported ONNX graphs.

Loads the release manifest, builds one InferenceSession per MSR bin,
routes images by aspect ratio.  Execution providers are picked from
whatever is actually installed: TensorRT first (if the Python package and
engine library both resolve), then CUDA, then CPU.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..decoding.codec import CTCCodec
from ..decoding.postprocess import to_reading
from ..imaging.sources import image_files, read_rgb
from ..imaging.transforms import MSRTransform, build_transforms, fit_pad
from ..utils.results import Prediction
from ..utils.security import file_sha256

log = logging.getLogger(__name__)


def _pick_providers() -> list[str]:
    """Pick the best ORT execution provider actually available."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("onnxruntime is required for ONNX inference") from exc

    available = set(ort.get_available_providers())
    preferred = (
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    )
    chosen = [p for p in preferred if p in available]
    return chosen or ["CPUExecutionProvider"]


class OnnxReader:
    """Inference against an exported ``release.json`` directory.

    ``path`` is the directory containing ``release.json`` and the ONNX
    files it references.  SHA-256s in the manifest are verified at open
    time, so a tampered file fails loudly rather than silently returning
    the wrong predictions.
    """

    def __init__(
        self,
        release_dir: str | Path,
        *,
        providers: Sequence[str] | None = None,
        codec: CTCCodec | None = None,
        verify: bool = True,
    ) -> None:
        import onnxruntime as ort

        release_dir = Path(release_dir)
        manifest_path = release_dir / "release.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"release.json not found under {release_dir}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.manifest = manifest
        self.codec = codec or CTCCodec()
        self.providers = list(providers or _pick_providers())
        log.info("ORT providers: %s", ", ".join(self.providers))

        self._bins: list[dict[str, Any]] = []
        self._sessions: dict[str, ort.InferenceSession] = {}
        self._transforms: dict[str, Any] = {}
        for entry in manifest["bins"]:
            onnx_path = release_dir / Path(entry["onnx"]).name
            if not onnx_path.is_file():
                raise FileNotFoundError(onnx_path)
            if verify:
                actual = file_sha256(onnx_path)
                if actual.lower() != entry["sha256"].lower():
                    raise ValueError(
                        f"SHA mismatch for {onnx_path}: expected "
                        f"{entry['sha256']}, got {actual}"
                    )
            sess = ort.InferenceSession(str(onnx_path), providers=self.providers)
            bin_info = dict(
                name=entry["bin"],
                min_ar=entry.get("min_ar", 0.0),
                max_ar=entry["max_ar"],
                height=entry["height"],
                width=entry["width"],
                feature_h=entry["height"] // 8,
                timesteps=entry["timesteps"],
            )
            self._bins.append(bin_info)
            self._sessions[entry["bin"]] = sess
            self._transforms[entry["bin"]] = build_transforms(
                int(entry["height"]),
                int(entry["width"]),
                training=False,
                aug_level="none",
                pad_mode="edge",
            )

    @property
    def bins(self) -> list[dict[str, Any]]:
        return [dict(b) for b in self._bins]

    def _select_bin(self, h: int, w: int) -> dict[str, Any]:
        from ..config import select_msr_bin

        return select_msr_bin(h, w, self._bins)

    def predict_image(self, path: str | Path) -> Prediction:
        img = read_rgb(path)
        binfo = self._select_bin(img.shape[0], img.shape[1])
        tensor = self._transforms[binfo["name"]](image=img)["image"].numpy()
        tensor = np.expand_dims(tensor, 0)
        sess = self._sessions[binfo["name"]]
        log_probs = sess.run(None, {"image": tensor})[0][0]
        text, conf, per_char = self.codec.decode_with_conf(log_probs)
        return Prediction(
            filename=Path(path).name,
            literal=text,
            reading=to_reading(text),
            confidence=conf,
            per_char=tuple(per_char),
            bin=binfo["name"],
        )

    def predict_dir(self, source: str | Path, batch: int = 32):
        """Stream predictions for a directory, batching per bin."""
        pending: dict[str, list[tuple[Path, np.ndarray, dict[str, Any]]]] = {}

        def _flush(bin_name: str):
            items = pending.pop(bin_name, [])
            if not items:
                return
            stacked = np.stack([t for _, t, _ in items])
            sess = self._sessions[bin_name]
            log_probs = sess.run(None, {"image": stacked})[0]
            for (path, _, binfo), lp in zip(items, log_probs, strict=True):
                text, conf, per_char = self.codec.decode_with_conf(lp)
                yield Prediction(
                    filename=path.name,
                    literal=text,
                    reading=to_reading(text),
                    confidence=conf,
                    per_char=tuple(per_char),
                    bin=binfo["name"],
                )

        for path in image_files(source):
            img = read_rgb(path)
            binfo = self._select_bin(img.shape[0], img.shape[1])
            tensor = self._transforms[binfo["name"]](image=img)["image"].numpy()
            bucket = pending.setdefault(binfo["name"], [])
            bucket.append((path, tensor, binfo))
            if len(bucket) >= batch:
                yield from _flush(binfo["name"])

        for bin_name in list(pending):
            yield from _flush(bin_name)

"""PaddleOCR wrapper with isolated `.venv-paddle` worker and local disk cache.

This module performs OCR text recognition ONLY (`read(image) -> list[TextLine]`).
Cell assignment lives in `src.postprocess.assign`.
"""

from __future__ import annotations

import atexit
import base64
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from contextlib import redirect_stdout
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any

import numpy as np
from filelock import FileLock

# Ensure `src` is importable when executed directly as a worker script
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from src.config.types import TextLine
except ImportError:

    @dataclass(frozen=True)
    class TextLine:  # type: ignore[no-redef]
        bbox: list[float]
        text: str
        conf: float | None = None
        frame: str = "crop"


try:
    from paddleocr import PaddleOCR, TextRecognition
except ImportError:
    PaddleOCR = None
    TextRecognition = None

TEXT_DETECTION_MODEL = "PP-OCRv6_tiny_det"
TEXT_RECOGNITION_MODEL = "PP-OCRv6_tiny_rec"


class _OCRImageCache:
    """Atomic JSON cache keyed by input pixels and OCR settings."""

    def __init__(
        self, root: Path, settings: dict[str, Any], frame: str = "crop"
    ) -> None:
        self.root = root
        self.frame = frame
        self.settings = json.dumps(
            {**settings, "frame": frame},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()

    def key(self, images: Sequence[np.ndarray]) -> str:
        digest = hashlib.sha1(usedforsecurity=False)
        digest.update(self.settings + b"\0")
        for image in images:
            digest.update(json.dumps([image.dtype.str, image.shape]).encode() + b"\0")
            digest.update(np.ascontiguousarray(image).tobytes())
        return digest.hexdigest()

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> Any:
        try:
            payload = json.loads(self._path(key).read_bytes())
        except FileNotFoundError:
            return None
        return payload["records"]

    def put(self, key: str, value: list) -> list:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock"):
            previous = self.get(key)
            if previous is not None:
                return previous
            encoded = json.dumps(
                {"frame": self.frame, "records": value},
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temp = Path(stream.name)
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
            return value


class OCRCache:
    """Cache PaddleOCR crop predictions keyed by image bytes + OCR settings."""

    def __init__(
        self,
        root: Path,
        device: str = "cpu",
        lang: str = "en",
        line_batch: int = 16,
    ) -> None:
        self.cache = _OCRImageCache(
            root,
            {
                "mode": "crop_assign",
                "device": device,
                "lang": lang,
                "line_batch": line_batch,
            },
        )

    def predict(
        self,
        images: list[np.ndarray],
        backend: Callable[[list[np.ndarray]], list[list[TextLine]]],
    ) -> list[list[TextLine]]:
        keys = [self.cache.key([image]) for image in images]
        hits = {key: self.cache.get(key) for key in dict.fromkeys(keys)}
        missing = {
            key: image
            for key, image in zip(keys, images, strict=True)
            if hits[key] is None
        }
        if missing:
            predictions = backend(list(missing.values()))
            for key, lines in zip(missing, predictions, strict=True):
                hits[key] = self.cache.put(
                    key,
                    [
                        {"bbox": line.bbox, "text": line.text, "conf": line.conf}
                        for line in lines
                    ],
                )
        return [
            [
                TextLine(
                    bbox=line["bbox"],
                    text=line["text"],
                    conf=line.get("conf"),
                    frame="crop",
                )
                for line in hits[key]
            ]
            for key in keys
        ]


class PaddleOCRBackend:
    """PaddleOCR wrapper with subprocess isolation (`.venv-paddle`) and pinned models."""

    def __init__(
        self,
        device: str = "cpu",
        lang: str = "en",
        *,
        isolated: bool = True,
        batch_size: int = 32,
    ) -> None:
        if lang != "en":
            raise ValueError("Only the configured English OCR workflow is supported")
        interpreter = os.environ.get("PADDLE_OCR_PYTHON") if isolated else None
        self.batch_size = batch_size
        self.worker = None
        if interpreter:
            self.worker = subprocess.Popen(
                [
                    interpreter,
                    "-u",
                    str(Path(__file__).resolve()),
                    device,
                    str(batch_size),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
            )
            atexit.register(self._close_worker)
            return
        if PaddleOCR is None or TextRecognition is None:
            raise ImportError(
                "PaddleOCR is not installed in this environment. "
                "Install requirements/ocr.txt in .venv-paddle and set PADDLE_OCR_PYTHON."
            )

        options: dict[str, Any] = {}
        model_root = os.environ.get("PADDLE_OCR_MODEL_ROOT")
        if model_root:
            root = Path(model_root)
            detection = root / TEXT_DETECTION_MODEL
            recognition = root / TEXT_RECOGNITION_MODEL
            if not detection.is_dir() or not recognition.is_dir():
                raise ValueError("PaddleOCR model root must contain both pinned models")
            options = {
                "text_detection_model_dir": str(detection),
                "text_recognition_model_dir": str(recognition),
            }
        self.recognizer_dir = options.get("text_recognition_model_dir")
        cpu_options = {"enable_mkldnn": False} if device == "cpu" else {}
        self.pipeline = PaddleOCR(
            device=device,
            text_detection_model_name=TEXT_DETECTION_MODEL,
            text_recognition_model_name=TEXT_RECOGNITION_MODEL,
            text_recognition_batch_size=64,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            **cpu_options,
            **options,
        )
        self.recognizer_class = TextRecognition
        self.recognizer: Any = None
        self.device = device
        self._cpu_options = cpu_options

    def read(self, image: np.ndarray) -> list[TextLine]:
        """Recognize text lines in an RGB crop image (`frame='crop'`)."""
        return self.predict_batch([image])[0]

    def predict(self, image: np.ndarray) -> list[TextLine]:
        """Alias for `read(image)`."""
        return self.read(image)

    def predict_batch(self, images: list[np.ndarray]) -> list[list[TextLine]]:
        if not images:
            return []
        if self.worker is not None:
            return [
                [
                    TextLine(
                        bbox=item["bbox"],
                        text=item["text"],
                        conf=item.get("conf"),
                        frame="crop",
                    )
                    for item in lines
                ]
                for lines in self._call_worker("predict", images)
            ]
        batches: list[list[TextLine]] = []
        for result in self.pipeline.predict(_as_bgr(images)):
            lines: list[TextLine] = []
            for polygon, text, score in zip(
                result["rec_polys"], result["rec_texts"], result["rec_scores"]
            ):
                low = np.min(polygon, axis=0)
                high = np.max(polygon, axis=0)
                lines.append(
                    TextLine(
                        bbox=[*low.tolist(), *high.tolist()],
                        text=text,
                        conf=float(score),
                        frame="crop",
                    )
                )
            batches.append(lines)
        return batches

    def recognize_cell(self, image: np.ndarray) -> tuple[str, float | None]:
        results = self.recognize_batch([image])
        return results[0] if results else ("", None)

    def prepare(self, cell_rec: bool) -> None:
        if self.worker is not None:
            self._call_worker("prepare_cell" if cell_rec else "prepare", [])
        elif cell_rec and self.recognizer is None:
            options = {"model_dir": self.recognizer_dir} if self.recognizer_dir else {}
            self.recognizer = self.recognizer_class(
                model_name=TEXT_RECOGNITION_MODEL,
                device=self.device,
                **self._cpu_options,
                **options,
            )

    def recognize_batch(
        self, images: list[np.ndarray]
    ) -> list[tuple[str, float | None]]:
        if not images:
            return []
        if self.worker is not None:
            return [
                (text, confidence)
                for text, confidence in self._call_worker("recognize_cell", images)
            ]
        self.prepare(cell_rec=True)
        return [
            (result["rec_text"], float(result["rec_score"]))
            for result in self.recognizer.predict(
                _as_bgr(images), batch_size=min(self.batch_size, len(images))
            )
        ]

    def _call_worker(self, method: str, images: list[np.ndarray]) -> Any:
        worker = self.worker
        assert (
            worker is not None
            and worker.stdin is not None
            and worker.stdout is not None
        )
        encoded = []
        for image in images:
            buffer = BytesIO()
            np.save(buffer, image, allow_pickle=False)
            encoded.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
        request = {"method": method, "images": encoded}
        worker.stdin.write(json.dumps(request) + "\n")
        worker.stdin.flush()
        for response in worker.stdout:
            if response.startswith("PADDLE_OCR_REPLY "):
                reply = json.loads(response.removeprefix("PADDLE_OCR_REPLY "))
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                return reply["result"]
            print(response, end="", flush=True)
        raise RuntimeError(f"PaddleOCR worker exited with code {worker.wait()}")

    def close(self) -> None:
        worker = self.worker
        if worker is None:
            return
        atexit.unregister(self._close_worker)
        self._close_worker()
        assert worker.stdout is not None
        worker.stdout.close()
        self.worker = None

    def _close_worker(self) -> None:
        worker = self.worker
        assert worker is not None and worker.stdin is not None
        worker.stdin.close()
        try:
            worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()


def _as_bgr(images: list[np.ndarray]) -> list[np.ndarray]:
    return [np.ascontiguousarray(image[:, :, ::-1]) for image in images]


def _worker_main() -> None:
    """Entry point when executed as `python -u -m src.models.ocr <device> <batch_size>`."""
    output = sys.stdout
    profile = os.environ.get("R0_PROFILE_OCR") == "1"
    with redirect_stdout(sys.stderr):
        backend = PaddleOCRBackend(
            sys.argv[1], isolated=False, batch_size=int(sys.argv[2])
        )
        for line in sys.stdin:
            start = perf_counter()
            request = json.loads(line)
            images = [
                np.load(BytesIO(base64.b64decode(image)), allow_pickle=False)
                for image in request["images"]
            ]
            decoded = perf_counter()
            try:
                method = request["method"]
                if method == "predict":
                    result: Any = [
                        [
                            {"bbox": item.bbox, "text": item.text, "conf": item.conf}
                            for item in lines
                        ]
                        for lines in backend.predict_batch(images)
                    ]
                elif method == "recognize_cell":
                    result = backend.recognize_batch(images)
                else:
                    backend.prepare(cell_rec=method == "prepare_cell")
                    result = None
                reply: dict[str, Any] = {"result": result}
            except Exception as error:  # noqa: BLE001
                reply = {"error": f"{type(error).__name__}: {error}"}
            processed = perf_counter()
            encoded_reply = json.dumps(reply)
            if profile and images:
                print(
                    json.dumps(
                        {
                            "ocr_worker": method,
                            "crops": len(images),
                            "pixels": sum(
                                img.shape[0] * img.shape[1] for img in images
                            ),
                            "request_chars": len(line),
                            "decode_ms": 1000 * (decoded - start),
                            "predict_ms": 1000 * (processed - decoded),
                            "encode_ms": 1000 * (perf_counter() - processed),
                        }
                    ),
                    file=sys.stderr,
                    flush=True,
                )
            print(f"PADDLE_OCR_REPLY {encoded_reply}", file=output, flush=True)


if __name__ == "__main__":
    _worker_main()

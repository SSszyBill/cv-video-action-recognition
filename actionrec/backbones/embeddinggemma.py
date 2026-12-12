"""EmbeddingGemma 2（740M，多模态）通过 MediaPipe Universal Embedder 运行。

模型文件是 LiteRT-LM 格式（.litertlm），来自
https://huggingface.co/litert-community/embeddinggemma-2-740m-litert-lm
（revision 24d962e906c7d332c6428e71c9676855024569e2），放到 models/ 下，
或用环境变量 EMBEDDINGGEMMA2_PATH 指定路径。

依赖: pip install mediapipe==1.1.0 （见 pyproject.toml 的 gemma 可选依赖）

速度（M4，Metal）：每帧约 120 ms，比 CLIP 慢约 8 倍，所以默认每个视频只缓存
均匀取的 16 帧（与 CLIP 缓存配合 pool=16 时取到的是完全相同的帧）。
"""

from __future__ import annotations

import io
import os
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

from actionrec.backbones.base import BACKBONES, Backbone
from actionrec.utils import sha256_file

DEFAULT_PATH = Path("models/embeddinggemma-2-740m.litertlm")
EXPECTED_SHA256 = "e7a8a2204b91e0f96e92960e84a09a89212e1633dcb7575a9bf3378b4df77f4c"
# EmbeddingGemma 的检索查询提示；图像不加提示
QUERY_PROMPT = "task: search result | query: {}"


class EmbeddingGemmaBackbone(Backbone):
    batch_size = 16
    default_frames = "uniform:16"

    def __init__(self, model_path: str | Path, vision_tokens: int = 70, delegate: str = "GPU"):
        import mediapipe
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.retrieval.universal_embedder import UniversalEmbedder, UniversalEmbedderOptions

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"找不到 EmbeddingGemma 2 模型 {model_path}。请下载 embeddinggemma-2-740m.litertlm 放到 "
                f"{DEFAULT_PATH}，或设置环境变量 EMBEDDINGGEMMA2_PATH"
            )
        self.model_path = model_path
        self.sha256 = sha256_file(model_path)
        if self.sha256 != EXPECTED_SHA256:
            warnings.warn(f"{model_path} 的 sha256 与预期版本不同，特征可能和组里其他人的不一致", stacklevel=2)
        self.vision_tokens = vision_tokens
        self.delegate = delegate
        self.mediapipe_version = mediapipe.__version__
        # XNNPack 会把重排后的权重（约 380 MB）缓存到这里；默认写在模型旁边
        cache_dir = Path.home() / ".cache" / "actionrec" / "xnnpack"
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._embedder = UniversalEmbedder.create_from_options(
            UniversalEmbedderOptions(
                base_options=BaseOptions(
                    model_asset_path=str(model_path), delegate=getattr(BaseOptions.Delegate, delegate)
                ),
                l2_normalize=True,
                vision_tokens_per_image=vision_tokens,
                cache_dir=str(cache_dir),
            )
        )
        self.dim = int(self.encode_texts(["probe"]).shape[-1])

    @staticmethod
    def _png(frame: np.ndarray) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, format="PNG")
        return buf.getvalue()

    @staticmethod
    def _vector(result) -> np.ndarray:
        return np.asarray(result.embeddings[0].embedding, dtype=np.float32)

    def encode_frames(self, frames: np.ndarray) -> np.ndarray:
        # 只接受编码后的图片；PNG 无损，不引入 JPEG 压缩痕迹
        return np.stack([self._vector(self._embedder.embed_image(self._png(f))) for f in frames])

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vector(self._embedder.embed_text(t)) for t in texts])

    def text_prompt(self, class_name: str) -> str:
        return QUERY_PROMPT.format(super().text_prompt(class_name))

    def meta(self) -> dict:
        return {
            "runtime": f"mediapipe-{self.mediapipe_version}",
            "model_file": self.model_path.name,
            "sha256": self.sha256[:12],
            "vision_tokens": self.vision_tokens,
            "delegate": self.delegate,
            "image_encoding": "png",
        }

    def close(self) -> None:
        self._embedder.close()


@BACKBONES.register("embeddinggemma2-740m")
def embeddinggemma2_740m(device: str = "auto") -> EmbeddingGemmaBackbone:
    # device 参数对 MediaPipe 无效；cpu 时退回 XNNPack CPU 推理
    delegate = "CPU" if device == "cpu" else "GPU"
    return EmbeddingGemmaBackbone(os.environ.get("EMBEDDINGGEMMA2_PATH", DEFAULT_PATH), delegate=delegate)

"""
SAM ViT-H through onnxruntime, with the SamPredictor interface used here
(set_image / predict). For machines where torch cannot load: the weights are
the same sam_vit_h_4b8939 checkpoint, exported to ONNX (encoder + decoder)
by the AnyLabeling project:
https://huggingface.co/vietanhdev/segment-anything-onnx-models

Put the extracted files under ../sam_onnx/extracted/ (or set SAM_ONNX_DIR).
"""
import os
from pathlib import Path

import cv2
import numpy as np

PIXEL_MEAN = np.array([123.675, 116.28, 103.53], np.float32)
PIXEL_STD = np.array([58.395, 57.12, 57.375], np.float32)
SIZE = 1024


def _find(root, word):
    hits = sorted(p for p in Path(root).rglob("*.onnx") if word in p.name.lower())
    if not hits:
        raise FileNotFoundError(f"no *{word}*.onnx under {root}")
    return hits[0]


class SamOnnxPredictor:
    def __init__(self, model_dir=None, providers=None):
        import onnxruntime as ort
        root = model_dir or os.environ.get("SAM_ONNX_DIR") or \
            Path(__file__).resolve().parent.parent / "sam_onnx" / "extracted"
        # CPU by default: onnxruntime-gpu lists CUDA even when its cuBLAS/cuDNN
        # DLLs are missing, and then fails noisily. SAM_ONNX_CUDA=1 to try it.
        want = ("CUDAExecutionProvider", "CPUExecutionProvider") if os.environ.get("SAM_ONNX_CUDA") \
            else ("CPUExecutionProvider",)
        providers = providers or [p for p in want if p in ort.get_available_providers()]
        self.enc = ort.InferenceSession(str(_find(root, "encoder")), providers=providers)
        self.dec = ort.InferenceSession(str(_find(root, "decoder")), providers=providers)
        self.providers = self.enc.get_providers()
        self.emb = None
        cfg = Path(_find(root, 'encoder')).with_name('config.yaml')
        txt = cfg.read_text() if cfg.exists() else ''
        get = lambda k, d: int(next((l.split(':')[1] for l in txt.splitlines() if l.startswith(k)), d))
        self.canvas = (get('max_height', 682), get('max_width', 1024))

    def set_image(self, image_rgb):
        h, w = image_rgb.shape[:2]
        inp = self.enc.get_inputs()[0]
        self.orig = (h, w)
        if len(inp.shape) == 3:
            # AnyLabeling export: a fixed canvas (config.yaml max_height x max_width,
            # 682 x 1024); the image is scaled to fit and placed top-left, and the
            # decoder works in canvas coordinates. Normalisation is inside the model.
            ch, cw = self.canvas
            s = min(cw / w, ch / h)
            M = np.float32([[s, 0, 0], [0, s, 0]])
            feed = cv2.warpAffine(image_rgb, M, (cw, ch), flags=cv2.INTER_LINEAR).astype(np.float32)
            self.out_size = (ch, cw)
        else:
            s = SIZE / max(h, w)
            nh, nw = int(h * s + 0.5), int(w * s + 0.5)
            x = (cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                 - PIXEL_MEAN) / PIXEL_STD
            pad = np.zeros((SIZE, SIZE, 3), np.float32)
            pad[:nh, :nw] = x
            feed = pad.transpose(2, 0, 1)[None]
            self.out_size = (h, w)
        self.emb = self.enc.run(None, {inp.name: feed})[0]
        self.scale = s

    def predict(self, point_coords=None, point_labels=None, box=None, multimask_output=True):
        coords, labels = [], []
        if point_coords is not None and len(point_coords):
            coords += [list(map(float, p)) for p in point_coords]
            labels += [int(l) for l in point_labels]
        if box is not None:
            x0, y0, x1, y1 = [float(v) for v in box]
            coords += [[x0, y0], [x1, y1]]
            labels += [2, 3]
        else:
            coords += [[0.0, 0.0]]          # padding point, as in the official ONNX example
            labels += [-1]
        canvas = self.out_size != self.orig
        c = (np.array(coords, np.float32) * (self.scale if canvas else 1.0))[None]
        l = np.array(labels, np.float32)[None]
        feeds = {"image_embeddings": self.emb, "point_coords": c, "point_labels": l,
                 "mask_input": np.zeros((1, 1, 256, 256), np.float32),
                 "has_mask_input": np.zeros(1, np.float32),
                 "orig_im_size": np.array(self.out_size, np.float32)}
        names = {i.name for i in self.dec.get_inputs()}
        masks, scores, low = self.dec.run(None, {k: v for k, v in feeds.items() if k in names})
        logits, scores = masks[0], scores[0]
        if canvas:                         # canvas logits -> original image
            h, w = self.orig
            Minv = np.float32([[1 / self.scale, 0, 0], [0, 1 / self.scale, 0]])
            logits = np.stack([cv2.warpAffine(m, Minv, (w, h), flags=cv2.INTER_LINEAR) for m in logits])
        masks = logits > 0.0
        if not multimask_output and masks.shape[0] > 1:
            i = int(np.argmax(scores))
            return masks[i:i + 1], scores[i:i + 1], low[0][i:i + 1]
        return masks, scores, low[0]

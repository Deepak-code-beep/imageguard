"""ViT-S/16 with a single binary head. RGB pixel inputs only."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

DIR = Path(__file__).resolve().parent / "models"


def pixels(im):
    w, h = im.size
    scale = 440 / min(w, h)
    # Avoid constructing a huge intermediate image for panoramic uploads.
    W, H = (440, int(h * scale)) if w <= h else (int(w * scale), 440)
    x, y = round((W - 384) / 2), round((H - 384) / 2)
    if max(W, H) > 4000:
        im = im.resize(
            (384, 384),
            Image.Resampling.BILINEAR,
            box=(w * x / W, h * y / H, w * (x + 384) / W, h * (y + 384) / H),
        )
    else:
        im = im.resize((W, H), Image.Resampling.BILINEAR).crop((x, y, x + 384, y + 384))
    return np.asarray(im, dtype=np.uint8)


class Backbone(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.weights = nn.ParameterDict(
            {
                k.replace(".", "_"): nn.Parameter(v, requires_grad=False)
                for k, v in weights.items()
            }
        )

    def v(self, k):
        return self.weights[k.replace(".", "_")]

    def forward(self, images):
        v = self.v

        def ln(x, k):
            return F.layer_norm(x, (384,), v(k + ".weight"), v(k + ".bias"), 1e-6)

        def fc(x, k):
            return F.linear(x, v(k + ".weight"), v(k + ".bias"))

        x = images.float() / 255.0
        x = (x - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor(
            [0.229, 0.224, 0.225]
        )
        b = x.shape[0]
        x = F.conv2d(
            x.permute(0, 3, 1, 2),
            v("patch_embed.proj.weight"),
            v("patch_embed.proj.bias"),
            stride=16,
        )
        x = torch.cat(
            [v("cls_token").expand(b, -1, -1), x.flatten(2).transpose(1, 2)], 1
        ) + v("pos_embed")
        for i in range(12):
            p = f"blocks.{i}."
            q, k, a = (
                fc(ln(x, p + "norm1"), p + "attn.qkv")
                .reshape(b, -1, 3, 6, 64)
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
            z = (
                F.scaled_dot_product_attention(q, k, a)
                .transpose(1, 2)
                .reshape(b, -1, 384)
            )
            x = x + fc(z, p + "attn.proj")
            x = x + fc(F.gelu(fc(ln(x, p + "norm2"), p + "mlp.fc1")), p + "mlp.fc2")
        return ln(x[:, 0], "norm")


class ImageGuard(Backbone):
    """The calibrated linear weights are already folded into head.weight and head.bias."""

    def __init__(self, checkpoint=None):
        ck = torch.load(
            checkpoint or DIR / "imageguard.pth", map_location="cpu", weights_only=True
        )
        if ck.get("version") != "IG4":
            raise ValueError(
                "Unexpected checkpoint. Extract the complete IG4 archive into a new folder."
            )
        super().__init__(ck["weights"])
        self.eval()

    @torch.inference_mode()
    def score(self, im):
        z = self(torch.from_numpy(pixels(im).copy()).unsqueeze(0))
        p = F.linear(z, self.v("head.weight"), self.v("head.bias")).sigmoid().item()
        if not 0 <= p <= 1:
            raise ValueError("Non-finite model output")
        return p

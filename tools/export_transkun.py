#!/usr/bin/env python3
"""Re-create piano_tutor/assets/transkun/ from the official transkun pip package.

Only needed if you want to regenerate the bundled model; normal use doesn't need torch.

    pip install torch transkun moduleconf onnx onnxscript openvino
    python tools/export_transkun.py

The mel front end, the semi-CRF Viterbi decoder and the two small output heads run in numpy
(piano_tutor/engine.py); only the transformer + interval scorer is exported.
"""
import importlib.resources as ir
import os
import types

import numpy as np
import torch

OUT = os.path.join(os.path.dirname(__file__), "..", "piano_tutor", "assets", "transkun")


def main():
    import moduleconf
    import openvino as ov
    import transkun.LayersTransformer as LT
    from transkun.Util import makeFrame

    base = ir.files("transkun") / "pretrained"
    conf_mgr = moduleconf.parseFromFile(str(base / "2.0.conf"))
    model = conf_mgr["Model"].module.TransKun(conf=conf_mgr["Model"].config)
    ckpt = torch.load(str(base / "2.0.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("best_state_dict", ckpt.get("state_dict")), strict=False)
    model.eval()
    torch.set_grad_enabled(False)

    # the ONNX exporter only supports 4-D attention; transkun uses 5-D -> reshape (identical math)
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def sdpa4(q, k, v, *a, **kw):
        sh = q.shape
        o = sdpa(q.reshape(-1, *sh[-3:]), k.reshape(-1, *k.shape[-3:]),
                 v.reshape(-1, *v.shape[-3:]), *a, **kw)
        return o.reshape(*sh[:-1], v.shape[-1])

    LT.F = types.SimpleNamespace(**{k: getattr(torch.nn.functional, k)
                                    for k in dir(torch.nn.functional) if not k.startswith("__")})
    LT.F.scaled_dot_product_attention = sdpa4

    class Core(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            self.register_buffer("idx", torch.tensor(m.targetMIDIPitch))

        def forward(self, feat):                       # feat [1, T, 229, 6]
            ctx = self.m.backbone(feat, outputIndices=self.idx)
            S, Sk = self.m.scorer(ctx)
            return S.flatten(-2, -1), Sk.flatten(-2, -1), ctx

    x = torch.randn(1, 2, int(16 * 44100)) * 0.1
    fr = makeFrame(x, 1024, 4096)
    fr = (fr - fr.mean(dim=[1, 2, 3], keepdim=True)) / (fr.std(dim=[1, 2, 3], keepdim=True) + 1e-8)
    feat = model.framewiseFeatureExtractor(fr).contiguous()
    feat = feat.view(1, *feat.shape[-3:])

    os.makedirs(OUT, exist_ok=True)
    onnx_path = os.path.join(OUT, "_tmp.onnx")
    torch.onnx.export(Core(model).eval(), (feat,), onnx_path, dynamo=True,
                      input_names=["feat"], output_names=["S", "Sskip", "ctx"])
    ov.save_model(ov.convert_model(onnx_path), os.path.join(OUT, "transkun_v2.xml"),
                  compress_to_fp16=True)        # fp16 storage, f32 compute: identical notes
    for f in os.listdir(OUT):
        if f.startswith("_tmp.onnx"):
            os.remove(os.path.join(OUT, f))

    fe = model.framewiseFeatureExtractor
    sp = fe.spectrogramExtractor
    wins = torch.cat([sp.win.unsqueeze(0), sp.winGen.get().t()], 0).numpy()
    np.savez(os.path.join(OUT, "frontend.npz"), wins=wins.astype(np.float32),
             mel=fe.freq2mels.numpy().astype(np.float32), eps=np.float32(fe.eps))
    heads = {}
    for name, seq in (("vel", model.velocityPredictor), ("of", model.refinedOFPredictor)):
        heads[name + "_w1"] = seq[0].weight.numpy()
        heads[name + "_b1"] = seq[0].bias.numpy()
        heads[name + "_w2"] = seq[3].weight.numpy()
        heads[name + "_b2"] = seq[3].bias.numpy()
    np.savez(os.path.join(OUT, "heads.npz"), **heads)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

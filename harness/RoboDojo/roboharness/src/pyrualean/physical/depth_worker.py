"""Optional DA3 worker: input contains RGB and legal calibration only, never GT."""
import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    for name in ('config', 'input', 'output'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config)
    sys.path[:0] = [str(Path(cfg['source'])/'src')] + cfg.get('dependency_paths', [])
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from depth_anything_3.api import DepthAnything3
    from PIL import Image
    torch.set_num_threads(cfg.get('threads', 4))
    model = DepthAnything3(**json.loads(Path(cfg['model_config']).read_text()))
    loaded = model.load_state_dict(load_file(cfg['checkpoint']), strict=False)
    # Official 1.1 omits six auxiliary-head LayerNorm tensors; upstream loads
    # strict=False. No other mismatch is accepted. No claim is made that omitted auxiliary parameters are universally irrelevant.
    allowed = {'model.da3.head.scratch.output_conv2_aux.%d.2.%s' % (i,kind)
               for i in (1,2,3) for kind in ('weight','bias')}
    if set(loaded.missing_keys) - allowed or loaded.unexpected_keys:
        raise RuntimeError('DA3 checkpoint architecture mismatch: ' + str(loaded))
    model = model.eval().to(cfg.get('device', 'cuda:0'))
    with np.load(args.input, allow_pickle=False) as data:
        rgb, k, c2w = data['images'], data['intrinsics'], data['isaac_c2w']
    ext = np.linalg.inv(c2w @ np.diag([1., -1., -1., 1.])).astype(np.float32)
    with torch.inference_mode():
        prediction = model.inference(list(rgb), intrinsics=k.astype(np.float32), extrinsics=ext,
                                     align_to_input_ext_scale=True, process_res=504)
    # The API resizes images/intrinsics together. Return axis depth on the original
    # image grid, with invalid-aware interpolation; K remains the original K.
    h, w = rgb.shape[1:3]
    resized = []
    for depth in prediction.depth:
        valid = np.isfinite(depth) & (depth > 0)
        numerator = np.asarray(Image.fromarray(np.where(valid, depth, 0).astype('float32')).resize((w,h), Image.Resampling.BILINEAR))
        denominator = np.asarray(Image.fromarray(valid.astype('float32')).resize((w,h), Image.Resampling.BILINEAR))
        resized.append(np.where(denominator > .99999, numerator / np.maximum(denominator, 1e-8), np.nan))
    np.savez(args.output, depth=np.asarray(resized))


if __name__ == '__main__':
    main()

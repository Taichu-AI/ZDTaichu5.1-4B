"""Isolated pinned CoTracker inference. No network or simulation access required."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser()
    for name in ("source", "checkpoint", "input", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    sys.path.insert(0, args.source)
    import numpy as np
    import torch
    from cotracker.predictor import CoTrackerPredictor

    torch.set_num_threads(args.threads)
    with np.load(args.input, allow_pickle=False) as data:
        frames = data["frames"]
        rc = data["points_rc"]
    video = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].float().to(args.device)
    queries = np.column_stack([np.zeros(len(rc)), rc[:, 1], rc[:, 0]])
    queries = torch.from_numpy(queries)[None].float().to(args.device)
    model = CoTrackerPredictor(checkpoint=args.checkpoint, offline=True).to(args.device).eval()
    with torch.inference_mode():
        tracks, visible = model(video, queries=queries)
    np.savez(
        args.output, tracks_rc=tracks[0].cpu().numpy()[..., ::-1], visible=visible[0].cpu().numpy()
    )


if __name__ == "__main__":
    main()

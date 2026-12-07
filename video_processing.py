# video_processing.py
import av
import torch
import numpy as np
from PIL import Image

def load_sampled_frames(
    video_path: str,
    sample_rate: int,
    transform=None,
    max_frames: int = None
) -> torch.Tensor:
    """
    Opens `video_path` with PyAV, decodes & samples every `sample_rate`th frame,
    applies `transform` (on PIL or Tensor[C,H,W]), and returns
    a FloatTensor of shape [C, T, H, W].
    """
    container = av.open(video_path)
    stream    = container.streams.video[0]
    frames    = []
    for i, frame in enumerate(container.decode(stream)):
        # only grab every `sample_rate`th frame
        if i % sample_rate:
            continue

        img = frame.to_image()             # PIL Image (H×W×3)

        # if your transform expects a torch.Tensor[C,H,W], convert first:
        if transform is not None:
            img = transform(img)
        else:
            # fallback: resize + to-tensor + normalize
            img = img.resize((224,224))
            arr = np.array(img).transpose(2,0,1)/255.0
            img = torch.from_numpy(arr).float()

        frames.append(img)
        if max_frames and len(frames) >= max_frames:
            break

    # ensure at least one frame
    if not frames:
        first = container.decode(stream).__next__().to_image()
        if transform is not None:
            first = transform(first)
        else:
            arr = np.array(first.resize((224,224))).transpose(2,0,1)/255.0
            first = torch.from_numpy(arr).float()
        frames = [first]

    # now stack into [C, T, H, W]
    video_tensor = torch.stack(frames, dim=1)
    return video_tensor

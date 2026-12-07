import os
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
from torchvision.io import read_video
from torchvision import transforms

import av
import numpy as np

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


class SignLanguageDataset(Dataset):
    def __init__(self,
                 csv_file: str,
                 video_folder: str,
                 tokenizer_file: str,
                 max_frames: int = None,
                 sample_rate: int = 7,
                 transform=None):
        """
        Dataset for sign-language video-to-text.

        Args:
            csv_file: Path to CSV with columns ["SENTENCE_NAME", "SENTENCE"].
            video_folder: Directory containing video files (no extension in CSV).
            tokenizer_file: Path to BPE tokenizer JSON (trained with <PAD>,<SOS>,<EOS>).
            max_frames: Optional cap on number of frames per video (truncates).
            transform: Frame-level transform (applied to each frame tensor).
        """
        self.data = pd.read_csv(csv_file, sep='\t')
        self.video_folder = video_folder
        self.tokenizer = Tokenizer.from_file(tokenizer_file)
        self.pad_id = self.tokenizer.token_to_id("<PAD>")
        self.sos_id = self.tokenizer.token_to_id("<SOS>")
        self.eos_id = self.tokenizer.token_to_id("<EOS>")
        self.max_frames = max_frames
        self.sample_rate = sample_rate
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        vid_name = row["SENTENCE_NAME"]
        sentence = row["SENTENCE"]

        # --- Load video: returns (frames, audio, info)
        # read_video gives Tensor[T,H,W,C]
        video_path = os.path.join(self.video_folder, vid_name + ".mp4")

        try:
            video = load_sampled_frames(video_path,
                                        sample_rate=self.sample_rate,
                                        transform=self.transform,
                                        max_frames=self.max_frames)
        except Exception as e:
            # Log a warning if you like, then pull the “next” sample instead
            print(f"⚠ Skipping sample {idx} due to load error {e}")
            return self.__getitem__((idx + 1) % len(self))

        # --- Tokenize sentence, add SOS/EOS
        enc = self.tokenizer.encode(sentence)
        token_ids = [self.sos_id] + enc.ids + [self.eos_id]
        token_ids = torch.LongTensor(token_ids)

        return {
            "video": video,  # Tensor[C, T, H, W]
            "tokens": token_ids,  # Tensor[L]
        }


def collate_fn(batch):
    """
    Pads videos in time and token sequences in length.
    Returns:
        videos: [B, C, T_max, H, W]
        tokens: [B, L_max]
        token_masks: [B, L_max] (True for real tokens, False for pad)
    """
    # find max temporal length and max token length
    max_T = max(item["video"].shape[1] for item in batch)
    max_L = max(item["tokens"].shape[0] for item in batch)
    C, H, W = batch[0]["video"].shape[0], batch[0]["video"].shape[2], batch[0]["video"].shape[3]
    pad_id = batch[0]["tokens"].new_full((1,), batch[0]["tokens"].new_tensor(batch[0]["tokens"][0]).item()).item() \
        if False else batch[0]["tokens"].new_tensor([batch[0]["tokens"][0]]).item()  # placeholder

    # Actually grab pad_id from the dataset (all share same tokenizer)
    pad_id = batch[0]["tokens"].new_tensor([0]).item()  # default 0
    # Better to pass pad_id via closure, but simplest: assume pad_id==0

    videos = []
    tokens = []
    masks = []
    for item in batch:
        v = item["video"]
        T = v.shape[1]
        # pad video in time dim
        if T < max_T:
            pad_sz = (0, 0, 0, 0, 0, max_T - T)  # pad last on time axis
            v = torch.nn.functional.pad(v, pad_sz)
        videos.append(v)

        t = item["tokens"]
        L = t.shape[0]
        if L < max_L:
            t = torch.cat([t, t.new_full((max_L - L,), pad_id)], dim=0)
        tokens.append(t)
        masks.append(torch.cat([t.new_ones(L, dtype=torch.bool),
                                t.new_zeros(max_L - L, dtype=torch.bool)]))

    batch_videos = torch.stack(videos, dim=0)  # [B,C,T,H,W]
    batch_tokens = torch.stack(tokens, dim=0)  # [B,L]
    batch_masks = torch.stack(masks, dim=0)  # [B,L]

    return {
        "video": batch_videos,
        "tokens": batch_tokens,
        "token_mask": batch_masks,
    }


# Example transforms—you can customize this
transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.45, 0.45, 0.45], std=[0.225, 0.225, 0.225]),
])

# csv_path = "/content/drive/My Drive/how2sign_demo/train_video.csv"
# train_path = "/content/drive/My Drive/how2sign_demo/train_new6"
# bpe = "bpe_tokenizer.json"
#
# # Instantiate DataLoaders
# train_dataset = SignLanguageDataset(
#     csv_file=csv_path,
#     video_folder=train_path,
#     tokenizer_file=bpe,
#     transform=transform
# )
#
#
# train_loader = DataLoader(
#     train_dataset,
#     batch_size=16,
#     shuffle=True,
#     num_workers=0,
#     collate_fn=collate_fn
# )

# Now train_loader yields dicts with:
#   batch["video"]: FloatTensor [B, C, T, H, W]
#   batch["tokens"]: LongTensor  [B, L]
#   batch["token_mask"]: BoolTensor[B, L]

# pip install av


import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from tokenizers import Tokenizer

from model import Video2TextModel
from dataset import SignLanguageDataset, transform, collate_fn
from train import train_one_epoch, validate
from test import test_bleu

print("Make sure you have run the following first:")
print("pip install timm sympy linformer av sacrebleu tqdm")
print()

# Set a default value for num_epochs
num_epochs = 10
BATCH_SIZE = 8
NUM_WORKER = 0

# Check if a command-line argument is provided
if len(sys.argv) > 1:
    try:
        num_epochs = int(sys.argv[1])  # Convert the argument to an integer
    except ValueError:
        print("Please provide an integer value for the number of epochs.")
        sys.exit(1)

print(f"Number of epochs: {num_epochs}")

# -------------------------------------------------------------------------------------------------------
#  1. DATASET
# -------------------------------------------------------------------------------------------------------


print("Dataset started.")
train_dir = './data/train'
train_csv = './data/csv/train.csv'
test_dir = './data/test'
test_csv = './data/csv/test.csv'
val_dir = './data/val'
val_csv = './data/csv/val.csv'

train_dataset = SignLanguageDataset(
    csv_file=train_csv,
    video_folder=train_dir,
    tokenizer_file="bpe_tokenizer.json",
    transform=transform
)
val_dataset = SignLanguageDataset(
    csv_file=val_csv,
    video_folder=val_dir,
    tokenizer_file="bpe_tokenizer.json",
    transform=transform
)
test_dataset = SignLanguageDataset(
    csv_file=test_csv,
    video_folder=test_dir,
    tokenizer_file="bpe_tokenizer.json",
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKER,
    collate_fn=collate_fn
)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKER,
    collate_fn=collate_fn
)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKER,
    collate_fn=collate_fn
)

# -------------------------------------------------------------------------------------------------------
#  2. MODEL
# -------------------------------------------------------------------------------------------------------

print("Model started.")

tokenizer = Tokenizer.from_file("bpe_tokenizer.json")
vocab_size = tokenizer.get_vocab_size()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = Video2TextModel(
        vocab_size=train_loader.dataset.tokenizer.get_vocab_size(),
        feat_dim=512,
        i3d_backbone='r3d_18',
        swin_model='swin_base_patch4_window7_224',
        pretrained=False
    ).to(device)

# -------------------------------------------------------------------------------------------------------
#  3. TRAINING
# -------------------------------------------------------------------------------------------------------

print("Train started.")
max_lr = 3e-4
weight_decay = 0.01
pad_id = train_loader.dataset.pad_id

# --- optimizer & scheduler ---
optimizer = AdamW(model.parameters(), lr=max_lr, weight_decay=weight_decay)
total_steps = num_epochs * len(train_loader)
scheduler = OneCycleLR(
    optimizer,
    max_lr=max_lr,
    total_steps=total_steps,
    pct_start=0.1,  # 10% of steps for warm-up
    anneal_strategy='cos',
    final_div_factor=100
)

best_val_loss = float('inf')

for epoch in range(num_epochs):
    train_loss, train_ppl = train_one_epoch(
        model, optimizer, scheduler, train_loader,
        device, epoch, num_epochs, pad_id
    )
    val_loss, val_ppl = validate(model, val_loader, device, pad_id)
    print(f"\nEpoch {epoch + 1}/{num_epochs} → Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    # save best
    if val_loss < best_val_loss:
        torch.save(model.state_dict(), "best_model.pt")
        best_val_loss = val_loss
        print("  → New best model saved.")

print("Training complete. Best val loss:", best_val_loss)

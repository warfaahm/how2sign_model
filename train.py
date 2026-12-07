import os
import torch
import math
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler
from sacrebleu import corpus_bleu
from how2sign_model.rouge import rouge


# --- your imports / model + dataloaders here ---
# from your_dataset_file import train_loader, val_loader, SignLanguageDataset
# from your_model_file   import Video2TextModel

import math
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

def train_one_epoch(model,
                    optimizer,
                    scheduler,
                    dataloader,
                    device,
                    epoch,
                    num_epochs,
                    pad_id,
                    scaler: GradScaler):
    """
    One epoch of training with mixed precision.
    Args:
      model, optimizer, scheduler, dataloader, device, epoch, num_epochs, pad_id: as before
      scaler: a torch.cuda.amp.GradScaler(), created once before training loop
    Returns:
      (avg_loss, avg_perplexity)
    """
    model.train()
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    total_loss = 0.0
    num_batches = 0

    pbar = tqdm(enumerate(dataloader), total=len(dataloader),
                desc=f"Train [{epoch+1}/{num_epochs}]")

    for i, batch in pbar:
        videos = batch["video"].to(device)
        tokens = batch["tokens"].to(device)

        inp = tokens[:, :-1]
        tgt = tokens[:, 1:]

        optimizer.zero_grad()

        # Mixed precision forward + loss
        with autocast():
            logits = model(videos, tgt_tokens=inp)   # [B, L-1, V]
            B, Lm1, V = logits.shape
            loss = criterion(
                logits.view(B*(Lm1), V),
                tgt.contiguous().view(B*(Lm1))
            )

        # Scaled backward
        scaler.scale(loss).backward()
        # Unscale before clipping
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        # Step optimizer & scheduler
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
        avg_loss = total_loss / (i+1)
        perp = math.exp(avg_loss)
        pbar.set_postfix(loss=avg_loss, perp=perp)

    avg_loss = total_loss / len(dataloader)
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity



@torch.no_grad()
def validate(model, dataloader, device, pad_id):
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    total_loss = 0.0

    hyps = []
    refs = []
    tokenizer = dataloader.dataset.tokenizer
    eos_id = dataloader.dataset.eos_id

    for batch in tqdm(dataloader, desc="Validation"):
        videos = batch["video"].to(device)
        tokens = batch["tokens"].to(device)

        inp = tokens[:, :-1]
        tgt = tokens[:, 1:]

        logits = model(videos, tgt_tokens=inp)
        B, Lm1, V = logits.shape

        loss = criterion(
            logits.view(B * (Lm1), V),
            tgt.contiguous().view(B * (Lm1))
        )
        total_loss += loss.item()

        preds = model(videos)  # [B, L_pred]
        preds = preds.cpu().tolist()
        tokens = tokens.cpu().tolist()

        for hyp_ids, ref_ids in zip(preds, tokens):
            # trim at EOS in hypothesis
            if eos_id in hyp_ids:
                hyp_ids = hyp_ids[: hyp_ids.index(eos_id)]
            # drop <SOS> and trim at EOS in ref
            if eos_id in ref_ids:
                ref_ids = ref_ids[1: ref_ids.index(eos_id)]
            else:
                ref_ids = ref_ids[1:]

            hyps.append(tokenizer.decode(hyp_ids))
            refs.append(tokenizer.decode(ref_ids))


    avg_loss = total_loss / len(dataloader)
    perplexity = math.exp(avg_loss)

    # prepare references for sacreBLEU
    refs_list = [refs]

    # corpus‐level BLEU 1–4
    bleu1 = corpus_bleu(hyps, refs_list, weights=(1, 0, 0, 0)).score
    bleu2 = corpus_bleu(hyps, refs_list, weights=(0.5, 0.5, 0, 0)).score
    bleu3 = corpus_bleu(hyps, refs_list, weights=(1 / 3, 1 / 3, 1 / 3, 0)).score
    bleu4 = corpus_bleu(hyps, refs_list, weights=(0.25, 0.25, 0.25, 0.25)).score

    # your local rouge() returns a dict of all three ROUGE families
    rouge_metrics = rouge(hyps, refs_list)

    return {
        "avg_loss": avg_loss,
        "perplexity": perplexity,
        "BLEU-1": bleu1,
        "BLEU-2": bleu2,
        "BLEU-3": bleu3,
        "BLEU-4": bleu4,

        # ROUGE‑1
        "ROUGE-1-F": rouge_metrics["rouge_1/f_score"],
        "ROUGE-1-P": rouge_metrics["rouge_1/p_score"],
        "ROUGE-1-R": rouge_metrics["rouge_1/r_score"],
        # ROUGE‑2
        "ROUGE-2-F": rouge_metrics["rouge_2/f_score"],
        "ROUGE-2-P": rouge_metrics["rouge_2/p_score"],
        "ROUGE-2-R": rouge_metrics["rouge_2/r_score"],
        # ROUGE‑L
        "ROUGE-L-F": rouge_metrics["rouge_l/f_score"],
        "ROUGE-L-P": rouge_metrics["rouge_l/p_score"],
        "ROUGE-L-R": rouge_metrics["rouge_l/r_score"],
    }


# def main():
#     # Hyper-params
#     num_epochs = 20
#     max_lr = 3e-4
#     weight_decay = 0.01
#     batch_size = 8
#     num_workers = 4
#
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#
#     # --- instantiate your datasets / loaders ---
#     train_loader = train_loader  # already defined
#     val_loader = val_loader
#
#     # Extract pad_id from tokenizer
#     pad_id = train_loader.dataset.pad_id
#
#     # --- model ---
#     model = Video2TextModel(
#         vocab_size=train_loader.dataset.tokenizer.get_vocab_size(),
#         feat_dim=512,
#         i3d_backbone='r3d_18',
#         swin_model='swin_base_patch4_window7_224',
#         pretrained=False
#     ).to(device)
#
#     # --- optimizer & scheduler ---
#     optimizer = AdamW(model.parameters(), lr=max_lr, weight_decay=weight_decay)
#     total_steps = num_epochs * len(train_loader)
#     scheduler = OneCycleLR(
#         optimizer,
#         max_lr=max_lr,
#         total_steps=total_steps,
#         pct_start=0.1,  # 10% of steps for warm-up
#         anneal_strategy='cos',
#         final_div_factor=100
#     )
#
#     best_val_loss = float('inf')
#     for epoch in range(num_epochs):
#         train_loss = train_one_epoch(
#             model, optimizer, scheduler, train_loader,
#             device, epoch, num_epochs, pad_id
#         )
#         val_loss = validate(model, val_loader, device, pad_id)
#         print(f"\nEpoch {epoch + 1}/{num_epochs} → Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
#
#         # save best
#         if val_loss < best_val_loss:
#             torch.save(model.state_dict(), "best_model.pt")
#             best_val_loss = val_loss
#             print("  → New best model saved.")
#
#     print("Training complete. Best val loss:", best_val_loss)
#
#
# if __name__ == "__main__":
#     main()

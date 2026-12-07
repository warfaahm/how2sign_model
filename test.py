import torch
import math
from tqdm import tqdm
from sacrebleu import corpus_bleu
from how2sign_model.rouge import rouge

def test_bleu(model, test_loader, device):
    """
    Runs the model on test set and computes:
      - rBLEU (reverse-BLEU)
      - BLEU-1
      - BLEU-2
      - BLEU-3
      - BLEU (up to 4-gram)

    Returns a dict of scores (floats).
    """
    model.eval()
    hyps = []
    refs = []
    tokenizer = test_loader.dataset.tokenizer
    eos_id = test_loader.dataset.eos_id
    sos_id = test_loader.dataset.sos_id

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            videos = batch["video"].to(device)  # [B,C,T,H,W]
            tokens = batch["tokens"].to(device)  # [B,L]

            # Greedy decode
            preds = model(videos)  # [B, L_pred]
            preds = preds.cpu().tolist()
            tokens = tokens.cpu().tolist()

            for hyp_ids, ref_ids in zip(preds, tokens):
                # cut off at EOS if present
                if eos_id in hyp_ids:
                    hyp_ids = hyp_ids[: hyp_ids.index(eos_id)]
                # drop the initial <SOS> and cut at EOS
                if eos_id in ref_ids:
                    ref_ids = ref_ids[1: ref_ids.index(eos_id)]
                else:
                    ref_ids = ref_ids[1:]

                hyp = tokenizer.decode(hyp_ids)
                ref = tokenizer.decode(ref_ids)
                hyps.append(hyp)
                refs.append(ref)

    # sacrebleu expects list of hypotheses and list of reference-lists
    # so we wrap refs in another list
    refs_list = [refs]

    # compute BLEU-1,2,3,4 (default)
    bleu1 = corpus_bleu(hyps, refs_list, weights=(1.0, 0.0, 0.0, 0.0)).score
    bleu2 = corpus_bleu(hyps, refs_list, weights=(0.5, 0.5, 0.0, 0.0)).score
    bleu3 = corpus_bleu(hyps, refs_list, weights=(1 / 3, 1 / 3, 1 / 3, 0.0)).score
    bleu4 = corpus_bleu(hyps, refs_list, weights=(0.25, 0.25, 0.25, 0.25)).score

    # reverse-BLEU: swap hypotheses and references
    rbleu = corpus_bleu(refs, [hyps], weights=(0.25, 0.25, 0.25, 0.25)).score
    rouge_metrics = rouge(hyps, refs_list)

    return {
        "rBLEU": rbleu,
        "BLEU-1": bleu1,
        "BLEU-2": bleu2,
        "BLEU-3": bleu3,
        "BLEU": bleu4,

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

# pip install sacrebleu

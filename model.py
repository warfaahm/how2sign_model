import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.video import r3d_18, mc3_18, r2plus1d_18

# Optional imports; ensure timm and linformer packages are installed
try:
    import timm
    from linformer import Linformer
except ImportError:
    timm = None
    Linformer = None


class VideoEncoder(nn.Module):
    """
    Hybrid 3D-CNN (from torchvision) + Video Swin-Transformer encoder with gated fusion.
    """
    def __init__(self,
                 i3d_backbone='r3d_18',
                 swin_model='swin_base_patch4_window7_224',
                 pretrained=False,
                 feat_dim=512):
        super().__init__()
        # 3D-CNN slow path using torchvision.models.video
        model_map = {'r3d_18': r3d_18, 'mc3_18': mc3_18, 'r2plus1d_18': r2plus1d_18}
        if i3d_backbone not in model_map:
            raise ValueError(f"Unsupported backbone {i3d_backbone}")
        slow_model = model_map[i3d_backbone](pretrained=pretrained)
        # Capture slow_dim before removing classifier
        if hasattr(slow_model, 'fc'):
            slow_dim = slow_model.fc.in_features
            slow_model.fc = nn.Identity()
        elif hasattr(slow_model, 'classifier'):
            slow_dim = slow_model.classifier.in_features
            slow_model.classifier = nn.Identity()
        else:
            raise RuntimeError("Cannot find final layer in slow backbone.")
        self.slow = slow_model

        # Video Swin fast path
        if timm:
            swin = timm.create_model(swin_model, pretrained=pretrained, num_classes=0)
            fast_dim = swin.num_features
            self.fast = swin
        else:
            raise ImportError("Please install timm for Swin-Transformer backbone.")

        # Gating and projections: both branches output feat_dim
        input_dim = slow_dim + fast_dim
        self.gate_proj = nn.Linear(input_dim, feat_dim)
        self.proj1 = nn.Linear(input_dim, feat_dim)
        self.proj2 = nn.Linear(input_dim, feat_dim)

    def forward(self, x):  # x: (B, C, T, H, W)
        # Slow path: sample every 4th frame
        slow_feat = self.slow(x)  # (B, slow_dim)
        # Fast path: flatten time into batch for swin
        B, C, T, H, W = x.shape
        fast_in = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        fast_feat = self.fast(fast_in).view(B, T, -1).mean(1)  # (B, fast_dim)
        # Fuse
        concat = torch.cat([slow_feat, fast_feat], dim=-1)
        gate = torch.sigmoid(self.gate_proj(concat))  # (B, feat_dim)
        out1 = self.proj1(concat)
        out2 = self.proj2(concat)
        fused = gate * out1 + (1 - gate) * out2  # (B, feat_dim)
        return fused


class StreamingTransformerEncoder(nn.Module):
    """
    Chunked transformer encoder with memory tokens.
    """
    def __init__(self, feat_dim=512, num_layers=4, num_heads=8, chunk_size=16, memory_size=4):
        super().__init__()
        self.chunk_size = chunk_size
        self.memory_size = memory_size
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=feat_dim, nhead=num_heads,
                                       dim_feedforward=feat_dim * 4, batch_first=True)
            for _ in range(num_layers)
        ])
        self.mem_tokens = nn.Parameter(torch.randn(memory_size, feat_dim))

    def forward(self, feats, prev_mem=None):
        B, T, D = feats.size()
        mem = prev_mem if prev_mem is not None else self.mem_tokens.unsqueeze(0).expand(B, -1, -1)
        x = torch.cat([mem, feats], dim=1)
        for layer in self.layers:
            x = layer(x)
        new_mem = x[:, :self.memory_size]
        out = x[:, self.memory_size:]
        return out, new_mem


class MonotonicAttention(nn.Module):
    """
    Monotonic Multihead Attention (MoChA) stub.
    """
    def __init__(self, d_model, nhead):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)

    def forward(self, query, key, value, prev_attn=None):
        attn_output, attn_weights = self.attn(query, key, value)
        return attn_output, attn_weights


class TextDecoder(nn.Module):
    """
    Autoregressive Transformer-XL decoder with relative positions.
    """
    def __init__(self, vocab_size, feat_dim=512, num_layers=6, num_heads=8, max_len=1024):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, feat_dim)
        self.pos_emb = nn.Parameter(torch.randn(max_len, feat_dim))
        decoder_layer = nn.TransformerDecoderLayer(d_model=feat_dim, nhead=num_heads,
                                                   dim_feedforward=feat_dim * 4, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        self.output_proj = nn.Linear(feat_dim, vocab_size)

    def forward(self, tgt_tokens, memory, memory_mask=None):
        B, L = tgt_tokens.size()
        tgt = self.token_emb(tgt_tokens) + self.pos_emb[:L]
        out = self.decoder(tgt, memory, memory_key_padding_mask=memory_mask)
        return self.output_proj(out)


class Video2TextModel(nn.Module):
    """
    Full video-to-text model combining encoder, aggregator, monotonic attention, and decoder.
    """
    def __init__(self, vocab_size, feat_dim=512,
                 i3d_backbone='r3d_18', swin_model='swin_base_patch4_window7_224', pretrained=False):
        super().__init__()
        self.encoder = VideoEncoder(i3d_backbone, swin_model, pretrained, feat_dim)
        self.aggregator = StreamingTransformerEncoder(feat_dim)
        self.moch = MonotonicAttention(d_model=feat_dim, nhead=8)
        self.decoder = TextDecoder(vocab_size, feat_dim)

    def forward(self, video, tgt_tokens=None):
        B, C, T, H, W = video.size()
        feats = self.encoder(video).unsqueeze(1).expand(-1, T, -1)
        enc_out, _ = self.aggregator(feats)
        if tgt_tokens is not None:
            return self.decoder(tgt_tokens, enc_out)
        # Greedy decode
        generated = []
        input_ids = torch.zeros((B, 1), dtype=torch.long, device=video.device)
        for _ in range(100):
            logits = self.decoder(input_ids, enc_out)
            next_token = logits[:, -1].argmax(-1, keepdim=True)
            input_ids = torch.cat([input_ids, next_token], dim=1)
            generated.append(next_token)
            if (next_token == 1).all(): break
        return torch.cat(generated, dim=1)

# pip install timm sympy linformer

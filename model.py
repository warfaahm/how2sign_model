import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.video import r3d_18, s3d

try:
    import timm
except ImportError:
    timm = None


def moving_sum(x: torch.Tensor, back: int, forward: int) -> torch.Tensor:
    """
    Compute moving sum with convolution. x: (B, T), returns same shape.
    """
    B, T = x.shape
    # pad on time dim
    pad = (back, forward)
    x_padded = F.pad(x, pad=pad, mode='constant', value=0)  # pad on last dim
    # conv1d expects (B, C=1, L)
    x_padded = x_padded.unsqueeze(1)
    kernel = torch.ones(1, 1, back + forward + 1, device=x.device)
    # stride=1
    x_sum = F.conv1d(x_padded, kernel, stride=1)
    return x_sum.squeeze(1)

class MonotonicChunkwiseAttention(nn.Module):
    """
    Implements MoChA: monotonic attention followed by chunkwise soft attention.
    """
    def __init__(self, d_model: int, nhead: int, chunk_size: int = 16, epsilon: float = 1e-5):
        super().__init__()
        self.nhead = nhead
        self.d_model = d_model
        self.chunk_size = chunk_size
        self.epsilon = epsilon
        self.linear_q = nn.Linear(d_model, d_model)
        self.linear_k = nn.Linear(d_model, d_model)
        self.linear_v = nn.Linear(d_model, d_model)
        self.scaling = (d_model // nhead) ** -0.5

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                attn_mask=None, key_padding_mask=None) -> torch.Tensor:
        # Shapes: (B, Tq, D), (B, Tv, D), (B, Tv, D)
        B, Tq, D = query.shape
        Tv = key.size(1)
        # project
        Q = self.linear_q(query)
        K = self.linear_k(key)
        V = self.linear_v(value)
        # reshape for heads
        def reshape(x):
            return x.view(B, -1, self.nhead, D // self.nhead).transpose(1, 2)  # (B, H, T, D/H)
        Qh = reshape(Q)
        Kh = reshape(K)
        Vh = reshape(V)
        # compute logits
        logits = torch.matmul(Qh, Kh.transpose(-2, -1)) * self.scaling  # (B, H, Tq, Tv)
        # monotonic probabilities (alpha) via sigmoid
        alpha = torch.sigmoid(logits)
        # cumulative product to get monotonic attention P
        # p = alpha * cumprod(1 - alpha)
        # but efficient: compute attention probabilities directly
        # now compute chunkwise attention
        # softmax over chunks
        # flatten head dims
        probs = []
        for h in range(self.nhead):
            logits_h = logits[:, h, :, :]  # (B, Tq, Tv)
            # shift for numerical stability
            logits_h = logits_h - logits_h.amax(dim=-1, keepdim=True)
            exp_logits = torch.exp(logits_h).clamp_min(self.epsilon)
            # denom: moving sum over past chunk_size
            denom = moving_sum(exp_logits.reshape(-1, Tv), self.chunk_size - 1, 0)
            denom = denom.reshape(B, Tq, Tv)
            # compute beta: chunkwise soft attention
            emit = alpha[:, h, :, :]  # (B, Tq, Tv)
            emit_div = emit / (denom + self.epsilon)
            # moving_sum forward
            beta = exp_logits * moving_sum(
                emit_div.reshape(-1, Tv), 0, self.chunk_size - 1
            ).reshape(B, Tq, Tv)
            probs.append(beta)
        # stack heads and combine
        probs = torch.stack(probs, dim=1)  # (B, H, Tq, Tv)
        # apply to Vh
        context = torch.matmul(probs, Vh)  # (B, H, Tq, D/H)
        # restore shape
        context = context.transpose(1, 2).contiguous().view(B, Tq, D)
        return context, probs

class VideoEncoder(nn.Module):
    """
    Hybrid 3D-CNN + Swin fusion
    """
    def __init__(self, i3d_backbone='s3d', swin_model='swin_base_patch4_window7_224',
                 pretrained=False, feat_dim=512):
        super().__init__()
        model_map = {'r3d_18': r3d_18, 's3d': s3d}
        if i3d_backbone not in model_map:
            raise ValueError(f"Unsupported backbone {i3d_backbone}")
        slow = model_map[i3d_backbone](pretrained=pretrained)
        if hasattr(slow, 'avgpool'):
            slow.avgpool = nn.AdaptiveAvgPool3d(1)
        if hasattr(slow, 'fc'):
            slow_dim = slow.fc.in_features
            slow.fc = nn.Identity()
        elif hasattr(slow, 'classifier'):
            slow_dim = slow.classifier[-1].in_channels
            slow.classifier = nn.Identity()
        else:
            raise RuntimeError("Cannot find final layer in slow backbone.")
        self.slow = slow
        self.slow_feat_dim = slow_dim
        if timm:
            swin = timm.create_model(swin_model, pretrained=pretrained, num_classes=0, img_size=(112, 112))
            fast_dim = swin.num_features
            self.fast = swin
        else:
            raise ImportError("Install timm for Swin.")
        self.feat_dim = feat_dim
        input_dim = slow_dim + fast_dim
        self.gate_proj = nn.Linear(input_dim, feat_dim)
        self.proj1 = nn.Linear(input_dim, feat_dim)
        self.proj2 = nn.Linear(input_dim, feat_dim)

    def forward(self, x):
        B, C, T, H, W = x.shape
        slow_in = x[:, :, ::4]
        slow_feat = self.slow(slow_in)
        if slow_feat.dim() > 2:
            slow_feat = slow_feat.flatten(1)
        slow_rep = slow_feat.unsqueeze(1).expand(-1, T, -1)
        fast_in = x.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W)
        fast_feat = self.fast(fast_in)
        fast_feat = fast_feat.view(B, T, -1)
        concat = torch.cat([slow_rep, fast_feat], dim=-1)
        gate = torch.sigmoid(self.gate_proj(concat))
        return gate * self.proj1(concat) + (1-gate) * self.proj2(concat)

class StreamingTransformerEncoder(nn.Module):
    def __init__(self, feat_dim=512, num_layers=4, num_heads=4, memory_size=8):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=feat_dim, nhead=num_heads,
                                        dim_feedforward=feat_dim*4, batch_first=True)
            for _ in range(num_layers)
        ])
        self.mem_tokens = nn.Parameter(torch.randn(memory_size, feat_dim))

    def forward(self, feats, prev_mem=None):
        B, T, D = feats.shape
        device = feats.device
        if prev_mem is None:
            mem = self.mem_tokens.unsqueeze(0).expand(B, -1, -1)
        else:
            mem = prev_mem
        x = torch.cat([mem, feats], dim=1)
        for layer in self.layers:
            x = layer(x)
        return x[:, feats.shape[1]:], x[:, :mem.size(1)]

class TextDecoder(nn.Module):
    def __init__(self, vocab_size, feat_dim=256, num_layers=4, num_heads=4,
                 max_len=100, dropout=0.25):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, feat_dim)
        self.pos_emb = nn.Parameter(torch.randn(max_len, feat_dim))
        decoder_layer = nn.TransformerDecoderLayer(d_model=feat_dim, nhead=num_heads,
                                                   dim_feedforward=feat_dim*4,
                                                   dropout=dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        self.output_proj = nn.Linear(feat_dim, vocab_size)

    def forward(self, tgt_tokens, memory, memory_mask=None):
        B, L = tgt_tokens.shape
        tgt = self.token_emb(tgt_tokens) + self.pos_emb[:L].unsqueeze(0)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(L).to(tgt.device)
        out = self.decoder(tgt, memory, tgt_mask=tgt_mask,
                           memory_key_padding_mask=memory_mask)
        return self.output_proj(out)

class Video2TextModel(nn.Module):
    def __init__(self, vocab_size, feat_dim=512,
                 i3d_backbone='s3d', swin_model='swin_base_patch4_window7_224',
                 pretrained=False, bos_token_id=1, eos_token_id=2, max_len=100,
                 num_heads_mocha=8, chunk_size=16):
        super().__init__()
        self.encoder = VideoEncoder(i3d_backbone, swin_model, pretrained, feat_dim)
        self.aggregator = StreamingTransformerEncoder(feat_dim)
        self.moch = MonotonicChunkwiseAttention(d_model=feat_dim,
                                                nhead=num_heads_mocha,
                                                chunk_size=chunk_size)
        self.decoder = TextDecoder(vocab_size, feat_dim)
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.max_len = max_len

    def forward(self, video, tgt_tokens=None):
        feats = self.encoder(video)
        enc_out, _ = self.aggregator(feats)
        enc_out, _ = self.moch(enc_out, enc_out, enc_out)
        if tgt_tokens is not None:
            return self.decoder(tgt_tokens, enc_out)
        B = video.size(0)
        input_ids = torch.full((B, 1), self.bos_token_id,
                               dtype=torch.long, device=video.device)
        generated = []
        for _ in range(self.max_len):
            logits = self.decoder(input_ids, enc_out)
            next_token = logits[:, -1].argmax(-1, keepdim=True)
            input_ids = torch.cat([input_ids, next_token], dim=1)
            generated.append(next_token)
            if (next_token == self.eos_token_id).all():
                break
        return torch.cat(generated, dim=1)


# Example Usage
# if __name__ == "__main__":
#     model = Video2TextModel(
#         vocab_size=4800,
#         feat_dim=256,
#         i3d_backbone='s3d',
#         swin_model='swin_tiny_patch4_window7_224',
#         pretrained=False
#     )


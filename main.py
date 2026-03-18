import torch, torch.nn as nn
import numpy as np
 
class CTC_ASR(nn.Module):
    """CTC-based ASR with conformer-like encoder (simplified)."""
    def __init__(self, n_mels=80, n_hidden=256, n_vocab=50):
        super().__init__()
        self.frontend = nn.Sequential(
            nn.Conv2d(1, 32, (3,3), stride=(2,2), padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, (3,3), stride=(2,2), padding=1), nn.ReLU())
        self.proj = nn.Linear(64*(n_mels//4), n_hidden)
        encoder_layer = nn.TransformerEncoderLayer(
      d_model=n_hidden, nhead=4, dim_feedforward=512, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)
        self.ctc_head = nn.Linear(n_hidden, n_vocab)
 
    def forward(self, x):  # x: (B, 1, n_mels, T)
        h = self.frontend(x)
        B, C, F, T = h.shape
        h = h.permute(0,3,1,2).contiguous().view(B, T, C*F)
        h = self.proj(h)
        h = self.encoder(h)
        return self.ctc_head(h).log_softmax(-1)
 
def transfer_weights(source_model, target_model, freeze_layers=3):
    """Transfer weights from multilingual model, freeze early layers."""
    sd = source_model.state_dict()
    td = target_model.state_dict()
    for k in td:
        if k in sd and sd[k].shape == td[k].shape:
            td[k] = sd[k]
    target_model.load_state_dict(td)
    for i, (name, param) in enumerate(target_model.named_parameters()):
        if i < freeze_layers * 10: param.requires_grad = False
    return target_model
 
ASSAMESE_PHONEMES = ['ক','খ','গ','ঘ','চ','ছ','জ','ঝ','ট','ঠ','ড','ঢ','ত','থ','দ','ধ',
                      'ন','প','ফ','ব','ভ','ম','য','ৰ','ল','ৱ','শ','ষ','স','হ','<blank>']
 
src_model = CTC_ASR(n_vocab=len(ASSAMESE_PHONEMES))
tgt_model = CTC_ASR(n_vocab=len(ASSAMESE_PHONEMES))
tgt_model = transfer_weights(src_model, tgt_model, freeze_layers=2)
 
x = torch.randn(2, 1, 80, 200)  # (batch, channels, mels, time)
out = tgt_model(x)
print(f"Input: {x.shape} → CTC output: {out.shape}")
trainable = sum(p.numel() for p in tgt_model.parameters() if p.requires_grad)
total = sum(p.numel() for p in tgt_model.parameters())
print(f"Trainable: {trainable:,} / {total:,} params ({trainable/total:.1%})")

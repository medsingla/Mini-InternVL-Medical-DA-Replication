import torch
import torch.nn as nn

class DummyAudioEncoder(nn.Module):
    def __init__(self, d_model=512):
        super().__init__()
        self.d_model = d_model

    def forward(self, *args, **kwargs):
        # Return a zero embedding
        return torch.zeros(1, 1, self.d_model)

def create_whisper(*args, **kwargs):
    encoder = DummyAudioEncoder(d_model=512)
    ln_audio = None
    return encoder, ln_audio

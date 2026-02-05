import torch
import torch.nn as nn

class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features):
        super().__init__()

        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=32,
            num_layers=1,
            batch_first=True
        )

        self.decoder = nn.LSTM(
            input_size=32,
            hidden_size=n_features,
            num_layers=1,
            batch_first=True
        )

    def forward(self, x):
        _, (h, _) = self.encoder(x)
        h = h[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        out, _ = self.decoder(h)
        return out

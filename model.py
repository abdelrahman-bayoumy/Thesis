# model.py
import torch
import torch.nn as nn

class CRNN(nn.Module):
    """
    CNN -> (time steps along width) -> BiLSTM -> classifier
    Output for CTC: log_probs shape [T, B, C]
    """
    def __init__(self, num_classes: int):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2),  # H/2 W/2

            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2),  # H/4 W/4

            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d((2, 1), (2, 1)),  # H/8 W/4 (keep time resolution)

            nn.Conv2d(256, 512, 3, padding=1), nn.ReLU(),
            nn.BatchNorm2d(512),
            nn.MaxPool2d((2, 1), (2, 1)),  # H/16 W/4

            nn.Conv2d(512, 512, 2), nn.ReLU()  # reduce H further
        )

        # after CNN, we treat width as time steps
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=256,
            num_layers=2,
            bidirectional=True,
            batch_first=False
        )

        self.classifier = nn.Linear(256 * 2, num_classes)

    def forward(self, x):
        # x: [B, 1, H, W]
        feat = self.cnn(x)  # [B, C(=512), H', W']
        b, c, h, w = feat.shape
        # collapse height (should be 1 after convs; if not, average it)
        if h != 1:
            feat = feat.mean(dim=2)  # [B, 512, W]
        else:
            feat = feat.squeeze(2)   # [B, 512, W]

        feat = feat.permute(2, 0, 1)  # [T=W, B, 512]
        out, _ = self.rnn(feat)       # [T, B, 512]
        logits = self.classifier(out) # [T, B, C]
        log_probs = torch.log_softmax(logits, dim=-1)
        return log_probs
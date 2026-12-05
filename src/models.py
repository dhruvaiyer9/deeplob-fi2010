# AI attribution: drafted with Claude (Anthropic) as a coding assistant, then reviewed, modified, and tested by Dhruva and Sam
# DeepLOB layer settings follow the authors official PyTorch notebook (zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books)
"""
models.py, every neural model in the comparison ladder and the ablation grid

    MLP          -> flattened 100x40 window, history but no structure
    PlainLSTM    -> raw 40 numbers per moment fed to an LSTM, time order but no conv structure
    DeepLOB      -> conv blocks + inception + LSTM, the paper model
                    use_inception / use_lstm switches give the 2x2 ablation grid

every model takes x shaped (B, 1, 100, 40) and returns raw scores (logits) shaped (B, 3),
we leave out the softmax on purpose, nn.CrossEntropyLoss applies it internally
(the official notebook applied softmax AND CrossEntropyLoss, which squashes the gradients twice,
we fixed that and note it as a deviation)

the majority-class and logistic regression baselines arent neural nets, they live in train.py
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# rung 2, MLP
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    """flatten the whole window into 4000 numbers and push it through two hidden layers"""

    def __init__(self, window=100, n_features=40, hidden=(256, 64), dropout=0.3, n_classes=3):
        super().__init__()
        layers, d_in = [], window * n_features
        for h in hidden:
            layers += [nn.Linear(d_in, h), nn.ReLU(), nn.Dropout(dropout)]   # dropout = regularization
            d_in = h
        layers.append(nn.Linear(d_in, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.flatten(start_dim=1))    # (B, 1, 100, 40) -> (B, 4000) -> (B, 3)


# ---------------------------------------------------------------------------
# rung 3, plain LSTM
# ---------------------------------------------------------------------------

class PlainLSTM(nn.Module):
    """read the 100 snapshots in order, each one is just the raw 40 numbers, no convs in front"""

    def __init__(self, n_features=40, hidden=64, dropout=0.3, n_classes=3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, x):
        x = x.squeeze(1)                  # (B, 100, 40), sequence of 100 moments
        out, _ = self.lstm(x)             # (B, 100, 64), hidden state at every moment
        last = out[:, -1, :]              # (B, 64), only the final summary is used
        return self.fc(self.drop(last))   # (B, 3)


# ---------------------------------------------------------------------------
# DeepLOB building blocks
# ---------------------------------------------------------------------------

def conv_unit(c_in, c_out, kernel, stride=1, act="leaky", padding=0):
    """conv -> activation -> batchnorm, the repeating unit in every DeepLOB block"""
    activation = nn.LeakyReLU(0.01) if act == "leaky" else nn.Tanh()
    return [nn.Conv2d(c_in, c_out, kernel_size=kernel, stride=stride, padding=padding),
            activation,
            nn.BatchNorm2d(c_out)]


class DeepLOB(nn.Module):
    """
    shapes for a batch of B windows (PyTorch order = batch, channels, time, columns)

        input                          (B, 1, 100, 40)
        block 1, 1x2 stride 2 + 2x 4x1 (B, 32, 94, 20)   price + volume combined per side per level
        block 2, 1x2 stride 2 + 2x 4x1 (B, 32, 88, 10)   ask + bid combined per level
        block 3, 1x10 + 2x 4x1         (B, 32, 82, 1)    all 10 levels combined
        inception, 3 branches x 64     (B, 192, 82, 1)   several short timescales side by side
        LSTM 64 units, last step       (B, 64)           long memory over the 82 steps
        linear                         (B, 3)            up / flat / down scores

    ablation switches
        use_inception=False -> skip inception, the LSTM reads the 32 conv features directly
        use_lstm=False      -> skip the LSTM, average the features over time instead
    """

    def __init__(self, use_inception=True, use_lstm=True, lstm_hidden=64, n_classes=3):
        super().__init__()
        self.use_inception = use_inception
        self.use_lstm = use_lstm

        # block 1, the 1x2 stride-2 conv pairs each price with its volume (40 -> 20 columns),
        # then two 4x1 convs look 4 moments back down each column (time 100 -> 97 -> 94)
        self.conv1 = nn.Sequential(
            *conv_unit(1, 32, (1, 2), stride=(1, 2)),
            *conv_unit(32, 32, (4, 1)),
            *conv_unit(32, 32, (4, 1)),
        )
        # block 2, pairs ask with bid at each level (20 -> 10 columns), tanh because these
        # are signed 'which side is stronger' signals, time 94 -> 91 -> 88
        self.conv2 = nn.Sequential(
            *conv_unit(32, 32, (1, 2), stride=(1, 2), act="tanh"),
            *conv_unit(32, 32, (4, 1), act="tanh"),
            *conv_unit(32, 32, (4, 1), act="tanh"),
        )
        # block 3, one 1x10 filter spans the whole book depth (10 -> 1 column), time 88 -> 85 -> 82
        self.conv3 = nn.Sequential(
            *conv_unit(32, 32, (1, 10)),
            *conv_unit(32, 32, (4, 1)),
            *conv_unit(32, 32, (4, 1)),
        )

        # inception, three parallel branches, padding keeps time at 82 so they stack cleanly
        if use_inception:
            self.inc1 = nn.Sequential(*conv_unit(32, 64, (1, 1)),                       # mix features
                                      *conv_unit(64, 64, (3, 1), padding=(1, 0)))       # look 3 back
            self.inc2 = nn.Sequential(*conv_unit(32, 64, (1, 1)),
                                      *conv_unit(64, 64, (5, 1), padding=(2, 0)))       # look 5 back
            self.inc3 = nn.Sequential(nn.MaxPool2d((3, 1), stride=(1, 1), padding=(1, 0)),  # strongest of 3
                                      *conv_unit(32, 64, (1, 1)))
            feat = 192
        else:
            feat = 32

        if use_lstm:
            self.lstm = nn.LSTM(input_size=feat, hidden_size=lstm_hidden, batch_first=True)
            self.fc = nn.Linear(lstm_hidden, n_classes)
        else:
            self.fc = nn.Linear(feat, n_classes)

    def features(self, x):
        """run everything up to (but not including) the LSTM, returns (B, time, features)"""
        x = self.conv3(self.conv2(self.conv1(x)))                 # (B, 32, 82, 1)
        if self.use_inception:
            x = torch.cat([self.inc1(x), self.inc2(x), self.inc3(x)], dim=1)   # (B, 192, 82, 1)
        return x.squeeze(-1).permute(0, 2, 1)                     # (B, 82, channels), time first

    def forward(self, x):
        seq = self.features(x)
        if self.use_lstm:
            out, _ = self.lstm(seq)        # (B, 82, 64)
            summary = out[:, -1, :]        # last time step = summary of the whole window
        else:
            summary = seq.mean(dim=1)      # no memory, just average every time step
        return self.fc(summary)


# ---------------------------------------------------------------------------
# registry so the notebooks can build any model by name
# ---------------------------------------------------------------------------

MODEL_BUILDERS = {
    "mlp": lambda: MLP(),
    "lstm": lambda: PlainLSTM(),
    "deeplob": lambda: DeepLOB(),
    "deeplob_no_inception": lambda: DeepLOB(use_inception=False),
    "deeplob_no_lstm": lambda: DeepLOB(use_lstm=False),
    "deeplob_cnn_only": lambda: DeepLOB(use_inception=False, use_lstm=False),
}


def input_mode_of(name):
    """models whose name ends in '_rel' were trained on our relative inputs, everything else on raw FI-2010"""
    return "relative" if name.endswith("_rel") else "raw"


def build_model(name):
    """
    build a fresh model by its short name, the '_rel' suffix only says which inputs it uses,
    names starting with 'deeplob_tune' (tuning runs) or 'deeplob_k' (other horizons) are a full DeepLOB
    """
    base = name[: -len("_rel")] if name.endswith("_rel") else name
    if base.startswith("deeplob_tune") or base.startswith("deeplob_k"):
        return DeepLOB()
    return MODEL_BUILDERS[base]()


def count_params(model):
    """number of trainable weights, used in the 'structure beats size' comparison"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

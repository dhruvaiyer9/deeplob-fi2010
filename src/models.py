# AI attribution: drafted with Claude (Anthropic) as a coding assistant, then reviewed, modified, and tested by Dhruva and Sam
# deeplob layer settings follow the authors pytorch notebook (zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books)
# models, mlp, plain lstm, deeplob (+ ablation switches)
# all take x (B, 1, 100, 40) and return logits (B, 3)
# no softmax at the end, CrossEntropyLoss does it (authors notebook did both = double softmax, we fixed that)

import torch
import torch.nn as nn


# mlp, flatten whole window, history but no structure
class MLP(nn.Module):
    def __init__(self, window=100, n_features=40, hidden=(256, 64), dropout=0.3, n_classes=3):
        super().__init__()
        layers = []
        d_in = window * n_features      # 4000
        for h in hidden:
            layers.append(nn.Linear(d_in, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            d_in = h
        layers.append(nn.Linear(d_in, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = x.flatten(start_dim=1)      # (B, 4000)
        return self.net(x)              # (B, 3)


# plain lstm, raw 40 numbers per step, time order but no convs
class PlainLSTM(nn.Module):
    def __init__(self, n_features=40, hidden=64, dropout=0.3, n_classes=3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, x):
        x = x.squeeze(1)                # (B, 100, 40)
        out, _ = self.lstm(x)           # (B, 100, 64)
        last = out[:, -1, :]            # last step only (B, 64)
        return self.fc(self.drop(last))


def conv_unit(c_in, c_out, kernel, stride=1, act="leaky", padding=0):
    # conv -> activation -> batchnorm, repeats everywhere in deeplob
    if act == "leaky":
        activation = nn.LeakyReLU(0.01)
    else:
        activation = nn.Tanh()
    return [nn.Conv2d(c_in, c_out, kernel_size=kernel, stride=stride, padding=padding),
            activation,
            nn.BatchNorm2d(c_out)]


# deeplob
# shapes (batch, channels, time, cols)
#   input                       (B, 1, 100, 40)
#   block 1, 1x2 s2 + 2x 4x1    (B, 32, 94, 20)   price + vol per side per level
#   block 2, 1x2 s2 + 2x 4x1    (B, 32, 88, 10)   ask + bid per level
#   block 3, 1x10 + 2x 4x1      (B, 32, 82, 1)    all 10 levels
#   inception, 3 x 64           (B, 192, 82, 1)   few timescales side by side
#   lstm 64, last step          (B, 64)
#   linear                      (B, 3)
# ablation, use_inception=False -> lstm reads the 32 conv feats directly
#           use_lstm=False -> avg over time instead of lstm
class DeepLOB(nn.Module):
    def __init__(self, use_inception=True, use_lstm=True, lstm_hidden=64, n_classes=3):
        super().__init__()
        self.use_inception = use_inception
        self.use_lstm = use_lstm

        # block 1, pair each price w its volume (40 -> 20), then look 4 back in time (100 -> 97 -> 94)
        self.conv1 = nn.Sequential(
            *conv_unit(1, 32, (1, 2), stride=(1, 2)),
            *conv_unit(32, 32, (4, 1)),
            *conv_unit(32, 32, (4, 1)),
        )
        # block 2, pair ask w bid at each level (20 -> 10), tanh for signed signals, time 94 -> 88
        self.conv2 = nn.Sequential(
            *conv_unit(32, 32, (1, 2), stride=(1, 2), act="tanh"),
            *conv_unit(32, 32, (4, 1), act="tanh"),
            *conv_unit(32, 32, (4, 1), act="tanh"),
        )
        # block 3, 1x10 over the whole book (10 -> 1), time 88 -> 82
        self.conv3 = nn.Sequential(
            *conv_unit(32, 32, (1, 10)),
            *conv_unit(32, 32, (4, 1)),
            *conv_unit(32, 32, (4, 1)),
        )

        # inception, 3 branches, padding keeps time at 82
        if use_inception:
            # 1x1 mix then look 3 back
            self.inc1 = nn.Sequential(*conv_unit(32, 64, (1, 1)),
                                      *conv_unit(64, 64, (3, 1), padding=(1, 0)))
            # 1x1 mix then look 5 back
            self.inc2 = nn.Sequential(*conv_unit(32, 64, (1, 1)),
                                      *conv_unit(64, 64, (5, 1), padding=(2, 0)))
            # max of 3 steps then 1x1 mix
            self.inc3 = nn.Sequential(nn.MaxPool2d((3, 1), stride=(1, 1), padding=(1, 0)),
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
        # everything before the lstm, returns (B, time, feats)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)                          # (B, 32, 82, 1)
        if self.use_inception:
            x = torch.cat([self.inc1(x), self.inc2(x), self.inc3(x)], dim=1)    # (B, 192, 82, 1)
        x = x.squeeze(-1)                          # (B, C, 82)
        return x.permute(0, 2, 1)                  # (B, 82, C), time first for the lstm

    def forward(self, x):
        seq = self.features(x)
        if self.use_lstm:
            out, _ = self.lstm(seq)                # (B, 82, 64)
            summary = out[:, -1, :]                # last step = summary of window
        else:
            summary = seq.mean(dim=1)              # no memory, just avg over time
        return self.fc(summary)


# build any model by name
def build_mlp():
    return MLP()

def build_lstm():
    return PlainLSTM()

def build_deeplob():
    return DeepLOB()

def build_no_inception():
    return DeepLOB(use_inception=False)

def build_no_lstm():
    return DeepLOB(use_lstm=False)

def build_cnn_only():
    return DeepLOB(use_inception=False, use_lstm=False)


MODEL_BUILDERS = {
    "mlp": build_mlp,
    "lstm": build_lstm,
    "deeplob": build_deeplob,
    "deeplob_no_inception": build_no_inception,
    "deeplob_no_lstm": build_no_lstm,
    "deeplob_cnn_only": build_cnn_only,
}


def input_mode_of(name):
    # '_rel' at the end = trained on relative inputs
    if name.endswith("_rel"):
        return "relative"
    return "raw"


def build_model(name):
    # '_rel' only says which inputs, same architecture
    # deeplob_tune_... (tuning runs) and deeplob_k.. (other horizons) are full deeplob
    base = name
    if name.endswith("_rel"):
        base = name[:-len("_rel")]
    if base.startswith("deeplob_tune") or base.startswith("deeplob_k"):
        return DeepLOB()
    return MODEL_BUILDERS[base]()


def count_params(model):
    # trainable weights
    total = 0
    for p in model.parameters():
        if p.requires_grad:
            total += p.numel()
    return total

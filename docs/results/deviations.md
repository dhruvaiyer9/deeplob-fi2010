### Deviations from the paper

- Data, the authors' published decimal-precision normalized copy of FI-2010 (the one their code uses).
- Our main models use relative inputs (`make_relative` in `src/data.py`), the paper-faithful raw-input run is reported alongside.
- Inception branches have 64 filters, following the authors' PyTorch code, the paper text says 32.
- Loss on raw logits, the authors' PyTorch notebook applies a softmax before `CrossEntropyLoss` (a double softmax), we removed it.
- Windows never cross a stock boundary inside a file, and the last k training samples before the validation split are dropped (embargo).
- Batch 128 and at most 50 epochs with early stopping (patience 8, never before epoch 12) to fit a T4, the paper used batch 32 and about 100 epochs.
- The paper reports Adam with lr 0.01 and eps 1, but the authors' public code uses Adam with lr 0.0001 and default eps. We tested both, plus default Adam.
- Raw-input DeepLOB uses the authors' official-code optimizer settings (Adam, lr 0.0001), not the paper's (lr 0.01, eps 1). We picked these to stay close to the authors' setup, as we only tuned the optimizer on relative inputs, where the paper's listed setting reached the worst validation loss.
- Raw-input LSTM and MLP (follow-up experiment) were trained for up to 15 epochs with Adam at lr 0.001, the same settings as their relative-input versions. The paper trained for about 100 epochs.
- All models use Adam with weight decay 1e-5 and gradient clipping at 1.0. The learning rate is halved whenever validation loss fails to improve for 3 epochs (ReduceLROnPlateau in src/train.py). The lr values we quote are starting values. This differs from the paper which describes a fixed learning rate with no scheduler, weight decay or clipping.
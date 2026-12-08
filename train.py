import os
import random
import numpy as np
import pandas as pd
import torch
import torchaudio
import pathlib
import math

from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import soundfile as sf

CSV_PATH = str(pathlib.Path(__file__).resolve().parent / "RAVDESS/organized_metadata_v1.csv")

SAMPLE_RATE = 16000
DURATION = 5

N_MFCC = 40
N_MELS = 64
N_FFT = 400
HOP_LENGTH = 160

BATCH_SIZE = 32
EPOCHS = 30
LR = 5e-5
WEIGHT_DECAY = 1e-3

D_MODEL = 256
N_HEADS = 8
NUM_LAYERS = 4
D_FF = 1024
DROPOUT = 0.3

LAMBDA_INTENSITY = 1.0

SEED = 100
CHECKPOINT_PATH = "best_model.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=100):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_samples(csv_path):
    df = pd.read_csv(csv_path)

    csv_dir = pathlib.Path(csv_path).resolve().parent

    # Resolve paths relative to the CSV file
    df["filepath"] = df["filepath"].apply(lambda p: str((csv_dir / p).resolve()))

    samples = []

    for _, row in df.iterrows():
        samples.append({
            "filepath": row["filepath"],
            "emotion": row["emotion_id"],
            "intensity": row["intensity_id"],
            "actor": row["actor"],
        })

    print(f"Loaded {len(samples)} samples")
    return samples

def split_by_actor(samples):
    actors = list(set(s["actor"] for s in samples))
    random.shuffle(actors)

    num_val_test = math.ceil(len(actors)*0.1)

    val_actors = set(actors[:num_val_test])
    test_actors = set(actors[num_val_test:num_val_test*2])
    train_actors = set(actors[num_val_test*2:])

    train_samples = [i for i in samples if i["actor"] in train_actors]
    val_samples = [i for i in samples if i["actor"] in val_actors]
    test_samples = [i for i in samples if i["actor"] in test_actors]

    print("\nActor split:")
    print(f"Train actors: {train_actors}")
    print(f"Val actors:   {val_actors}")
    print(f"Test actors:  {test_actors}")

    print("\nSample split:")
    print(f"Train: {len(train_samples)}")
    print(f"Val:   {len(val_samples)}")
    print(f"Test:  {len(test_samples)}")

    return train_samples, val_samples, test_samples


def trim_silence(
    waveform,
    sample_rate,
    threshold_db=-40,
    frame_ms=20,
    hop_ms=10,
    margin_ms=100,
):
    frame_length = int(sample_rate * frame_ms / 1000)
    hop_length = int(sample_rate * hop_ms / 1000)
    margin_samples = int(sample_rate * margin_ms / 1000)

    if waveform.numel() < frame_length:
        return waveform

    # Frame the waveform
    frames = waveform.unfold(
        0, frame_length, hop_length
    )

    # RMS energy per frame
    rms = torch.sqrt(
        torch.mean(frames ** 2, dim=1) + 1e-10
    )

    # Relative threshold based on peak frame energy
    threshold = rms.max() * (10 ** (threshold_db / 20))

    active_frames = torch.where(rms > threshold)[0]

    # If no active frames are found, return original waveform
    if active_frames.numel() == 0:
        return waveform

    start_frame = active_frames[0].item()
    end_frame = active_frames[-1].item()

    start_sample = start_frame * hop_length
    end_sample = end_frame * hop_length + frame_length

    # Keep some audio around the detected speech
    start_sample = max(0, start_sample - margin_samples)
    end_sample = min(
        waveform.numel(),
        end_sample + margin_samples,
    )

    return waveform[start_sample:end_sample]


class AudioDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples
        self.mfcc_transform = torchaudio.transforms.MFCC(
            sample_rate=SAMPLE_RATE,
            n_mfcc=N_MFCC,
            melkwargs={
                "n_fft": N_FFT,
                "hop_length": HOP_LENGTH,
                "n_mels": N_MELS,
                "center": True,
            },
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        waveform, _ = sf.read(sample["filepath"], dtype="float32")

        # Convert to mono
        if waveform.ndim == 2:
            waveform = waveform.mean(axis=1)

        # Convert to PyTorch tensor.
        waveform = torch.from_numpy(waveform)

        # Trim leading and trailing silence
        waveform = trim_silence(
            waveform,
            sample_rate=SAMPLE_RATE,
            threshold_db=-40,
            margin_ms=100,
        )

        # (1, n_mfcc, T)
        mfcc = self.mfcc_transform(waveform)

        # (n_mfcc, T) -> (T, n_mfcc)
        mfcc = mfcc.squeeze(0).transpose(0, 1)

        return (
            mfcc,
            sample["emotion"],
            sample["intensity"],
        )

def calculate_normalization(dataset):
    sum_features = torch.zeros(N_MFCC)
    sum_squared_features = torch.zeros(N_MFCC)
    total_frames = 0

    for i in range(len(dataset)):
        mfcc, _, _ = dataset[i]

        sum_features += mfcc.sum(dim=0)
        sum_squared_features += (mfcc ** 2).sum(dim=0)

        total_frames += mfcc.shape[0]

    mean = sum_features / total_frames

    variance = (
        sum_squared_features / total_frames
        - mean ** 2
    )

    std = torch.sqrt(variance)

    return mean, std

def collate_fn(batch):
    mfccs, emotions, intensities = zip(*batch)

    lengths = torch.tensor(
        [mfcc.shape[0] for mfcc in mfccs],
        dtype=torch.long,
    )

    # Pad to the longest sequence in this batch
    padded_mfccs = pad_sequence(
        mfccs,
        batch_first=True,
        padding_value=0.0,
    )

    max_len = padded_mfccs.shape[1]

    # True = padded frame, False = valid frame
    padding_mask = (
        torch.arange(max_len)[None, :] >= lengths[:, None]
    )

    emotions = torch.tensor(emotions, dtype=torch.long)
    intensities = torch.tensor(intensities, dtype=torch.long)

    return padded_mfccs, emotions, intensities, padding_mask

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=DROPOUT):
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        seq_len = x.size(1)
        d_model = x.size(2)

        position = torch.arange(
            seq_len,
            device=x.device,
            dtype=x.dtype,
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0, d_model, 2,
                device=x.device,
                dtype=x.dtype,
            ) * (-np.log(10000.0) / d_model)
        )

        pe = torch.zeros(
            seq_len, d_model,
            device=x.device,
            dtype=x.dtype,
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        return self.dropout(x + pe.unsqueeze(0))

class AudioTransformer(nn.Module):
    def __init__(
        self,
        n_mfcc=N_MFCC,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        num_layers=NUM_LAYERS,
        d_ff=D_FF,
        num_emotions=8,
        num_intensities=2,
        dropout=DROPOUT,
    ):
        super().__init__()

        self.input_projection = nn.Linear(
            n_mfcc, d_model
        )

        self.positional_encoding = PositionalEncoding(
            d_model, dropout
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.norm = nn.LayerNorm(d_model)

        # Emotion classification head
        self.emotion_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_emotions),
        )

        # Intensity classification head
        self.intensity_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_intensities),
        )

    def forward(self, x, padding_mask):
        x = self.input_projection(x)
        x = self.positional_encoding(x)

        x = self.encoder(
            x,
            src_key_padding_mask=padding_mask,
        )

        x = self.norm(x)

        mask = (~padding_mask).unsqueeze(-1)
        x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        pooled = x.sum(dim=1) / mask.sum(dim=1).clamp_min(1)

        emotion_logits = self.emotion_head(pooled)
        intensity_logits = self.intensity_head(pooled)

        return emotion_logits, intensity_logits

def run_epoch(
    model,
    loader,
    optimizer,
    device,
    mean,
    std,
    train=True,
):
    if train:
        model.train()
    else:
        model.eval()

    emotion_criterion = nn.CrossEntropyLoss()
    intensity_criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_emotion_loss = 0.0
    total_intensity_loss = 0.0

    total_emotion_correct = 0
    total_intensity_correct = 0
    total_samples = 0

    with torch.set_grad_enabled(train):
        for (
            mfcc,
            emotion_labels,
            intensity_labels,
            padding_mask,
        ) in loader:
            mfcc = mfcc.to(device)
            emotion_labels = emotion_labels.to(device)
            intensity_labels = intensity_labels.to(device)
            padding_mask = padding_mask.to(device)

            mfcc = (mfcc - mean) / std

            if train:
                optimizer.zero_grad()

            emotion_logits, intensity_logits = model(
                mfcc, padding_mask
            )

            emotion_loss = emotion_criterion(
                emotion_logits, emotion_labels
            )

            intensity_loss = intensity_criterion(
                intensity_logits, intensity_labels
            )

            loss = (
                emotion_loss
                + LAMBDA_INTENSITY * intensity_loss
            )

            if train:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()

            batch_size = emotion_labels.size(0)

            total_loss += loss.item() * batch_size
            total_emotion_loss += emotion_loss.item() * batch_size
            total_intensity_loss += intensity_loss.item() * batch_size

            total_emotion_correct += (
                emotion_logits.argmax(dim=1)
                == emotion_labels
            ).sum().item()

            total_intensity_correct += (
                intensity_logits.argmax(dim=1)
                == intensity_labels
            ).sum().item()

            total_samples += batch_size

        return (
            total_loss / total_samples,
            total_emotion_loss / total_samples,
            total_intensity_loss / total_samples,
            total_emotion_correct / total_samples,
            total_intensity_correct / total_samples,
        )

def main():
    set_seed(SEED)

    print(f"Using device: {DEVICE}")

    # Load CSV
    samples = load_samples(CSV_PATH)

    # split by actors
    train_samples, val_samples, test_samples = split_by_actor(samples)

    # Create datasets
    train_dataset = AudioDataset(train_samples)
    val_dataset = AudioDataset(val_samples)
    test_dataset = AudioDataset(test_samples)

    # Calculate normalization
    mean, std = calculate_normalization(train_dataset)

    mean = mean.to(DEVICE)
    std = std.to(DEVICE)

    # Create loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )

    # Model
    model = AudioTransformer().to(DEVICE)

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    history = []

    best_val_loss = float("inf")

    print("\nStarting training...\n")

    for epoch in range(EPOCHS):

        (
            train_loss,
            train_emotion_loss,
            train_intensity_loss,
            train_emotion_acc,
            train_intensity_acc,
        ) = (
            run_epoch(
                model,
                train_loader,
                optimizer,
                DEVICE,
                mean,
                std,
                train=True,
            )
        )

        (
            val_loss,
            val_emotion_loss,
            val_intensity_loss,
            val_emotion_acc,
            val_intensity_acc,
        ) = (
            run_epoch(
                model,
                val_loader,
                optimizer,
                DEVICE,
                mean,
                std,
                train=False,
            )
        )

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Emotion Acc: {train_emotion_acc:.4f} | "
            f"Train Intensity Acc: {train_intensity_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Emotion Acc: {val_emotion_acc:.4f} | "
            f"Val Intensity Acc: {val_intensity_acc:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.6f}"
        )

        row = {
            "epoch": epoch + 1,

            "train_loss": train_loss,
            "val_loss": val_loss,

            "train_emotion_loss": train_emotion_loss,
            "val_emotion_loss": val_emotion_loss,

            "train_intensity_loss": train_intensity_loss,
            "val_intensity_loss": val_intensity_loss,

            "train_emotion_accuracy": train_emotion_acc,
            "val_emotion_accuracy": val_emotion_acc,

            "train_intensity_accuracy": train_intensity_acc,
            "val_intensity_accuracy": val_intensity_acc,

            "train_emotion_error": 1.0 - train_emotion_acc,
            "val_emotion_error": 1.0 - val_emotion_acc,

            "train_intensity_error": 1.0 - train_intensity_acc,
            "val_intensity_error": 1.0 - val_intensity_acc,
        }

        history.append(row)
        pd.DataFrame(history).to_csv("training_history.csv", index=False)

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "mean": mean.cpu(),
                    "std": std.cpu(),
                },
                CHECKPOINT_PATH,
            )

            print("  Saved best model")

    print("\nLoading best model...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("\nEvaluating on test set...")

    (
        test_loss,
        test_emotion_loss,
        test_intensity_loss,
        test_emotion_acc,
        test_intensity_acc
    ) = (
        run_epoch(
            model,
            test_loader,
            optimizer,
            DEVICE,
            mean,
            std,
            train=False,
        )
    )

    print(f"Test Loss:             {test_loss:.4f}")
    print(f"Test Emotion Accuracy:  {test_emotion_acc:.4f}")
    print(f"Test Intensity Accuracy: {test_intensity_acc:.4f}")


if __name__ == "__main__":
    main()

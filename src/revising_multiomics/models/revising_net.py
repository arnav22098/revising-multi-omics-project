import torch
import torch.nn as nn


class ModalityEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int, dropout: float):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class FutureMRIEncoder(nn.Module):
    def __init__(self, in_channels: int = 1, latent_dim: int = 96):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.projection = nn.Linear(64, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.cnn(x).flatten(1)
        return self.projection(features)


class RevisingMultiOmicsNet(nn.Module):
    def __init__(
        self,
        input_dims: dict[str, int],
        hidden_dim: int,
        latent_dim: int,
        num_classes: int,
        dropout: float,
        enable_future_mri: bool = True,
    ):
        super().__init__()
        self.modality_order = list(input_dims.keys())
        self.encoders = nn.ModuleDict(
            {
                name: ModalityEncoder(input_dim, hidden_dim, latent_dim, dropout)
                for name, input_dim in input_dims.items()
            }
        )
        self.gates = nn.ModuleDict({name: nn.Linear(latent_dim, 1) for name in input_dims})
        self.token_attention = nn.MultiheadAttention(
            embed_dim=latent_dim,
            num_heads=4,
            batch_first=True,
            dropout=dropout,
        )
        self.enable_future_mri = enable_future_mri
        self.mri_encoder = FutureMRIEncoder(latent_dim=latent_dim) if enable_future_mri else None
        extra_tokens = 1 if enable_future_mri else 0
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim + len(input_dims) + extra_tokens, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, batch: dict[str, torch.Tensor], image: torch.Tensor | None = None):
        encoded_tokens = []
        gate_logits = []

        for name in self.modality_order:
            latent = self.encoders[name](batch[name])
            encoded_tokens.append(latent)
            gate_logits.append(self.gates[name](latent))

        tokens = torch.stack(encoded_tokens, dim=1)
        attended, _ = self.token_attention(tokens, tokens, tokens)
        gate_logits = torch.cat(gate_logits, dim=1)
        gate_weights = torch.softmax(gate_logits, dim=1)
        fused = (attended * gate_weights.unsqueeze(-1)).sum(dim=1)

        extras = [gate_weights]
        if self.enable_future_mri and image is not None:
            mri_token = self.mri_encoder(image)
            fused = fused + mri_token
            extras.append(torch.ones((fused.shape[0], 1), device=fused.device))
        elif self.enable_future_mri:
            extras.append(torch.zeros((fused.shape[0], 1), device=fused.device))

        logits = self.classifier(torch.cat([fused, *extras], dim=1))
        return logits, gate_weights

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


class BaseFusionNet(nn.Module):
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
        self.latent_dim = latent_dim
        self.enable_future_mri = enable_future_mri
        self.encoders = nn.ModuleDict(
            {
                name: ModalityEncoder(input_dim, hidden_dim, latent_dim, dropout)
                for name, input_dim in input_dims.items()
            }
        )
        self.gates = nn.ModuleDict({name: nn.Linear(latent_dim, 1) for name in input_dims})
        self.mri_encoder = FutureMRIEncoder(latent_dim=latent_dim) if enable_future_mri else None
        extra_tokens = 1 if enable_future_mri else 0
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim + len(input_dims) + extra_tokens, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def encode_modalities(self, batch: dict[str, torch.Tensor]):
        latents = []
        gate_logits = []
        for name in self.modality_order:
            latent = self.encoders[name](batch[name])
            latents.append(latent)
            gate_logits.append(self.gates[name](latent))
        tokens = torch.stack(latents, dim=1)
        gate_weights = torch.softmax(torch.cat(gate_logits, dim=1), dim=1)
        return tokens, gate_weights

    def post_fusion(self, fused: torch.Tensor, gate_weights: torch.Tensor, image: torch.Tensor | None = None):
        extras = [gate_weights]
        if self.enable_future_mri and image is not None:
            fused = fused + self.mri_encoder(image)
            extras.append(torch.ones((fused.shape[0], 1), device=fused.device))
        elif self.enable_future_mri:
            extras.append(torch.zeros((fused.shape[0], 1), device=fused.device))

        logits = self.classifier(torch.cat([fused, *extras], dim=1))
        return logits, gate_weights


class GatedFusionNet(BaseFusionNet):
    def forward(self, batch: dict[str, torch.Tensor], image: torch.Tensor | None = None):
        tokens, gate_weights = self.encode_modalities(batch)
        fused = (tokens * gate_weights.unsqueeze(-1)).sum(dim=1)
        return self.post_fusion(fused, gate_weights, image=image)


class CrossAttentionFusionNet(BaseFusionNet):
    def __init__(
        self,
        input_dims: dict[str, int],
        hidden_dim: int,
        latent_dim: int,
        num_classes: int,
        dropout: float,
        attention_heads: int = 4,
        attention_layers: int = 1,
        enable_future_mri: bool = True,
    ):
        super().__init__(
            input_dims=input_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_classes=num_classes,
            dropout=dropout,
            enable_future_mri=enable_future_mri,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, latent_dim))
        self.positional_embedding = nn.Parameter(
            torch.zeros(1, len(input_dims) + 1, latent_dim)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=attention_heads,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=attention_layers)
        self.output_norm = nn.LayerNorm(latent_dim)

    def forward(self, batch: dict[str, torch.Tensor], image: torch.Tensor | None = None):
        tokens, gate_weights = self.encode_modalities(batch)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        sequence = torch.cat([cls, tokens], dim=1) + self.positional_embedding[:, : tokens.shape[1] + 1]
        encoded = self.encoder(sequence)
        fused = self.output_norm(encoded[:, 0])
        return self.post_fusion(fused, gate_weights, image=image)


class RevisingMultiOmicsNet(CrossAttentionFusionNet):
    pass


def build_fusion_model(
    model_name: str,
    input_dims: dict[str, int],
    hidden_dim: int,
    latent_dim: int,
    num_classes: int,
    dropout: float,
    attention_heads: int = 4,
    attention_layers: int = 1,
    enable_future_mri: bool = True,
):
    if model_name in {"gated_fusion", "diablo_guided_gated"}:
        return GatedFusionNet(
            input_dims=input_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_classes=num_classes,
            dropout=dropout,
            enable_future_mri=enable_future_mri,
        )
    if model_name in {"cross_attention_fusion", "revising_multiomics"}:
        return CrossAttentionFusionNet(
            input_dims=input_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_classes=num_classes,
            dropout=dropout,
            attention_heads=attention_heads,
            attention_layers=attention_layers,
            enable_future_mri=enable_future_mri,
        )
    raise ValueError(f"Unknown fusion model variant: {model_name}")

"""マルチスケール方向予測ネットワーク (spec_04)。

時間足ごとに独立した GRU エンコーダーで系列を圧縮し、融合して3値ロジットを出力する。
時間足構成・特徴量数・window は tf_specs から動的に決まる。
"""
import torch
import torch.nn as nn


class MultiScaleNet(nn.Module):
    def __init__(
        self,
        tf_specs: dict[str, tuple[int, int]],  # {tf: (window, n_feat)}
        *,
        hidden_dim: int = 32,
        num_layers: int = 1,
        dropout: float = 0.1,
        n_classes: int = 3,
    ):
        super().__init__()
        if not tf_specs:
            raise ValueError("tf_specs is empty")
        self.tf_order = sorted(tf_specs)

        self.encoders = nn.ModuleDict()
        for tf in self.tf_order:
            _, n_feat = tf_specs[tf]
            self.encoders[tf] = nn.GRU(
                input_size=n_feat,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )

        fusion_in = hidden_dim * len(self.tf_order)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fusion_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        reps = []
        for tf in self.tf_order:
            _, h = self.encoders[tf](x[tf])  # h: (num_layers, B, hidden)
            reps.append(h[-1])  # 最終層の隠れ状態 (B, hidden)
        fused = torch.cat(reps, dim=1)
        return self.head(fused)  # (B, n_classes) logits

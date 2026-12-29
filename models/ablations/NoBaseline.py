"""
Main Model ablation: NoBaseline.

Remove baseline estimation, both deviation pathways and baseline auxiliary losses.
All retained modules are defined locally and follow the Main Model implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# =============================================================================
# Multi-Scale Feature Extraction Components
# =============================================================================

class SqueezeExcitation(nn.Module):
    """Channel attention mechanism for feature recalibration."""
    
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        scale = self.fc(x).unsqueeze(-1)
        return x * scale


class MultiScaleDilatedConvBlock(nn.Module):
    """
    Multi-Scale Dilated Convolution Block (MSDCB)
    
    Captures temporal features at multiple scales using parallel dilated convolutions.
    """
    
    def __init__(self, in_channels, out_channels, dilations=[1, 2, 4, 8]):
        super().__init__()
        branch_channels = out_channels // len(dilations)
        
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_channels, branch_channels, kernel_size=7, 
                         padding=3*d, dilation=d, bias=False),
                nn.BatchNorm1d(branch_channels),
                nn.GELU()
            ) for d in dilations
        ])
        
        self.fusion = nn.Sequential(
            nn.Conv1d(branch_channels * len(dilations), out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.GELU()
        )
        
        self.se = SqueezeExcitation(out_channels, reduction=4)
        
    def forward(self, x):
        branch_outputs = [branch(x) for branch in self.branches]
        multi_scale = torch.cat(branch_outputs, dim=1)
        fused = self.fusion(multi_scale)
        return self.se(fused)


class ResidualDenseBlock(nn.Module):
    """
    Residual Dense Block with growth rate for rich feature extraction.
    """
    
    def __init__(self, channels, growth_rate=32, num_layers=4):
        super().__init__()
        self.layers = nn.ModuleList()
        
        for i in range(num_layers):
            in_ch = channels + i * growth_rate
            self.layers.append(nn.Sequential(
                nn.Conv1d(in_ch, growth_rate, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm1d(growth_rate),
                nn.GELU()
            ))
        
        self.lff = nn.Conv1d(channels + num_layers * growth_rate, channels, kernel_size=1)
        
    def forward(self, x):
        features = [x]
        for layer in self.layers:
            out = layer(torch.cat(features, dim=1))
            features.append(out)
        return x + self.lff(torch.cat(features, dim=1))


class CNNEncoder(nn.Module):
    """
    CNN Encoder with Multi-Scale Dilated Convolutions and Residual Dense Blocks.
    (Identical to TransCNN_v5)
    """
    
    def __init__(self, input_channels=1, base_channels=32, final_channels=128,
                 dropout=0.1):
        super().__init__()
        
        # Stage 1: input_channels -> base_channels
        self.stage1 = nn.Sequential(
            MultiScaleDilatedConvBlock(input_channels, base_channels, dilations=[1, 2, 4, 8]),
            ResidualDenseBlock(base_channels, growth_rate=16, num_layers=3),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
            nn.Dropout(dropout)
        )

        # Stage 2: base_channels -> base_channels * 2
        self.stage2 = nn.Sequential(
            MultiScaleDilatedConvBlock(base_channels, base_channels * 2, dilations=[1, 2, 4]),
            ResidualDenseBlock(base_channels * 2, growth_rate=24, num_layers=3),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        )

        # Stage 3: base_channels * 2 -> final_channels
        self.stage3 = nn.Sequential(
            MultiScaleDilatedConvBlock(base_channels * 2, final_channels, dilations=[1, 2]),
            ResidualDenseBlock(final_channels, growth_rate=32, num_layers=3),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        )

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return x


# =============================================================================
# Baseline Estimation Branch
# =============================================================================



# =============================================================================
# Deviation-based Classification Branch with MIL Interpretability
# =============================================================================





class EvidenceAccumulationMIL(nn.Module):
    """
    Evidence Accumulation MIL - Monotonic, Clinically Aligned, Interpretable.
    
    Instead of attention-weighted logits, each time point outputs NON-NEGATIVE
    evidence for each class (via softplus). Evidence is then SUMMED over time.
    
    Key Properties:
    1. MONOTONIC: More evidence at any time point can only increase class score
    2. ADDITIVE: Total evidence = sum of per-time-point evidence (fully decomposable)
    3. INTERPRETABLE: Evidence[t] directly shows how much time t contributes to each class
    4. CLINICALLY ALIGNED: Abnormal patterns accumulate evidence for abnormal class
    
    Mathematical formulation:
        evidence[t] = softplus(linear(features[t]))  # Non-negative per time point
        total_evidence = sum(evidence[t] for t in 1..L)  # Accumulate over time
        bag_logits = total_evidence / (L * temperature)  # Normalize for stability
    
    Args:
        input_dim: Feature dimension per time point
        num_classes: Number of output classes
        hidden_dim: Hidden dimension for evidence projection
        temperature: Temperature for evidence normalization (default: 1.0)
    """
    
    def __init__(self, input_dim, num_classes=2, hidden_dim=64, temperature=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.temperature = temperature
        
        # Feature transform before evidence projection
        self.feature_transform = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        
        # Evidence projection: outputs raw scores before softplus
        self.evidence_proj = nn.Linear(hidden_dim, num_classes)
        
        # Softplus for non-negative evidence (smoother than ReLU)
        self.softplus = nn.Softplus(beta=1.0)
        
    def forward(self, x):
        """
        Args:
            x: Features [B, L, C]
            
        Returns:
            bag_logits: [B, num_classes] aggregated prediction (normalized total evidence)
            evidence: [B, L, num_classes] non-negative per-time-point evidence
            total_evidence: [B, num_classes] raw summed evidence before normalization
        """
        B, L, C = x.shape
        
        # Transform features
        h = self.feature_transform(x)  # [B, L, hidden_dim]
        
        # Project to evidence space and apply softplus for non-negativity
        raw_evidence = self.evidence_proj(h)  # [B, L, num_classes]
        evidence = self.softplus(raw_evidence)  # [B, L, num_classes] - NON-NEGATIVE
        
        # Accumulate evidence over time (sum aggregation)
        total_evidence = evidence.sum(dim=1)  # [B, num_classes]
        
        # Normalize for numerical stability (scale by sequence length and temperature)
        bag_logits = total_evidence / (L * self.temperature)  # [B, num_classes]
        
        return bag_logits, evidence, total_evidence


# =============================================================================
# Main Explainable Model
# =============================================================================

class ExplainableCTGClassifier(nn.Module):
    """Remove baseline estimation, both deviation pathways and baseline auxiliary losses."""

    def __init__(
        self,
        input_channels=1,
        num_classes=2,
        base_channels=32,
        final_channels=128,
        dropout=0.1,
        baseline_window=31,
        deviation_window=31,
        evidence_hidden=64,
        evidence_temperature=1.0,
        deviation_channels=32,
        detach_baseline=True,
    ):
        super().__init__()
        
        if input_channels != 1:
            raise ValueError("Signal deviation requires a single normalized FHR channel")
        if final_channels < 16:
            raise ValueError("Final channels must be at least 16 for baseline projection")
        if not math.isfinite(evidence_temperature) or evidence_temperature <= 0:
            raise ValueError("Evidence temperature must be positive and finite")

        self.deviation_channels = deviation_channels
        self.detach_baseline = detach_baseline
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.final_channels = final_channels
        
        self.encoder = CNNEncoder(
            input_channels=input_channels,
            base_channels=base_channels,
            final_channels=final_channels,
            dropout=dropout
        )
        
        self.feature_fusion = nn.Sequential(
            nn.Conv1d(final_channels, final_channels,
                      kernel_size=1, bias=False),
            nn.BatchNorm1d(final_channels),
            nn.GELU()
        )

        # Keep the original evidence MIL after multi-channel feature fusion
        self.evidence_mil = EvidenceAccumulationMIL(
            input_dim=final_channels,
            num_classes=num_classes,
            hidden_dim=evidence_hidden,
            temperature=evidence_temperature
        )

        # Store config
        self.evidence_temperature = evidence_temperature
        
        # Positional encoding (helps with temporal ordering)
        self.use_positional_encoding = True
        
    def _get_positional_encoding(self, seq_len, d_model, device):
        """Fixed sinusoidal positional encoding."""
        pe = torch.zeros(seq_len, d_model, device=device)
        position = torch.arange(0, seq_len, dtype=torch.float, device=device).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float, device=device) * 
                            (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(position * div_term[:d_model//2])
        return pe
        


    def forward(self, x, return_interpretability=False, invalid_mask=None):
        """Return classification logits or the retained branch outputs."""
        features = self.encoder(x)

        # Preserve the backbone residual and fuse the retained representations.
        combined = features
        fused_features = features + self.feature_fusion(combined)
        combined = fused_features.transpose(1, 2)

        if self.use_positional_encoding:
            pe = self._get_positional_encoding(combined.shape[1], combined.shape[2],
                                               combined.device)
            combined = combined + pe.unsqueeze(0)

        bag_logits, evidence, total_evidence = self.evidence_mil(combined)

        if return_interpretability:
            return {
                'logits': bag_logits,
                'evidence': evidence,
                'total_evidence': total_evidence,
            }
        return bag_logits

    def predict_proba(self, x, invalid_mask=None):
        """Get probability predictions."""
        logits = self.forward(x, invalid_mask=invalid_mask)
        return F.softmax(logits, dim=-1)
    
    def predict(self, x, invalid_mask=None):
        """Get class predictions."""
        logits = self.forward(x, invalid_mask=invalid_mask)
        return torch.argmax(logits, dim=-1)
    
    

    def get_interpretation(self, x, target_class=None, invalid_mask=None):
        """Return available outputs without fabricating removed explanations."""
        outputs = self.forward(x, return_interpretability=True, invalid_mask=invalid_mask)
        outputs['prediction'] = outputs['logits'].argmax(dim=-1)
        outputs['probabilities'] = F.softmax(outputs['logits'], dim=-1)
        if 'evidence' in outputs:
            if target_class is None:
                target_class = outputs['prediction']
            batch_idx = torch.arange(x.shape[0], device=x.device)
            selected = outputs['evidence'][batch_idx, :, target_class]
            total = outputs['total_evidence'][batch_idx, target_class]
            outputs['class_evidence'] = selected
            outputs['evidence_ratio'] = selected / (total.unsqueeze(1) + 1e-8)
        return outputs



def count_parameters(model):
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)



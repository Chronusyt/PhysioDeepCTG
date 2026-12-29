import os
from pathlib import Path
import torch
from torch.utils.data import Dataset
import numpy as np
from preprocessing.normalization import create_normalized_multichannel, MultiChannelNormConfig, NormalizationMethod

class CTGDataset(Dataset):
    def __init__(self, df, data_root, feature_channels=['raw_fhr', 'clean_fhr', 'baseline', 'baseline_var', 'stv', 'ltv', 'acc', 'dec', 'fmp', 'mask']):
        self.df = df
        self.data_root = data_root
        self.feature_channels = feature_channels
        
        # Features handled by `create_normalized_multichannel`
        self.normalized_features_list = ['raw_fhr', 'clean_fhr', 'baseline', 'deviation', 'baseline_var', 'stv', 'ltv']
        
        # Determine secondary features dynamically: those in feature_channels but NOT in the normalized list
        self.secondary_features = [feat for feat in self.feature_channels if feat not in self.normalized_features_list]
        self.config = MultiChannelNormConfig(raw_fhr_method=NormalizationMethod.PHYSIOLOGICAL_CENTERED,
                                             clean_fhr_method=NormalizationMethod.PHYSIOLOGICAL_CENTERED,
                                             baseline_method=NormalizationMethod.PHYSIOLOGICAL_CENTERED,
                                             deviation_method=NormalizationMethod.DEVIATION_PHYSIOLOGICAL_CENTERED,
                                             baseline_var_method=NormalizationMethod.BASELINE_VARIABILITY_PHYSIOLOGICAL_CENTERED,
                                             stv_method=NormalizationMethod.STV_PHYSIOLOGICAL_CENTERED,
                                             ltv_method=NormalizationMethod.LTV_PHYSIOLOGICAL_CENTERED
                                             )


    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        sample_name = self.df.iloc[idx]['record_id']
        data = np.load(os.path.join(self.data_root, f"{sample_name}.npz"), allow_pickle=True)

        if 'deviation' in self.feature_channels:
            # Compute deviation if not present
            data['deviation'] = data['raw_fhr'] - data['baseline']
        
        # 1. Prepare data for create_normalized_multichannel
        normalized_channels = create_normalized_multichannel(
            raw_fhr=data['raw_fhr'] if 'raw_fhr' in self.feature_channels else None,
            clean_fhr=data['clean_fhr'] if 'clean_fhr' in self.feature_channels else None,
            baseline=data['baseline'] if 'baseline' in self.feature_channels else None,
            deviation=data['deviation'] if 'deviation' in self.feature_channels else None,
            baseline_var=data['baseline_var'] if 'baseline_var' in self.feature_channels else None,
            stv=data['stv'] if 'stv' in self.feature_channels else None,
            ltv=data['ltv'] if 'ltv' in self.feature_channels else None,
            config=self.config
        )

        # 2. Collect other channels to concatenate
        channels_to_concat = [normalized_channels]
        
        for feat in self.secondary_features:
            feat_data = data[feat]
            if feat_data.ndim == 1:
                feat_data = feat_data[:, np.newaxis]
            channels_to_concat.append(feat_data)

        # 3. Concatenate all processed channels
        normalized_signal = np.concatenate(channels_to_concat, axis=-1).astype(np.float32)
        normalized_signal = torch.from_numpy(normalized_signal).float()
        label = torch.tensor(data['label']).long()

        return normalized_signal.transpose(0, 1).contiguous(), label
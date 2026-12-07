from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DINOv3ViTConfig, DINOv3ViTModel


class BaseDPTSegmentation(nn.Module):
    def __init__(
        self,
        num_classes=1,
        num_outputs: int = 3,
        encoder_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        features: int = 256,
        out_channels: Optional[List[int]] = None,
        use_bn: bool = True,
        use_clstoken: bool = False,
    ):
        super().__init__()
        self.patch_size = 16
        self.encoder_name = encoder_name

        if encoder_name != "facebook/dinov3-vitb16-pretrain-lvd1689m":
            raise ValueError("This BEN3 checkpoint is built for facebook/dinov3-vitb16-pretrain-lvd1689m.")

        encoder_config = DINOv3ViTConfig(
            patch_size=16,
            hidden_size=768,
            intermediate_size=3072,
            num_hidden_layers=12,
            num_attention_heads=12,
            hidden_act="gelu",
            attention_dropout=0.0,
            initializer_range=0.02,
            layer_norm_eps=1e-5,
            rope_theta=100.0,
            image_size=224,
            num_channels=3,
            query_bias=True,
            key_bias=False,
            value_bias=True,
            proj_bias=True,
            mlp_bias=True,
            layerscale_value=1.0,
            drop_path_rate=0.0,
            use_gated_mlp=False,
            num_register_tokens=4,
            pos_embed_shift=None,
            pos_embed_jitter=None,
            pos_embed_rescale=2.0,
        )
        self.encoder = DINOv3ViTModel(encoder_config)
        self.intermediate_layer_idx = {"facebook/dinov3-vitb16-pretrain-lvd1689m": [2, 5, 8, 11]}
        dim = self.encoder.config.hidden_size
        self.n_register_tokens = getattr(self.encoder.config, "num_register_tokens", 4)
        out_channels = out_channels or [256, 512, 1024, 1024]
        self.seg_head = self._create_segmentation_head(
            nclass=num_classes,
            num_outputs=num_outputs,
            in_channels=dim,
            features=features,
            use_bn=use_bn,
            out_channels=out_channels,
            use_clstoken=use_clstoken,
            patch_size=self.patch_size,
        )

    def _create_segmentation_head(self, **kwargs):
        raise NotImplementedError

    def extract_intermediate_features(self, x):
        layer_indices = self.intermediate_layer_idx.get(self.encoder_name, [2, 5, 8, 11])
        outputs = self.encoder(pixel_values=x, output_hidden_states=True, return_dict=True)
        hidden_states = outputs.hidden_states
        features = []
        for layer_idx in layer_indices:
            hidden_state = hidden_states[layer_idx]
            if self.seg_head.use_clstoken:
                cls_token = hidden_state[:, 0]
                patch_tokens = hidden_state[:, 1 + self.n_register_tokens:]
                features.append((patch_tokens, cls_token))
            else:
                patch_tokens = hidden_state[:, 1 + self.n_register_tokens:]
                features.append((patch_tokens,))
        return features


class DPTSegmentation(BaseDPTSegmentation):
    def _create_segmentation_head(self, **kwargs):
        return DPTSegmentationHead(**kwargs)

    def forward(self, x):
        h, w = x.shape[-2:]
        features = self.extract_intermediate_features(x)
        patch_h, patch_w = (h // 16, w // 16)
        return self.seg_head(features, patch_h, patch_w)


class BaseDPTSegmentationHead(nn.Module):
    def __init__(
        self,
        nclass,
        in_channels,
        num_outputs: int = 3,
        features=256,
        use_bn=False,
        out_channels=[256, 512, 1024, 1024],
        use_clstoken=False,
        patch_size=16,
    ):
        super().__init__()
        self.nclass = nclass
        self.patch_size = patch_size
        self.use_clstoken = use_clstoken
        self.projects = nn.ModuleList(
            [nn.Conv2d(in_channels, out_channel, kernel_size=1, stride=1, padding=0) for out_channel in out_channels]
        )
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(out_channels[0], out_channels[0], kernel_size=4, stride=4, padding=0),
                nn.ConvTranspose2d(out_channels[1], out_channels[1], kernel_size=2, stride=2, padding=0),
                nn.Identity(),
                nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1),
            ]
        )
        if use_clstoken:
            self.readout_projects = nn.ModuleList(
                [nn.Sequential(nn.Linear(2 * in_channels, in_channels), nn.GELU()) for _ in range(4)]
            )
        else:
            self.readout_projects = None
        self.scratch = _make_scratch(out_channels, features, groups=1, expand=False)
        self.scratch.refinenet1 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet2 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet3 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet4 = _make_fusion_block(features, use_bn)
        self.mask_head = MultiMaskHead(features, num_outputs, inter_features=32)
        self.classifier_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(features, 64),
            nn.ReLU(True),
            nn.Linear(64, num_outputs),
        )

    def process_encoder_features(self, out_features, patch_h, patch_w):
        processed_features = []
        for i, feature_tuple in enumerate(out_features):
            if self.use_clstoken:
                patch_tokens, cls_token = feature_tuple[0], feature_tuple[1]
                readout = cls_token.unsqueeze(1).expand_as(patch_tokens)
                x = self.readout_projects[i](torch.cat((patch_tokens, readout), -1))
            else:
                x = feature_tuple[0]
            x = x.permute(0, 2, 1).reshape(x.shape[0], x.shape[-1], patch_h, patch_w)
            x = self.projects[i](x)
            x = self.resize_layers[i](x)
            processed_features.append(x)
        return processed_features


class DPTSegmentationHead(BaseDPTSegmentationHead):
    def forward(self, out_features, patch_h, patch_w):
        processed_features = self.process_encoder_features(out_features, patch_h, patch_w)
        layer_1_rn = self.scratch.layer1_rn(processed_features[0])
        layer_2_rn = self.scratch.layer2_rn(processed_features[1])
        layer_3_rn = self.scratch.layer3_rn(processed_features[2])
        layer_4_rn = self.scratch.layer4_rn(processed_features[3])
        path_4 = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        path_3 = self.scratch.refinenet3(path_4, layer_3_rn, size=layer_2_rn.shape[2:])
        path_2 = self.scratch.refinenet2(path_3, layer_2_rn, size=layer_1_rn.shape[2:])
        path_1 = self.scratch.refinenet1(path_2, layer_1_rn)
        aux_out = self.classifier_head(path_1)
        pred_masks = self.mask_head(path_1, (int(patch_h * self.patch_size), int(patch_w * self.patch_size)))
        return pred_masks, aux_out


def _make_scratch(in_shape, out_shape, groups=1, expand=False):
    scratch = nn.Module()
    out_shape1 = out_shape
    out_shape2 = out_shape * 2 if expand else out_shape
    out_shape3 = out_shape * 4 if expand else out_shape
    out_shape4 = (out_shape * 8 if expand else out_shape) if len(in_shape) >= 4 else None
    scratch.layer1_rn = nn.Conv2d(in_shape[0], out_shape1, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer2_rn = nn.Conv2d(in_shape[1], out_shape2, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer3_rn = nn.Conv2d(in_shape[2], out_shape3, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    if len(in_shape) >= 4:
        scratch.layer4_rn = nn.Conv2d(in_shape[3], out_shape4, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    return scratch


class ResidualConvUnit(nn.Module):
    def __init__(self, features, activation, bn):
        super().__init__()
        self.bn = bn
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        if self.bn:
            self.bn1 = nn.BatchNorm2d(features)
            self.bn2 = nn.BatchNorm2d(features)
        self.activation = activation

    def forward(self, x):
        out = self.activation(x)
        out = self.conv1(out)
        if self.bn:
            out = self.bn1(out)
        out = self.activation(out)
        out = self.conv2(out)
        if self.bn:
            out = self.bn2(out)
        return out + x


class FeatureFusionBlock(nn.Module):
    def __init__(self, features, activation, deconv=False, bn=False, expand=False, align_corners=False, size=None):
        super().__init__()
        self.deconv = deconv
        self.align_corners = align_corners
        self.expand = expand
        self.size = size
        out_features = features // 2 if expand else features
        self.out_conv = nn.Conv2d(features, out_features, kernel_size=1, stride=1, padding=0, bias=True)
        self.resConfUnit1 = ResidualConvUnit(features, activation, bn)
        self.resConfUnit2 = ResidualConvUnit(features, activation, bn)

    def forward(self, *xs, size=None):
        output = xs[0]
        if len(xs) == 2:
            output = output + self.resConfUnit1(xs[1])
        output = self.resConfUnit2(output)
        if size is not None:
            modifier = {"size": size}
        elif self.size is not None:
            modifier = {"size": self.size}
        else:
            modifier = {"scale_factor": 2}
        output = F.interpolate(output, **modifier, mode="bilinear", align_corners=self.align_corners)
        return self.out_conv(output)


def _make_fusion_block(features, use_bn, size=None):
    return FeatureFusionBlock(features, nn.ReLU(False), deconv=False, bn=use_bn, expand=False, align_corners=False, size=size)


class MultiMaskHead(nn.Module):
    def __init__(self, in_features: int, n_masks: int, inter_features: int = 32):
        super().__init__()
        self.output_conv1 = nn.Conv2d(in_features, in_features // 2, kernel_size=3, stride=1, padding=1)
        self.upsample_2x = nn.Sequential(
            nn.ConvTranspose2d(in_features // 2, inter_features * 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_features * 2, inter_features * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.mask_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(inter_features * 2, inter_features, kernel_size=3, stride=1, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(inter_features, 1, kernel_size=1, stride=1, padding=0),
                )
                for _ in range(n_masks)
            ]
        )

    def forward(self, x, target_size):
        feat = self.output_conv1(x)
        feat = self.upsample_2x(feat)
        feat = F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False, antialias=False)
        return torch.cat([head(feat) for head in self.mask_heads], dim=1)

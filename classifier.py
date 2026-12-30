"""Three five-fold image models and the CatBoost classifier."""
import json
import numpy as np
from catboost import CatBoostClassifier
from collections import OrderedDict
import torch
from torch import nn
from torchvision.models import mobilenet_v3_large, convnext_small
CLASSES = ["early_leaf_spot", "early_rust", "healthy_leaf", "late_leaf_spot", "nutrition_deficiency", "rust"]

class ImprovedMobileNetV3(nn.Module):
    def __init__(self):
        super().__init__()
        base = mobilenet_v3_large(weights=None)
        self.features = base.features
        channels = base.classifier[0].in_features
        self.head = nn.Sequential(OrderedDict([
            ("conv3x3", nn.Conv2d(channels, 256, 3, padding=1, bias=False)),
            ("bn256", nn.BatchNorm2d(256)),
            ("relu256", nn.ReLU()),
            ("pool1", nn.MaxPool2d(2)),
            ("conv5x5", nn.Conv2d(256, 128, 5, padding=2, bias=False)),
            ("bn128", nn.BatchNorm2d(128)),
            ("relu128", nn.ReLU()),
            ("pool2", nn.MaxPool2d(2)),
            ("global_pool", nn.AdaptiveAvgPool2d(1)),
            ("flatten", nn.Flatten()),
            ("dense512", nn.Linear(128, 512)),
            ("relu512", nn.ReLU()),
            ("dropout40", nn.Dropout(0.4)),
            ("dense256", nn.Linear(512, 256)),
            ("relu_dense256", nn.ReLU()),
            ("dropout30", nn.Dropout(0.3)),
            ("logits", nn.Linear(256, len(CLASSES))),
        ]))

    def forward(self, x):
        return self.head(self.features(x))

def conv(cin, cout, kernel, stride=1, swish=False):
    padding = "same" if stride == 1 else kernel // 2
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, stride, padding, bias=False),
                         nn.BatchNorm2d(cout), nn.SiLU() if swish else nn.ReLU())

class ImprovedGoogLeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(OrderedDict([
            ("conv1", conv(3, 24, 3, 2)), ("pool1", nn.MaxPool2d(2)),
            ("conv2", conv(24, 24, 3)), ("conv3", conv(24, 18, 3)),
            ("conv4", conv(18, 12, 2)), ("conv5", conv(12, 18, 3)),
            ("pool2", nn.MaxPool2d(2)),
        ]))
        self.branches = nn.ModuleDict({
            "pointwise": conv(18, 24, 1),
            "horizontal3": nn.Sequential(conv(18, 12, 1), conv(12, 24, (1, 3), swish=True)),
            "horizontal5": nn.Sequential(conv(18, 12, 1), conv(12, 24, (1, 5), swish=True)),
            "horizontal7": nn.Sequential(conv(18, 12, 1), conv(12, 24, (1, 7), swish=True)),
            "square3": nn.Sequential(conv(18, 12, 1), conv(12, 24, 3)),
            "pooled5": nn.Sequential(nn.MaxPool2d(3, 1, 1), conv(18, 12, 1), conv(12, 24, 5)),
        })
        self.concat = nn.Identity()
        self.head = nn.Sequential(OrderedDict([
            ("pool3", nn.MaxPool2d(2)), ("gap", nn.AdaptiveAvgPool2d(1)),
            ("flatten", nn.Flatten()), ("dense80", nn.Linear(144, 80)), ("relu80", nn.ReLU()),
            ("dense40", nn.Linear(80, 40)), ("relu40", nn.ReLU()), ("logits", nn.Linear(40, 6)),
        ]))

    def forward(self, x):
        x = self.stem(x)
        merged = self.concat(torch.cat([branch(x) for branch in self.branches.values()], dim=1))
        return self.head(merged)

class ImprovedConvNeXtSmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = convnext_small(weights=None).features
        layers = []
        in_channels = 768
        for number, channels in enumerate((256, 128, 64, 56), start=1):
            activation = nn.SiLU() if number <= 2 else nn.ReLU()
            layers.extend([
                (f"conv{number}", nn.Conv2d(in_channels, channels, 3, padding=1, bias=False)),
                (f"bn{number}", nn.BatchNorm2d(channels)),
                (f"act{number}", activation),
            ])
            if number in (1, 3):
                # For a 2x2 stride-2 pool, ceil_mode preserves the odd trailing edge.
                layers.append((f"pool{number}", nn.MaxPool2d(2, 2, ceil_mode=True)))
            in_channels = channels
        layers.extend([
            ("global_pool", nn.AdaptiveAvgPool2d(1)), ("flatten", nn.Flatten()),
            ("dense512", nn.Linear(56, 512)), ("bn512", nn.BatchNorm1d(512)),
            ("relu512", nn.ReLU()), ("dropout40", nn.Dropout(0.4)),
            ("dense256", nn.Linear(512, 256)), ("bn256", nn.BatchNorm1d(256)),
            ("relu256", nn.ReLU()), ("dropout30", nn.Dropout(0.3)),
            ("logits", nn.Linear(256, len(CLASSES))),
        ])
        self.head = nn.Sequential(OrderedDict(layers))

    def forward(self, x):
        return self.head(self.features(x))

SIGNATURE = "2860c30b31bd145217ef643400a2ab662e8390831ced35a6bc302bf971b9aa9a"
SEEDS = range(42, 52)
CONSTRUCTORS = {
    "mobilenetv3": ImprovedMobileNetV3,
    "googlenet": ImprovedGoogLeNet,
    "convnext_small": ImprovedConvNeXtSmall,
}



def load_stack(root, device):
    signature = (root / "run_signature.txt").read_text().strip()
    settings = json.loads((root / "settings.json").read_text())
    assert settings["classes"] == CLASSES
    models = []
    for name, build in CONSTRUCTORS.items():
        family = []
        for fold in range(1, 6):
            path = root / "models" / name / f"fold_{fold}" / "epoch_15.pt"
            if not path.is_file():
                path = root / f"{name}_fold_{fold}_epoch_15.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            assert (state["signature"], state["name"], state["fold"], state["epoch"]) == (signature, name, fold, 15)
            model = build()
            model.load_state_dict(state["model"])
            family.append(model.to(device).eval())
        models.append(family)
    meta = CatBoostClassifier()
    meta.load_model(str(root / "stack.cbm"))
    np.testing.assert_array_equal(meta.classes_, np.arange(6))
    return models, meta




@torch.inference_mode()
def infer(vid,net,meta):
    parts=[]
    for family in net:
        q=[m(vid).softmax(1).double() for m in family]
        parts.append(torch.stack(q).mean(0))
    predictions=meta.predict_proba(torch.cat(parts,dim=1).cpu().numpy(),thread_count=1)
    assert np.isfinite(predictions).all() and np.all((predictions>=0)&(predictions<=1))
    np.testing.assert_allclose(predictions.sum(1),1,atol=1e-9,rtol=0)
    return predictions

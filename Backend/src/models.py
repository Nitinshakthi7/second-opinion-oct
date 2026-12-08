"""Model registry: every model we train, built by name (Part B, Baton 3).

Run the self-check from the Backend/ folder:  python -m src.models

The registry works like src/datasets.py: one line per model, one builder
function each. Adding a seventh model = one new function + one registry line.

RULE (team plan, section 4): no pretrained weights, ever. Published
architectures are imported for their STRUCTURE only, with weights=None, and
every weight is learned by us on MedMNIST data. build_model() also marks every
model with two attributes so utils.assert_no_pretrained() can trust it:
    model.built_by_build_model = True
    model.pretrained_weights = None
"""
import torch
import torch.nn as nn
from torchvision import models as torchvision_models

# ---- The registry ----------------------------------------------------------
# name (lowercase) -> builder function(in_channels, n_classes, **switches)
REGISTRY = {}


def _register(name):
    """Decorator that files a builder function in the registry under `name`."""
    def decorator(builder):
        if name in REGISTRY:
            raise ValueError(f"Model name used twice: {name}")
        REGISTRY[name] = builder
        return builder
    return decorator


# ---- Small helpers used by our own designs ---------------------------------

def _channels(width, base):
    """Integer channel count = base * width, at least 1 (width may be 0.5)."""
    return max(1, int(round(width * base)))


class ConvBlock(nn.Module):
    """Conv 3x3 -> (BatchNorm) -> ReLU -> MaxPool: one downsampling stage."""

    def __init__(self, in_ch, out_ch, use_batchnorm=True):
        super().__init__()
        # When BatchNorm follows, the conv bias is redundant (the norm layer
        # re-centres the values), so we switch it off to save parameters.
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1,
                              bias=not use_batchnorm)
        self.norm = nn.BatchNorm2d(out_ch) if use_batchnorm else nn.Identity()
        self.relu = nn.ReLU()
        # ceil_mode=True: a 1x1 feature map stays 1x1 instead of collapsing to
        # 0x0, which lets cnn_deep (5 blocks) run on 28x28 images.
        self.pool = nn.MaxPool2d(2, ceil_mode=True)

    def forward(self, x):
        return self.pool(self.relu(self.norm(self.conv(x))))


class ResidualBlock(nn.Module):
    """A residual block written BY HAND (no torchvision import).

    out = ReLU( F(x) + shortcut(x) ), where F = two 3x3 convolutions (each
    with BatchNorm) and shortcut = x unchanged when the channel count is the
    same, or a 1x1 convolution when it changes. This is what makes ResNet
    able to add layers without losing the original signal.
    """

    def __init__(self, in_ch, out_ch, use_batchnorm=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1,
                               bias=not use_batchnorm)
        self.norm1 = nn.BatchNorm2d(out_ch) if use_batchnorm else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1,
                               bias=not use_batchnorm)
        self.norm2 = nn.BatchNorm2d(out_ch) if use_batchnorm else nn.Identity()
        self.relu = nn.ReLU()
        if in_ch != out_ch:
            # 1x1 conv on the shortcut: match channels AND keep the spatial
            # size (kernel 1, stride 1), so the addition is possible.
            self.shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1,
                                      bias=not use_batchnorm)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class CustomCNN(nn.Module):
    """Our own plain CNN: `depth` ConvBlocks, global average pooling, Linear.

    Filters double each block: width*32, width*64, width*128, ...
    Switches (use_batchnorm, depth, dropout, width) let an ablation change
    exactly ONE thing (plan, Baton 3); the baseline must stay as described.
    """

    def __init__(self, in_channels=1, n_classes=2, depth=3, width=1.0,
                 use_batchnorm=True, dropout=0.0):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout must be in [0, 1]")
        filters = [_channels(width, 32 * 2 ** d) for d in range(depth)]
        ch = [in_channels] + filters
        self.blocks = nn.Sequential(
            *[ConvBlock(ch[i], ch[i + 1], use_batchnorm) for i in range(depth)]
        )
        self.gap = nn.AdaptiveAvgPool2d(1)  # global average pooling
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(filters[-1], n_classes)

    def forward(self, x):
        return self.classifier(self.dropout(self.flatten(self.gap(self.blocks(x)))))


class ResidualCNN(nn.Module):
    """Our own residual CNN: conv stem, then ResidualBlocks with MaxPool.

    Each stage doubles the channels (width*32 -> width*64 -> ...) and halves
    the map with a 2x2 MaxPool (ceil_mode=True keeps 1x1 maps alive).
    """

    def __init__(self, in_channels=1, n_classes=2, depth=3, width=1.0,
                 use_batchnorm=True, dropout=0.0):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout must be in [0, 1]")
        # The stem is a plain 3x3 conv (audit F-04 documents the choice): no
        # BatchNorm here, unlike CustomCNN's blocks, so our residual stem is
        # exactly He et al.'s CIFAR stem shape (conv only before the first
        # residual stage). The analytic parameter count of cnn_residual
        # (1,206,818 at 1-channel/2-class) assumes this - changing it would
        # silently break the Appendix B numbers.
        stem = nn.Conv2d(in_channels, _channels(width, 32), kernel_size=3,
                         padding=1, bias=not use_batchnorm)
        layers = [stem]
        ch = _channels(width, 32)
        for d in range(depth):
            nxt = _channels(width, 32 * 2 ** (d + 1))
            layers.append(ResidualBlock(ch, nxt, use_batchnorm))
            layers.append(nn.MaxPool2d(2, ceil_mode=True))
            ch = nxt
        self.features = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(ch, n_classes)

    def forward(self, x):
        return self.classifier(self.dropout(self.flatten(self.gap(self.features(x)))))


# ---- Our three designs (plan, Baton 3) --------------------------------------

@_register("cnn_small")
def _build_cnn_small(in_channels, n_classes, **switches):
    """The baseline: 3 blocks of 32/64/128 filters, GAP, Linear."""
    switches.setdefault("depth", 3)   # an ablation may pass depth=2 instead
    return CustomCNN(in_channels, n_classes, **switches)


@_register("cnn_deep")
def _build_cnn_deep(in_channels, n_classes, **switches):
    """The same idea at 5 blocks (32..512): does depth help at 28x28?"""
    switches.setdefault("depth", 5)
    return CustomCNN(in_channels, n_classes, **switches)


@_register("cnn_residual")
def _build_cnn_residual(in_channels, n_classes, **switches):
    """Residual blocks written by hand, 1x1 shortcut on channel change."""
    switches.setdefault("depth", 3)
    return ResidualCNN(in_channels, n_classes, **switches)


# ---- Published architectures, random initialisation (weights=None) ----------
#
# LOW-RESOLUTION SURGERY (plan, Baton 3): these networks were designed for
# 224x224 images. On a 28x28 input their stock stem throws away most of the
# picture before the first real block. We rebuild the stem for small inputs.
# This is only CORRECT because we train from scratch: replacing the stem of a
# PRETRAINED network would feed every block below it features it has never
# seen, and the learned knowledge would be destroyed.

@_register("resnet18")
def _build_resnet18(in_channels, n_classes):
    # Stock stem at 28x28: conv 7x7 stride 2 (28 -> 14) + maxpool stride 2
    # (14 -> 7), so block 1 sees a 7x7 map. Our CIFAR-style stem: 3x3 conv,
    # stride 1, no maxpool, so block 1 sees the full 28x28 map.
    model = torchvision_models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1,
                            padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


@_register("mobilenet_v2")
def _build_mobilenet_v2(in_channels, n_classes):
    # Stock: first conv stride 2 (28 -> 14), aggressive downsampling collapses
    # the map early. Ours: stride 1, so the first block sees 28x28.
    model = torchvision_models.mobilenet_v2(weights=None)
    first = model.features[0][0]  # Conv2d(3, 32, kernel 3, stride 2)
    model.features[0][0] = nn.Conv2d(
        in_channels, first.out_channels,
        kernel_size=first.kernel_size, stride=1, padding=first.padding,
        bias=False,
    )
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)
    return model


@_register("efficientnet_b0")
def _build_efficientnet_b0(in_channels, n_classes):
    # Same problem and same fix as mobilenet_v2: first conv stride 1.
    model = torchvision_models.efficientnet_b0(weights=None)
    first = model.features[0][0]  # Conv2d(3, 32, kernel 3, stride 2)
    model.features[0][0] = nn.Conv2d(
        in_channels, first.out_channels,
        kernel_size=first.kernel_size, stride=1, padding=first.padding,
        bias=False,
    )
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)
    return model


# ---- The one entry point -----------------------------------------------------

def build_model(name, in_channels=1, n_classes=2, **switches):
    """Build any registered model by name, marked as trained-from-scratch.

    name: key of REGISTRY (case-insensitive).
    in_channels / n_classes: input channels and number of output classes
        (use the values from src.datasets.DATASETS for each dataset).
    **switches: only our own designs accept switches (use_batchnorm, depth,
        dropout, width); passing one to a published architecture is refused,
        so an ablation can never silently change the wrong model.
    """
    key = str(name).strip().lower()
    if key not in REGISTRY:
        raise ValueError(f"Unknown model: {name!r}. Known: {sorted(REGISTRY)}")
    builder = REGISTRY[key]
    if switches:
        # Refuse with a CLEAR message (audit fix D-08): only our own designs
        # take switches; published architectures are fixed structures.
        try:
            model = builder(in_channels=in_channels, n_classes=n_classes,
                            **switches)
        except TypeError as error:
            raise TypeError(
                f"{name!r} refused switches {sorted(switches)}: {error}. "
                f"Only our own designs (cnn_small, cnn_deep, cnn_residual) "
                f"take switches; published architectures are fixed."
            ) from error
    else:
        model = builder(in_channels=in_channels, n_classes=n_classes)
    # The contract from src/utils.py (assert_no_pretrained): mark the model
    # so training can prove it was built here, with no pretrained weights.
    model.built_by_build_model = True
    model.pretrained_weights = None
    return model


def count_parameters(model):
    """Number of trainable weights (for Appendix B of the plan)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def feature_map_after_stem(model, x):
    """Spatial size (h, w) after the model's opening (stem) layers.

    resnet18: conv -> bn -> relu -> maxpool (its whole stem).
    mobilenet_v2 / efficientnet_b0: features[0], the first ConvBNReLU block.
    """
    with torch.no_grad():
        if hasattr(model, "conv1"):            # resnet family: full stem
            out = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        elif hasattr(model, "features"):       # mobilenet / efficientnet
            out = model.features[0](x)
        else:
            raise ValueError("No known stem on this model")
    return tuple(out.shape[-2:])


def stem_report(size=28):
    """Measured table: feature-map size before vs after our stem surgery.

    Returns one row per published architecture. The 'stock' model is built
    straight from torchvision (structure only), the 'ours' model through
    build_model(). Both are measured with a real forward pass on a dummy
    image, so the numbers in our table are measurements, not guesses.
    Channels are 3 for this measurement only (they do not change spatial
    size, and the stock conv1 expects 3 channels).
    """
    x = torch.zeros(1, 3, size, size)
    rows = []
    specs = [
        ("resnet18", torchvision_models.resnet18),
        ("mobilenet_v2", torchvision_models.mobilenet_v2),
        ("efficientnet_b0", torchvision_models.efficientnet_b0),
    ]
    for name, stock_builder in specs:
        stock = stock_builder(weights=None)  # stock structure, for measuring
        ours = build_model(name, in_channels=3, n_classes=4)
        before = feature_map_after_stem(stock, x)
        after = feature_map_after_stem(ours, x)
        rows.append({
            "model": name,
            "stock_stem_output": f"{before[0]}x{before[1]}",
            "our_stem_output": f"{after[0]}x{after[1]}",
            "input_size": f"{size}x{size}",
        })
    return rows


# ---- Self-check ----------------------------------------------------------------

if __name__ == "__main__":
    from src.utils import assert_no_pretrained, set_seed

    # 1. Every model builds, forwards and passes the no-pretrained guard
    #    on every dataset shape in the registry (1 and 3 channels, 2-11 classes).
    from src.datasets import DATASETS

    set_seed(0)
    for ds_name, info in DATASETS.items():
        for name in REGISTRY:
            model = build_model(name, in_channels=info["channels"],
                                n_classes=info["classes"])
            assert_no_pretrained(model)
            batch = torch.zeros(2, info["channels"], 28, 28)
            with torch.no_grad():
                out = model(batch)
            assert out.shape == (2, info["classes"]), (name, ds_name, out.shape)
    print(f"build+forward OK on {len(DATASETS)} dataset shapes x {len(REGISTRY)} models")

    # 2. Same seed -> same initial weights (reproducible runs).
    set_seed(0)
    a = build_model("cnn_small", 1, 2).blocks[0].conv.weight
    set_seed(0)
    b = build_model("cnn_small", 1, 2).blocks[0].conv.weight
    assert torch.equal(a, b), "initialisation is not repeatable"

    # 3. The stem surgery numbers, measured (plan: 'Before: 7x7. After: 28x28.').
    for row in stem_report(28):
        print(f"stem {row['model']}: stock {row['stock_stem_output']} -> ours {row['our_stem_output']}")

    # 4. Parameter counts (for Appendix B).
    for name in sorted(REGISTRY):
        model = build_model(name, in_channels=1, n_classes=4)
        print(f"{name}: {count_parameters(model) / 1e6:.2f}M parameters")

    print("models self-check OK")

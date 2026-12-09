"""Tests for src/models.py (Part B, Baton 3).

Run from the Backend/ folder:
    python -m unittest discover -s tests -v
(or pytest -v, it works with both).
"""
import sys
import unittest
from pathlib import Path

import torch

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from src.utils import assert_no_pretrained, set_seed          # noqa: E402
from src.datasets import DATASETS                             # noqa: E402
from src.models import (REGISTRY, build_model, count_parameters,  # noqa: E402
                        stem_report, feature_map_after_stem)
from torchvision import models as torchvision_models          # noqa: E402


def build_all(in_channels, n_classes):
    """Build every registered model once, return name -> model."""
    return {name: build_model(name, in_channels=in_channels, n_classes=n_classes)
            for name in REGISTRY}


class TestRegistry(unittest.TestCase):
    def test_registry_has_the_six_planned_models(self):
        self.assertEqual(set(REGISTRY),
                         {"cnn_small", "cnn_deep", "cnn_residual",
                          "resnet18", "mobilenet_v2", "efficientnet_b0"})

    def test_unknown_model_raises_with_known_names(self):
        with self.assertRaises(ValueError) as ctx:
            build_model("vgg16", 1, 2)
        self.assertIn("cnn_small", str(ctx.exception))

    def test_name_is_case_insensitive(self):
        model = build_model("CNN_SMALL", 1, 2)
        assert_no_pretrained(model)

    def test_duplicate_registration_is_refused(self):
        from src.models import _register
        with self.assertRaises(ValueError):
            @_register("cnn_small")
            def _double(in_channels, n_classes):  # name already taken
                raise AssertionError("should be refused before running")


class TestFromScratchContract(unittest.TestCase):
    def test_every_model_passes_assert_no_pretrained(self):
        for name, model in build_all(1, 2).items():
            with self.subTest(model=name):
                assert_no_pretrained(model)   # raises if unmarked

    def test_build_model_sets_the_marking_attributes(self):
        model = build_model("cnn_small", 1, 2)
        self.assertIs(model.built_by_build_model, True)
        self.assertIsNone(model.pretrained_weights)

    def test_unmarked_torchvision_model_is_refused(self):
        # weights=None already, but NOT built through build_model(): the
        # guard must still refuse it (that is the whole point of the guard).
        stock = torchvision_models.resnet18(weights=None)
        with self.assertRaises(RuntimeError):
            assert_no_pretrained(stock)

    def test_no_checkpoint_downloads_when_building_published_models(self):
        # Building with weights=None must not fetch anything from the hub.
        # Read-only: a missing checkpoints folder counts as empty, so the
        # test creates no folders on the machine that runs it.
        import os
        hub_checkpoints = Path(torch.hub.get_dir()) / "checkpoints"

        def listing():
            return (set(os.listdir(hub_checkpoints))
                    if hub_checkpoints.is_dir() else set())

        before = listing()
        for name in ("resnet18", "mobilenet_v2", "efficientnet_b0"):
            build_model(name, 1, 2)
        after = listing()
        self.assertEqual(before, after, "a weight file was downloaded")


class TestForwardOnEveryDatasetShape(unittest.TestCase):
    def test_all_models_forward_on_all_8_dataset_shapes_at_28(self):
        # The plan's done-when line: all six models build and forward on
        # every dataset shape (1 and 3 channels, 2 to 11 classes).
        for ds_name, info in DATASETS.items():
            for name in REGISTRY:
                with self.subTest(dataset=ds_name, model=name):
                    model = build_model(name, in_channels=info["channels"],
                                        n_classes=info["classes"])
                    out = model(torch.zeros(2, info["channels"], 28, 28))
                    self.assertEqual(tuple(out.shape), (2, info["classes"]))

    def test_all_models_forward_on_all_8_shapes_at_64(self):
        # Lap 2 may repeat the grid at 64x64; our surgery must hold there.
        for ds_name, info in DATASETS.items():
            for name in REGISTRY:
                with self.subTest(dataset=ds_name, model=name):
                    model = build_model(name, in_channels=info["channels"],
                                        n_classes=info["classes"])
                    out = model(torch.zeros(2, info["channels"], 64, 64))
                    self.assertEqual(tuple(out.shape), (2, info["classes"]))

    def test_gradients_flow_through_every_model(self):
        # A forward that silently detaches the graph would break training.
        for name in REGISTRY:
            with self.subTest(model=name):
                model = build_model(name, 1, 4)
                out = model(torch.zeros(2, 1, 28, 28))
                out.sum().backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                self.assertTrue(len(grads) > 0)


class TestOurDesignsMatchThePlan(unittest.TestCase):
    def test_cnn_small_is_3_blocks_32_64_128_gap_linear(self):
        model = build_model("cnn_small", 1, 2)
        convs = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
        self.assertEqual([c.out_channels for c in convs], [32, 64, 128])
        self.assertIsInstance(model.classifier, torch.nn.Linear)
        self.assertEqual(model.classifier.in_features, 128)

    def test_cnn_deep_is_5_blocks(self):
        model = build_model("cnn_deep", 1, 2)
        convs = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
        self.assertEqual([c.out_channels for c in convs],
                         [32, 64, 128, 256, 512])

    def test_switch_use_batchnorm_off_removes_batchnorm(self):
        model = build_model("cnn_small", 1, 2, use_batchnorm=False)
        self.assertFalse(any(isinstance(m, torch.nn.BatchNorm2d)
                             for m in model.modules()))
        # baseline keeps BatchNorm
        base = build_model("cnn_small", 1, 2)
        self.assertTrue(any(isinstance(m, torch.nn.BatchNorm2d)
                            for m in base.modules()))

    def test_switch_depth_changes_block_count(self):
        model = build_model("cnn_small", 1, 2, depth=2)
        self.assertEqual(len(model.blocks), 2)

    def test_switch_dropout_adds_dropout(self):
        model = build_model("cnn_small", 1, 2, dropout=0.3)
        dropouts = [m for m in model.modules()
                    if isinstance(m, torch.nn.Dropout)]
        self.assertTrue(dropouts and dropouts[0].p == 0.3)

    def test_switch_width_scales_filters(self):
        model = build_model("cnn_small", 1, 2, width=0.5)
        first_conv = model.blocks[0].conv
        self.assertEqual(first_conv.out_channels, 16)

    def test_switches_cannot_touch_published_architectures(self):
        # A typo in the ablation config must fail loudly, not silently train
        # the wrong model. The error must SAY what went wrong (audit D-08):
        # which switches were refused and who accepts switches.
        for name in ("resnet18", "mobilenet_v2", "efficientnet_b0"):
            with self.subTest(model=name):
                with self.assertRaises(TypeError) as ctx:
                    build_model(name, 1, 2, dropout=0.3)
                message = str(ctx.exception)
                self.assertIn("refused switches", message)
                self.assertIn("dropout", message)
                self.assertIn("cnn_small", message)

    def test_same_seed_gives_same_initialisation(self):
        set_seed(0)
        a = build_model("cnn_small", 1, 2).blocks[0].conv.weight
        set_seed(0)
        b = build_model("cnn_small", 1, 2).blocks[0].conv.weight
        self.assertTrue(torch.equal(a, b))

    def test_parameter_counts_ordering(self):
        # Appendix B story: our baseline is tiny next to the published nets.
        counts = {n: count_parameters(build_model(n, 1, 4)) for n in REGISTRY}
        self.assertLess(counts["cnn_small"], 0.2e6)
        self.assertLess(counts["cnn_small"], counts["resnet18"])
        self.assertGreater(counts["resnet18"], 10e6)


class TestHandWrittenResidual(unittest.TestCase):
    def test_shortcut_is_1x1_conv_on_channel_change(self):
        from src.models import ResidualBlock
        block = ResidualBlock(16, 32)
        self.assertIsInstance(block.shortcut, torch.nn.Conv2d)
        self.assertEqual(block.shortcut.kernel_size, (1, 1))

    def test_shortcut_is_identity_when_channels_match(self):
        from src.models import ResidualBlock
        self.assertIsInstance(ResidualBlock(32, 32).shortcut, torch.nn.Identity)

    def test_residual_add_is_real_when_convs_are_zeroed(self):
        # With BatchNorm off and both convs zeroed, the block output is
        # ReLU(shortcut(x)); with matching channels that is ReLU(x). If the
        # skip connection were missing, this test would fail.
        from src.models import ResidualBlock
        block = ResidualBlock(4, 4, use_batchnorm=False)
        with torch.no_grad():
            for conv in (block.conv1, block.conv2):
                conv.weight.zero_()
                conv.bias.zero_()
        x = torch.randn(2, 4, 8, 8)
        expected = torch.relu(x)
        self.assertTrue(torch.allclose(block(x), expected))

    def test_residual_cnn_forwards_and_passes_guard(self):
        model = build_model("cnn_residual", 1, 2)
        out = model(torch.zeros(2, 1, 28, 28))
        self.assertEqual(tuple(out.shape), (2, 2))
        assert_no_pretrained(model)


class TestLowResolutionSurgery(unittest.TestCase):
    def test_resnet18_stem_is_3x3_stride1_no_maxpool(self):
        model = build_model("resnet18", 1, 2)
        self.assertEqual(model.conv1.kernel_size, (3, 3))
        self.assertEqual(model.conv1.stride, (1, 1))
        self.assertEqual(model.conv1.in_channels, 1)
        self.assertIsInstance(model.maxpool, torch.nn.Identity)

    def test_mobilenet_v2_first_conv_stride_1(self):
        model = build_model("mobilenet_v2", 1, 2)
        self.assertEqual(model.features[0][0].stride, (1, 1))
        self.assertEqual(model.features[0][0].in_channels, 1)
        self.assertEqual(model.classifier[1].out_features, 2)

    def test_efficientnet_b0_first_conv_stride_1(self):
        model = build_model("efficientnet_b0", 3, 7)
        self.assertEqual(model.features[0][0].stride, (1, 1))
        self.assertEqual(model.features[0][0].in_channels, 3)
        self.assertEqual(model.classifier[1].out_features, 7)

    def test_stem_report_matches_the_plan_numbers_at_28(self):
        rows = {row["model"]: row for row in stem_report(size=28)}
        self.assertEqual(rows["resnet18"]["stock_stem_output"], "7x7")
        self.assertEqual(rows["resnet18"]["our_stem_output"], "28x28")
        self.assertEqual(rows["mobilenet_v2"]["stock_stem_output"], "14x14")
        self.assertEqual(rows["mobilenet_v2"]["our_stem_output"], "28x28")
        self.assertEqual(rows["efficientnet_b0"]["stock_stem_output"], "14x14")
        self.assertEqual(rows["efficientnet_b0"]["our_stem_output"], "28x28")

    def test_stem_report_measured_at_64_too(self):
        rows = {row["model"]: row for row in stem_report(size=64)}
        self.assertEqual(rows["resnet18"]["stock_stem_output"], "16x16")
        self.assertEqual(rows["resnet18"]["our_stem_output"], "64x64")

    def test_feature_map_helper_on_our_model(self):
        model = build_model("resnet18", 1, 2)
        size = feature_map_after_stem(model, torch.zeros(1, 1, 28, 28))
        self.assertEqual(size, (28, 28))


if __name__ == "__main__":
    unittest.main()

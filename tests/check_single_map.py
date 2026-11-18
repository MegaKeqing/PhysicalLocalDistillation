"""Optical-dynamics PNN 小样本检查：物理导数、SS-DFA、蒸馏语义及入口可重复性。"""
import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from pld.models import build_model
from pld.single_map_trainers import SingleMapPLDTrainer, SingleMapSSDFATrainer, NominalCos
from pld.losses import linear_cka
from pld.utils import PROJECT_ROOT, seed_everything, state_sha256, validate_config

DEVICE = torch.device("cpu")


def config(name="pld_homo", epochs=2):
    """缩小公开配置的空间、层宽及预算，保留任务定义和真实入口。"""
    cfg = json.loads((PROJECT_ROOT / f"configs/single_map_cifar10_{name}.json").read_text())
    cfg.update(device=str(DEVICE), threads=2)
    cfg["data"].update(size=4, batch_size=4, num_workers=0, pin_memory=False, valid_size=4)
    cfg["model"].update(size=4, hidden_dims=[9, 7], iterations=3)
    cfg["training"]["epochs"] = epochs
    if cfg["task"] == "single-map-pld" and name != "pld_homo":
        cfg["pld"]["mapping"] = [0, 2, 3]
    return cfg


def loaders():
    """生成带尾批的独立合成划分，不访问任何真实数据。"""
    rng = torch.Generator().manual_seed(83501)
    result = {}
    for key, count in (("train", 9), ("train_eval", 9), ("valid", 5), ("test", 5)):
        # 训练和训练集评估共享同一批图像。
        if key == "train_eval":
            dataset = result["train"].dataset
        else:
            dataset = TensorDataset(torch.rand(count, 1, 4, 4, generator=rng), torch.arange(count) % 10)
        result[key] = DataLoader(dataset, batch_size=4, shuffle=key == "train",
                                 generator=torch.Generator().manual_seed(83502))
    return result


def make_teacher(cfg, homogeneous):
    """构造同构理想教师或小型 CNN 教师。"""
    if homogeneous:
        return build_model(dict(cfg["model"], sigma_gain=0., sigma_bias=0., init_seed=83701))
    return build_model(dict(type="cnn", channels=[4], num_classes=10, init_seed=83702, dropout=0.))


class SingleMapChecks(unittest.TestCase):
    """覆盖公式、冻结、缓存选模、参数限制及五轮重复性。"""

    def setUp(self):
        """每项检查重置随机状态，不依赖测试顺序。"""
        seed_everything(83503, 2)

    def test_true_physics_gradient_and_fixed_mismatch(self):
        """T=1/3 的真实梯度等于全部迭代链式导数，固定失配可随权重往返保存。"""
        for iterations in (1, 3):
            cfg = config("bp")
            cfg["model"].update(iterations=iterations, physical_bias=.17, hidden_dims=[9, 7, 5])
            model = build_model(cfg["model"]).to(DEVICE)
            layer = model.blocks[0].physical
            x = torch.randn(4, 9, device=DEVICE, requires_grad=True)
            expected, derivative = x.detach(), torch.ones_like(x)
            a = layer.gain + layer.gain_offset
            b = layer.physical_bias + layer.bias_offset
            for _ in range(iterations):
                derivative = derivative * a * torch.cos(a * expected + b)
                expected = torch.sin(a * expected + b)
            out = layer(x)
            torch.testing.assert_close(out, expected)
            out.sum().backward()
            torch.testing.assert_close(x.grad, derivative)
            before = {k: v.clone() for k, v in model.named_buffers()}
            restored = build_model(dict(cfg["model"], hardware_seed=83801)).to(DEVICE)
            restored.load_state_dict(model.state_dict())
            self.assertEqual(state_sha256(model.state_dict()), state_sha256(restored.state_dict()))
            model(torch.rand(3, 1, 4, 4, device=DEVICE)).sum().backward()
            for k, v in model.named_buffers():
                torch.testing.assert_close(v, before[k], rtol=0, atol=0)
            other = build_model(dict(cfg["model"], sigma_gain=0., sigma_bias=0.)).to(DEVICE)
            for (_, p), (_, q) in zip(model.named_parameters(), other.named_parameters()):
                torch.testing.assert_close(p, q, rtol=0, atol=0)

    def test_ss_dfa_first_input_formula_any_T(self):
        """T=1/3 的反馈仅乘第一次输入处 cos(gain*z)，无真实失配或后续导数。"""
        for iterations in (1, 3):
            cfg = config("ss_dfa")
            cfg["model"].update(iterations=iterations, physical_bias=.23, bias=iterations == 1,
                                hidden_dims=[9, 7, 5])
            model = build_model(cfg["model"]).to(DEVICE)
            trainer = SingleMapSSDFATrainer(model, cfg["training"], DEVICE, cfg["feedback_seed"])
            images, labels = next(iter(loaders()["train"]))
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            with torch.no_grad():
                logits, inputs, before, final = model.forward_states(images)
                error = (logits.softmax(-1) - F.one_hot(labels, 10)) / len(labels)
                expected = [(error @ b) * torch.cos(model.gain * z) for b, z in zip(trainer.feedback, before)]
            with patch.object(trainer.optimizer, "step"):
                trainer.train_batch(images, labels)
            for block, x, delta in zip(model.blocks[:-1], inputs, expected):
                torch.testing.assert_close(block.linear.weight.grad, delta.T @ x)
                if block.linear.bias is not None:
                    torch.testing.assert_close(block.linear.bias.grad, delta.sum(0))
            torch.testing.assert_close(model.blocks[-1].weight.grad, error.T @ final)
            self.assertEqual(len(trainer.checkpoint_state()["feedback_matrices"]), 3)

    def test_nominal_cos_and_scale_stable_cka(self):
        """名义局部梯度与指定公式一致，稳定 CKA 在微小特征及退化输入下可导。"""
        x = torch.randn(5, 7, device=DEVICE, requires_grad=True)
        measured = torch.randn_like(x)
        out = NominalCos.apply(x, measured, 1.4)
        torch.testing.assert_close(out, measured, rtol=0, atol=0)
        out.sum().backward()
        torch.testing.assert_close(x.grad, torch.cos(1.4 * x))
        y = torch.randn(5, 3, device=DEVICE)
        torch.testing.assert_close(linear_cka(x, y, scale_stable=True),
                                   linear_cka(x * 1e-10, y * 1e-8, scale_stable=True))
        zero = torch.zeros(5, 7, device=DEVICE, requires_grad=True)
        linear_cka(zero, y, scale_stable=True).backward()
        self.assertTrue(torch.isfinite(zero.grad).all())

    def test_stage_semantics_restore_and_teacher_freeze(self):
        """激活前/后目标正确，教师与非当前块冻结，缓存等于最优学生完整前向。"""
        for name, position in (("pld_homo", "pre"), ("pld_homo", "post"), ("pld_hetero", "post"), ("teacher", "post")):
            cfg = config(name)
            cfg["pld"].update(supervision=position,
                              physical_backward="none" if position == "pre" else "true" if name == "teacher" else "nominal_cos")
            teacher = make_teacher(cfg, name == "pld_homo").to(DEVICE)
            trainer = SingleMapPLDTrainer(build_model(cfg["model"]), teacher, cfg["training"], cfg["pld"], 4, DEVICE)
            data = loaders()
            images = data["valid"].dataset.tensors[0].to(DEVICE)
            if name == "pld_homo":
                actual = trainer.teacher_features(images)
                expected = teacher.features(images, position)
                for a, b in zip(actual, expected):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
            original = trainer.stage_epoch
            def checked_epoch(stage, loader, optimizer=None):
                """逐轮核对所有非当前数字层均不发生更新。"""
                before = [state_sha256(b.state_dict()) for b in trainer.model.blocks]
                result = original(stage, loader, optimizer)
                after = [state_sha256(b.state_dict()) for b in trainer.model.blocks]
                self.assertTrue(all(a == b for i, (a, b) in enumerate(zip(before, after)) if i != stage))
                return result
            with tempfile.TemporaryDirectory() as directory, patch.object(trainer, "stage_epoch", checked_epoch):
                result = trainer.fit(data, cfg, directory)
                self.assertEqual(result["test_evaluations"], 1)
                self.assertEqual(state_sha256(teacher.state_dict()), trainer.teacher_hash)
                self.assertTrue(all(p.grad is None for p in teacher.parameters()))
                for stage, block in enumerate(trainer.model.blocks):
                    saved = torch.load(Path(directory) / f"block_{stage}_best.pt", weights_only=True)
                    self.assertEqual(state_sha256(saved["block"]), state_sha256(block.state_dict()))
                final = torch.load(Path(directory) / "cache/block_1_test_features.pt", weights_only=True)["features"]
                with torch.no_grad():
                    expected = trainer.transform(lambda x: trainer.model.features(x)[-2], data["test"].dataset.tensors[0])
                torch.testing.assert_close(final, expected, rtol=0, atol=0)
                local = result["physical_measurements"]["local_training_validation"]
                if position == "pre":
                    self.assertEqual(local, {})
                else:
                    self.assertEqual(local["block_0/train"], 9 * 3 * cfg["training"]["epochs"])
                self.assertEqual(result["physical_measurements"]["cache_advancement"]["block_1/test"], 5 * 3)

    def test_main_all_tasks_and_five_epoch_repeatability(self):
        """真实入口以合成数据执行五种配置，各独立重复五轮且损失和最优权重相同。"""
        import main as entry
        for name in ("teacher", "bp", "ss_dfa", "pld_homo", "pld_hetero"):
            histories, hashes = [], []
            for repeat in range(2):
                cfg = config(name, epochs=5)
                with tempfile.TemporaryDirectory() as directory:
                    folder = Path(directory)
                    cfg["output_dir"] = str(folder / "run")
                    if cfg["task"] == "single-map-pld":
                        teacher = make_teacher(cfg, name == "pld_homo")
                        teacher_config = dict(cfg["model"], sigma_gain=0., sigma_bias=0., init_seed=83701) if name == "pld_homo" else dict(type="cnn", channels=[4], num_classes=10, init_seed=83702, dropout=0.)
                        torch.save(dict(format_version=1, model=teacher.state_dict(),
                                        config=dict(model=teacher_config, data=cfg["data"])), folder / "teacher.pt")
                        cfg["pld"]["teacher_checkpoint"] = str(folder / "teacher.pt")
                    path = folder / "config.json"
                    path.write_text(json.dumps(cfg))
                    with patch("sys.argv", ["main.py", "--config", str(path)]), patch.object(entry, "build_loaders", side_effect=lambda c: loaders()):
                        entry.main()
                    run = folder / "run"
                    with (run / "history.csv").open() as handle:
                        histories.append([{k: v for k, v in row.items() if k != "seconds"} for row in csv.DictReader(handle)])
                    best = torch.load(run / "best.pt", weights_only=False)
                    hashes.append(state_sha256(best["model"]))
                    self.assertEqual(json.loads((run / "result.json").read_text())["test_evaluations"], 1)
                    if name == "ss_dfa":
                        self.assertEqual(len(best["feedback_matrices"]), 2)
            self.assertEqual(histories[0], histories[1], name)
            self.assertEqual(hashes[0], hashes[1], name)

    def test_invalid_settings(self):
        """拒绝失配教师、非法 T、错误监督位置及混入其他任务的反馈字段。"""
        for value in (0, -1, True, 1.5):
            cfg = config("bp")
            with self.assertRaises(ValueError):
                build_model(dict(cfg["model"], iterations=value))
        cfg = config()
        with self.assertRaises(ValueError):
            SingleMapPLDTrainer(build_model(cfg["model"]), build_model(cfg["model"]),
                                cfg["training"], cfg["pld"], 4, DEVICE)
        cfg["pld"]["physical_backward"] = "true"
        with self.assertRaises(ValueError):
            validate_config(cfg)
        cfg = config("bp")
        cfg["feedback_seed"] = 1
        with self.assertRaises(ValueError):
            validate_config(cfg)


def main():
    """选择 CPU 或 GPU 运行纯合成样本检查。"""
    global DEVICE
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    DEVICE = torch.device(parser.parse_args().device)
    unittest.main(argv=["check_single_map"], verbosity=2)


if __name__ == "__main__":
    main()

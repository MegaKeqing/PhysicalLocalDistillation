"""Optical-dynamics PNN 的 SS-DFA 与逐层 PLD；BP 复用通用 BPTrainer。"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from .models import CNN
from .single_map import SingleMap
from .losses import FeatureLoss
from .staged import PLDSequenceTrainer, CachedDistillation
from .trainers import BPTrainer
from .utils import state_sha256, write_json


class NominalCos(torch.autograd.Function):
    """测量值用于前向，名义初始点余弦用于局部反馈。"""

    @staticmethod
    def forward(ctx, value, measured, gain):
        """只保存第一次映射输入和名义增益，不保存实际硬件或迭代轨迹。"""
        ctx.save_for_backward(value)
        ctx.gain = gain
        return measured.clone()

    @staticmethod
    def backward(ctx, gradient):
        """不乘增益，不读取失配，不展开后续 T 次传播的导数。"""
        value, = ctx.saved_tensors
        return gradient * torch.cos(ctx.gain * value), None, None


class SingleMapSSDFATrainer(BPTrainer):
    """输出误差通过独立固定反馈矩阵直接反馈到每个隐藏数字层。"""

    def __init__(self, model, training, device, feedback_seed):
        """创建独立反馈流；反馈矩阵随最佳检查点保存。"""
        if not isinstance(model, SingleMap):
            raise ValueError("SS-DFA requires a Optical-dynamics PNN model")
        super().__init__(model, training, device)
        generator = torch.Generator().manual_seed(feedback_seed)
        self.feedback_seed = feedback_seed
        self.feedback = [
            torch.empty(model.blocks[-1].out_features, block.linear.out_features).uniform_(
                -1 / math.sqrt(block.linear.out_features), 1 / math.sqrt(block.linear.out_features),
                generator=generator).to(device)
            for block in model.blocks[:-1]]

    def checkpoint_state(self):
        """保存固定反馈矩阵与种子，避免仅凭模型状态丢失训练规则。"""
        return {"feedback_matrices": [b.detach().cpu() for b in self.feedback],
                "feedback_seed": self.feedback_seed}

    def train_batch(self, images, labels):
        """任意 T 均使用第一次输入处 cos(gain*z)，分类头使用真实交叉熵梯度。"""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            logits, inputs, before, final = self.model.forward_states(images)
        logits.requires_grad_(True)
        loss = F.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite SS-DFA loss")
        error, = torch.autograd.grad(loss, logits)
        with torch.no_grad():
            head = self.model.blocks[-1]
            head.weight.grad = error.T @ final
            if head.bias is not None:
                head.bias.grad = error.sum(0)
            for block, x, z, feedback in zip(self.model.blocks[:-1], inputs, before, self.feedback):
                delta = (error @ feedback) * torch.cos(block.physical.gain * z)
                block.linear.weight.grad = delta.T @ x
                if block.linear.bias is not None:
                    block.linear.bias.grad = delta.sum(0)
        self.optimizer.step()
        return [loss.item()]


class SingleMapPLDTrainer(PLDSequenceTrainer):
    """逐层冻结数字层；缓存前层输出，激活后监督每批重新计算当前物理层。"""

    def __init__(self, model, teacher, training, options, size, device):
        """构造同构 MSE 或 CNN CKA 目标，并明确物理层反向规则。"""
        if not isinstance(model, SingleMap) or not isinstance(teacher, (SingleMap, CNN)):
            raise ValueError("Optical-dynamics PNN PLD requires a Optical-dynamics PNN student and Optical-dynamics PNN/CNN teacher")
        self.model, self.teacher = model.to(device), teacher.to(device)
        self.teacher.requires_grad_(False).eval()
        self.device, self.training, self.hidden = device, training, len(model.blocks) - 1
        self.mapping = options["mapping"]
        self.position = options["supervision"]
        self.backward_rule = options["physical_backward"]
        if self.position not in {"pre", "post"}:
            raise ValueError("supervision must be pre or post")
        if self.backward_rule not in {"none", "true", "nominal_cos"}:
            raise ValueError("physical_backward must be none, true or nominal_cos")
        if (self.position == "pre") != (self.backward_rule == "none"):
            raise ValueError("pre supervision requires none; post requires true or nominal_cos")
        if len(self.mapping) != self.hidden + 1 or len(options["losses"]) != self.hidden + 1:
            raise ValueError("One mapping and loss are required per student block")
        if any(type(i) is not int or not 0 <= i < len(teacher.blocks) for i in self.mapping):
            raise ValueError("Teacher block index out of range")
        if self.mapping[-1] != len(teacher.blocks) - 1 or options["losses"][-1]["type"] != "kl_ce":
            raise ValueError("The classifier must use KL+CE and target teacher logits")
        homogeneous = isinstance(teacher, SingleMap)
        if homogeneous:
            signature = ("size", "hidden_dims", "input_center", "gain", "physical_bias", "iterations", "bias")
            if any(getattr(model, k) != getattr(teacher, k) for k in signature):
                raise ValueError("Homogeneous teacher and student must have matching nominal architecture")
            if teacher.sigma_gain or teacher.sigma_bias:
                raise ValueError("Homogeneous teacher must have zero mismatch")
            if self.mapping != list(range(self.hidden + 1)):
                raise ValueError("Homogeneous mapping must be identity")
        expected = "mse" if homogeneous else "cka"
        if any(loss["type"] != expected for loss in options["losses"][:-1]):
            raise ValueError(f"Hidden losses must be {expected}")
        with torch.no_grad():
            targets = self.teacher_features(torch.zeros(2, 1, size, size, device=device))
        shapes = [(n,) for n in model.hidden_dims] + [(model.blocks[-1].out_features,)]
        self.losses = nn.ModuleList([
            FeatureLoss(spec, shape, tuple(targets[index].shape[1:]))
            for spec, shape, index in zip(options["losses"], shapes, self.mapping)]).to(device)
        self.teacher_hash = state_sha256(teacher.state_dict())
        self.cache_records, self.measurements = {}, {}
        self.local_measurements = {}

    def teacher_features(self, images):
        """同构目标来自教师自己的完整前向；CNN 使用所映射块的输出。"""
        if isinstance(self.teacher, SingleMap):
            return self.teacher.features(images, position=self.position)
        return self.teacher.features(images)

    def hidden_inputs(self, stage, inputs, data):
        """当前阶段直接使用上一冻结阶段的缓存，不预先固定当前物理输出。"""
        return inputs

    def stage_epoch(self, stage, loader, optimizer=None):
        """区分训练和验证的当前层物理调用计数，复用通用阶段循环。"""
        self.current_split = "train" if optimizer is not None else "valid"
        return CachedDistillation.stage_epoch(self, stage, loader, optimizer)

    def stage_output(self, stage, inputs):
        """物理前目标不经过物理层；物理后目标采用真实或名义余弦反向。"""
        if stage == self.hidden:
            return self.model.blocks[-1](inputs)
        block = self.model.blocks[stage]
        before = block.digital(inputs)
        if self.position == "pre":
            return before
        key = f"block_{stage}/{self.current_split}"
        self.local_measurements[key] = self.local_measurements.get(key, 0) + len(inputs) * block.physical.iterations
        if self.backward_rule == "true":
            return block.physical(before)
        with torch.no_grad():
            measured = block.physical(before)
        return NominalCos.apply(before, measured, block.physical.gain)

    def finish_hidden(self, stage, inputs, previous):
        """恢复本阶段最优权重后推进三种划分，测试特征只采集一次且不参与选模。"""
        block = self.model.blocks[stage]
        outputs = {split: self.transform(block, values) for split, values in inputs.items()}
        for split, values in outputs.items():
            self.measurements[f"block_{stage}/{split}"] = len(values) * block.physical.iterations
            self.record_cache(f"block_{stage}_{split}_features", features=values)
        return outputs

    def fit(self, loaders, config, output):
        """复用阶段循环并保存以样本乘物理迭代计数的测量记录。"""
        result = super().fit(loaders, config, output)
        result["physical_measurements"] = {
            "unit": "sample_iterations", "cache_advancement": result.pop("optical_measurements"),
            "local_training_validation": self.local_measurements}
        result["supervision"] = self.position
        result["physical_backward"] = self.backward_rule
        write_json(self.output / "result.json", result)
        write_json(self.output / "status.json", result)
        return result

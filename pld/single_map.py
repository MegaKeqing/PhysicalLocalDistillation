"""数字线性层与逐节点正弦物理映射组成的 Optical-dynamics PNN 网络。"""
import math
import torch
from torch import nn


class SingleMapPhysics(nn.Module):
    """固定增益和偏置失配；每次传播复用同一节点的实际参数。"""

    def __init__(self, width, gain, physical_bias, iterations, sigma_gain, sigma_bias, generator):
        """生成逐节点固定偏差并注册为 buffer，不将硬件参数交给优化器。"""
        super().__init__()
        self.gain, self.physical_bias, self.iterations = gain, physical_bias, iterations
        self.register_buffer("gain_offset", sigma_gain * torch.randn(width, generator=generator))
        self.register_buffer("bias_offset", sigma_bias * torch.randn(width, generator=generator))

    def forward(self, value):
        """连续执行 T 次真实失配映射，自动微分保留全部迭代导数。"""
        for _ in range(self.iterations):
            value = torch.sin((self.gain + self.gain_offset) * value
                              + self.physical_bias + self.bias_offset)
        return value


class SingleMapBlock(nn.Module):
    """可训练数字线性层后接固定物理映射。"""

    def __init__(self, incoming, outgoing, physical, bias, input_center=None):
        """只有首块进行图像展平和中心化，其余块直接接收有符号特征。"""
        super().__init__()
        self.linear = nn.Linear(incoming, outgoing, bias=bias)
        self.physical, self.input_center = physical, input_center

    def prepare(self, value):
        """首块按配置中心化一次，检查输入维度。"""
        if self.input_center is not None:
            value = value.flatten(1) - self.input_center
        if value.ndim != 2 or value.shape[1] != self.linear.in_features:
            raise ValueError("Optical-dynamics PNN input shape does not match the digital layer")
        return value

    def digital(self, value):
        """输出物理激活前的数字特征。"""
        return self.linear(self.prepare(value))

    def forward(self, value):
        """计算数字变换及 T 次物理传播。"""
        return self.physical(self.digital(value))


class SingleMap(nn.Module):
    """支持任意隐藏层宽度列表，末端使用独立线性分类头。"""

    def __init__(self, size=32, hidden_dims=(1024, 1024), num_classes=10,
                 gain=1.4, physical_bias=0.0, iterations=1, bias=True,
                 input_center=0.5, sigma_gain=0.0, sigma_bias=0.0, hardware_seed=81801):
        """校验物理参数，使用独立硬件随机流，保持数字初始化不受失配幅度影响。"""
        super().__init__()
        if type(size) is not int or size < 1 or type(num_classes) is not int or num_classes < 2:
            raise ValueError("size and num_classes must be positive integers")
        if not hidden_dims or any(type(n) is not int or n < 1 for n in hidden_dims):
            raise ValueError("hidden_dims must contain positive integers")
        if type(iterations) is not int or iterations < 1:
            raise ValueError("iterations must be a positive integer")
        if not all(math.isfinite(v) for v in (gain, physical_bias, input_center, sigma_gain, sigma_bias)):
            raise ValueError("Physical parameters must be finite")
        if gain <= 0 or min(sigma_gain, sigma_bias) < 0 or type(bias) is not bool:
            raise ValueError("gain must be positive; mismatch scales nonnegative; bias boolean")
        if type(hardware_seed) is not int or not 0 <= hardware_seed < 2**32:
            raise ValueError("hardware_seed must be an integer in [0, 2**32)")
        self.size, self.hidden_dims, self.input_center = size, tuple(hidden_dims), input_center
        self.gain, self.physical_bias, self.iterations = gain, physical_bias, iterations
        self.sigma_gain, self.sigma_bias, self.bias = sigma_gain, sigma_bias, bias
        # 输出层先初始化；硬件随机数不消耗数字权重的初始化流。
        head = nn.Linear(hidden_dims[-1], num_classes, bias=bias)
        generator = torch.Generator().manual_seed(hardware_seed)
        blocks, incoming = [], size * size
        for index, width in enumerate(hidden_dims):
            physics = SingleMapPhysics(width, gain, physical_bias, iterations,
                                       sigma_gain, sigma_bias, generator)
            blocks.append(SingleMapBlock(incoming, width, physics, bias,
                                         input_center if index == 0 else None))
            incoming = width
        self.blocks = nn.ModuleList([*blocks, head])

    def features(self, value, position="post"):
        """提供各隐藏层激活前或 T 次传播后的特征，末项始终为完整教师 logits。"""
        if position not in {"pre", "post"}:
            raise ValueError("position must be pre or post")
        outputs = []
        for block in self.blocks[:-1]:
            before = block.digital(value)
            value = block.physical(before)
            outputs.append(before if position == "pre" else value)
        return [*outputs, self.blocks[-1](value)]

    def forward_states(self, value):
        """返回 SS-DFA 所需的数字输入及第一次物理传播的输入。"""
        inputs, preactivations = [], []
        for block in self.blocks[:-1]:
            value = block.prepare(value)
            inputs.append(value)
            before = block.linear(value)
            preactivations.append(before)
            value = block.physical(before)
        return self.blocks[-1](value), inputs, preactivations, value

    def forward(self, value):
        """执行真实硬件完整前向，保留 BP 计算图。"""
        return self.forward_states(value)[0]

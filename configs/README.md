# 配置说明

main.py 使用 JSON 配置。先用 `<dataset>_teacher.json` 训练 CNN 教师，
再用同数据集的 _pld.json 或 _mlp_pld.json 蒸馏；_bp.json 不需要教师。
CIFAR-10/Fashion-MNIST 也可使用 README 中的已训练教师附件，放入配置指定的路径后直接蒸馏。
dataset 可取 cifar10、fmnist、mnist。修改配置后属于新的运行条件，应使用新的输出目录。

## 通用字段

| 字段 | 类型、含义 |
|---|---|
| task | teacher、bp、pld、pld-seq、ti-pld、single-map-pld 或 ss-dfa；前两者使用全网络交叉熵 BP |
| seed | 全局整数种子，范围 [0, 2^32) |
| device | cpu 或 cuda:0 等 PyTorch 设备名 |
| threads | PyTorch CPU 线程数，默认 4 |
| output_dir | 本次输出目录；必须不存在 |
| data、model、training | 下表中的配置对象 |
| pld | 仅蒸馏时需要 |
| feedback_seed | 仅 ss-dfa 使用，独立反馈矩阵种子，不可等于 model.init_seed |

相对路径以项目根目录为基准，绝对路径保持其位置。--output 覆盖本次输出位置，
不改变保存的原始 JSON 或其他配置中的教师路径。--check-epochs N 限制本次检查轮数，
仅适用于 teacher、bp、pld、ss-dfa；不修改 JSON，不评估测试集，N 必须在 1 到 training.epochs 之间。

## data

| 字段 | 类型、默认值及含义 |
|---|---|
| dataset | cifar10、fmnist、mnist |
| root | 数据目录；示例 ../dataset，三个数据集可共用 |
| size | 输入方形边长；示例 32，Scattering PNN/MLP 必须与 model.size 一致 |
| batch_size | 同时用于训练、训练集评估、验证和测试的批大小 |
| valid_size | 官方训练集末尾用于验证的样本数；示例 10000，不随机划分 |
| train_size | 可选，只取训练划分前 N 个样本；省略或 null 使用整个训练划分，不能用于声称完整样本实验 |
| download | 是否允许 torchvision 下载，默认 false；推荐先运行 prepare_data.py |
| num_workers | DataLoader 工作进程数；排查平台问题可设 0，但应记录变化 |
| pin_memory | 是否使用锁页内存 |
| augmentation | 按数组顺序应用增强；[] 为无增强，可选 horizontal_flip、vertical_flip、crop |
| shuffle_seed | 数据流种子；四个加载器分别使用此值 + 0、1、2、3 |

水平和垂直翻转概率各为 0.5；crop 的 padding=max(1, size//8)，输出仍为 size×size。
仅训练加载器打乱数据，所有加载器 drop_last=false。不要用验证/测试样本训练。

## model

所有模型必需 type 与 init_seed；type 为 dpnn、cnn、mlp 或 single_map。
初始化使用独立 CPU 随机上下文，不推进训练随机流。所有示例 num_classes=10。

| 模型 | 字段与默认值 |
|---|---|
| Scattering PNN、CNN、MLP | num_classes=10；dropout：Scattering PNN/MLP 默认 0，CNN 默认 0.2 |
| dpnn | size=32，num_blocks=2，tm_seed=31001，encoding_alpha=1.0，layer_norm_eps=1e-5，bias=true |
| cnn | channels=[32,64,128,256]，sigmoid=true |
| mlp | size=32，hidden_dims=[1024,1024] |

Scattering PNN 的 tm_seed 控制固定复高斯介质，所有光学块共享同一介质；
init_seed 控制可训练参数。每个光学块执行逐样本归一化、exp(jπαx)、散射、
强度探测、LayerNorm、Linear、绝对值和 Dropout，末端为 Flatten、LayerNorm、Linear 分类头。
Scattering PNN 输入必须有限、非负且形状为 [batch,1,size,size]。

CNN 每个卷积块是 Conv-BN-ReLU、Conv-BN-Sigmoid、MaxPool；
sigmoid=false 时第二个激活改为 ReLU。它是定制网络，不是 torchvision 标准 VGG16。
默认四个卷积块后有自适应池化、隐藏分类块、输出分类块，共七块。
32×32 输入适配默认四次池化；增加块数需保证空间尺寸能继续池化。
CNN 不接收 size 字段，空间尺寸由 data.size 决定。

MLP 每个隐藏块使用 LayerNorm、Linear、ReLU、Dropout，最后为 Linear 分类头。
改变模型块数或宽度时应重新设置蒸馏映射和损失形状。

## training

| 字段 | 含义 |
|---|---|
| epochs | 最大轮数，正整数 |
| learning_rate | AdamW 学习率 |
| weight_decay | AdamW 权重衰减，作用于各优化器全部参数 |
| early_stopping | null 表示关闭，否则必须包含 min_epochs 和 patience 两个正整数 |

AdamW 使用 betas=(0.9,0.999)、eps=1e-8，无学习率调度或混合精度。
teacher、bp、pld、ss-dfa 按验证准确率严格增大保存 best.pt；持平不会替换最优权重。
阶段训练的隐藏层按验证局部损失严格减小选模，分类头按验证准确率严格增大选模。
达到 min_epochs 且距最佳轮数至少 patience 轮时停止。
前 N 轮检查也保留此规则；若提前停止不足 N 轮，重复性检查不会通过。
完整训练只在结束后用验证最优模型评估一次官方测试集。

## pld 与损失

| 字段 | 含义 |
|---|---|
| teacher_checkpoint | 本项目训练生成的教师 best.pt |
| mapping | 每个学生块对应的教师块索引，从 0 开始，含末端分类头 |
| losses | 每个学生块的损失对象，长度与 mapping、学生块数一致 |
| projection_seed | PMSE 投影层的独立初始化种子 |

Scattering PNN 的默认两块学生加分类头共三块，CNN 教师默认七块，mapping=[1,5,6]：
第一光学/隐藏块对齐教师第二卷积块，第二块对齐教师隐藏分类块，学生分类头对齐教师 logits。
教师和学生的 dataset、size、valid_size 必须一致；教师增强可不同。
task=pld 时教师在线提供目标，不缓存教师特征，也不把教师特征作为学生下一块输入；
pld-seq 和 ti-pld 的缓存、注入及选模规则见下文“阶段训练配置”。

每个 losses 对象含 type 与对应选项；不支持的选项会报错：

| type | 选项及默认值 | 最小化目标 |
|---|---|---|
| mse | weight=1.0 | weight × mean((student−teacher)²)，特征形状必须完全相同 |
| pmse | weight=1.0，bias=false | 学生展平特征经可训练 Linear 投影后的 MSE；允许维度不同 |
| cka | weight_feat=1.0，eps=1e-8，scale_stable=false | weight_feat × (1−linear CKA(student,teacher))；只对齐教师特征 |
| mi | weight=1.0，alpha=null，eps=1e-8 | 负的矩阵式互信息代理量；允许特征维度不同 |
| kl_ce | weight=1.0，label_weight=0.5，temperature=3.0 | weight × T² × KL(teacher/T ∥ student/T) + label_weight × CE(student,label) |

KL+CE 用于末层分类 logits，教师与学生类别数必须一致；
示例 weight=0.5、label_weight=0.5、T=3。标签交叉熵不使用温度缩放。
零权重损失不产生梯度；KL 和 CE 两项都为零时，该块不执行优化器更新。

CKA 先对样本特征按批次中心化，用样本 Gram 计算相似度，分母根号内加 eps。
MI 用按样本数缩放的余弦 Gram；联合核经迹归一化，特征值分解加 1e-8 对角抖动。
alpha=null 使用 Shannon 熵（nat）；正数 alpha 且 |alpha−1|>=1e-3 使用 Rényi 熵（bit）。
零或近零特征导致 Gram 迹偏离 1 时会提示。MI 是有限样本代理量，不是绝对互信息测量。

## 阶段训练配置

新增 cifar10_pld_seq.json 与 cifar10_ti_pld.json；通用字段和数据划分与现有示例相同。

| 字段或条件 | pld-seq | ti-pld |
|---|---|---|
| 教师 | CNN，默认已训练 CIFAR-10 教师 | 同构 Scattering PNN，默认由 CNN 联合 PLD 蒸馏得到的学生 |
| 学生 | Scattering PNN | 与教师同构、散射矩阵不同的 Scattering PNN，至少两个光学块 |
| mapping | 默认 [1,5,6]，允许维度不同 | 同构逐层对应，默认 [0,1,2] |
| 隐藏层 losses | 必须 pmse | 必须 mse，无投影 |
| 分类头 losses | kl_ce | kl_ce |
| data.augmentation | 必须 [] | 必须 [] |
| training.epochs | 每个阶段的最大轮数 | 每个阶段的最大轮数 |
| early_stopping | 每个阶段独立计数 | 每个阶段独立计数 |
| 隐藏层选模 | 最小验证局部损失 | 最小教师注入验证局部损失 |
| 分类头选模 | 最大学生链验证准确率 | 最大教师注入验证准确率 |
| 测试 | 使用学生链已缓存的最终特征 | 原始图像走完整学生链 |

每个阶段恢复验证最优的数字层，以及 PLD-seq 的 PMSE 投影头，之后冻结；最终 best.pt 含各阶段最优的学生参数。
散斑按样本预先生成，训练阶段不执行光学前向；TI-PLD 的所有隐藏层散斑在任意数字层更新前生成。
分类头在 TI-PLD 中使用最后学生隐藏块作用于教师输入的输出，验证也遵循此规则。
固定缓存上的数字训练使用单进程 DataLoader（num_workers=0，不锁页）；data.num_workers 和 pin_memory 用于最初的图像加载。
epoch 不能解释为整个网络同时更新一轮；阶段训练的 history.csv 必须连同 stage 字段解读。
--check-epochs 不支持这两种任务，不能将不同前序阶段状态下的后续 loss 用作逐位重复性比较。

## 示例范围与输出

CIFAR-10/Fashion-MNIST 的教师、Scattering PNN BP、Scattering PNN PLD 配置用于自动复现队列；
MNIST 和三个 MLP 配置提供可运行接口示例，未建立相同的完整准确率验收。
原始配置、模型状态和环境会随每次运行保存；不提供自动续训或测试集调参分支。

## Optical-dynamics PNN 配置

Optical-dynamics PNN 对应 model.type=single_map（Python 类 SingleMap），Scattering PNN 对应 model.type=dpnn（Python 类 DPNN）。
本节 task 可选 bp、ss-dfa、single-map-pld。教师使用 single-map-pld 从 CNN 蒸馏。
模型字段如下；hidden_dims 的长度就是隐藏层数，不另外设置 num_blocks。

| 字段 | 含义与默认值 |
|---|---|
| size、num_classes | 灰度输入边长 32、类别数 10 |
| hidden_dims | 非空正整数列表，默认 [1024,1024] |
| init_seed | 显式数字初始化种子 |
| hardware_seed | 独立硬件种子，默认 81801 |
| gain | 名义物理增益，有限正数，默认 1.4 |
| physical_bias | 正弦内部的名义偏置，默认 0 |
| sigma_gain、sigma_bias | 节点固定加性高斯失配标准差，默认 0，不是每批重采样噪声 |
| iterations | 每块物理映射连续传播次数 T，正整数，默认 1 |
| bias | 数字线性层及分类头是否带可训练偏置，默认 true |
| input_center | 首块展平后减去的常数，默认 0.5，仅执行一次 |

名义参数对所有层共用；固定偏差按层、节点独立生成并保存为模型 buffer。
真实增益为 gain+δg，不裁剪负值；sigma_gain 是绝对标准差而非相对比例。
T 次迭代期间不插入数字层，也不重采样失配。

single-map-pld 必须显式设置 pld.supervision=pre/post 和 pld.physical_backward：
pre 只允许 none；post 可选 true 或 nominal_cos。true 对真实 T 步映射完整自动微分；
nominal_cos 仅用 cos(gain*z)，不乘 gain，不使用 physical_bias、失配或后续状态。
同构教师需零失配且名义架构相同，映射为逐层 identity，隐藏层使用 mse；
CNN 教师隐藏层使用 cka，mapping 按学生层数配置；末层均为 kl_ce 并映射教师 logits。
supervision 对同构教师和学生同时选择 pre/post；CNN 目标始终是映射块的输出。
projection_seed 不参与 Optical-dynamics PNN 的 MSE/CKA 计算，无需配置。

CKA 的 scale_stable=true 在中心化后分别用各特征矩阵的最大绝对值缩放，
缩放系数 detach；这是整体尺度稳定化，不是逐行归一化。原配置默认 false 不变。
五份 single_map_cifar10_*.json 是一套固定条件：teacher、bp、ss_dfa、pld_homo、pld_hetero。
教师输出 checkpoint/teacher_model/single_map_cifar10/best.pt，
同构学生的 teacher_checkpoint 指向它，异构学生和 Optical-dynamics PNN 教师指向现有 CIFAR-10 CNN。
--check-epochs 支持 Optical-dynamics PNN BP/SS-DFA，不支持逐阶段 PLD。
缓存训练的 num_workers=0；配置中的 num_workers/pin_memory 用于图像采集。

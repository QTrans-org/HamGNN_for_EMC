# HamGNN v2.3.0 的 EMC 扩展

日期 2026-12-26

适用范围为固定结构、无 SOC、非共线自旋训练和共线磁胞响应导出。上游基线 [29ab489](https://github.com/QTrans-org/HamGNN_for_EMC/commit/29ab4899a5610620d2dc7d1ab3bd190b0478938d)。普通任务不设置 `emc.enabled`，保留原 HamGNN 训练入口。EMC 专用配置采用 [train.yaml](train.yaml)，启动命令为 `hamgnn --config 文件名`。与旧版 `emc train`、`.pt` 和 LSX 的 `H_dM.npy` 不直接互换。

## 安装和目录

在包含 PyTorch、torch-scatter、PyG、e3nn、Lightning 2.5、pymatgen、h5py、easydict、scipy 等依赖的环境中执行。以下命令仅适用于已有完整环境的集群。不要加载旧版环境脚本。安装只需一次，运行时从材料目录出发。

```bash
set -e
source "$HOME/software/miniconda3/etc/profile.d/conda.sh"
conda activate HamGNN
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export H="$HOME/software/HamGNN_for_EMC/HamGNN_v2.3_for_EMC"
python -m pip install --no-build-isolation --no-deps -e "$H"
python -IB -c 'import hamgnn,importlib.metadata as m; print(hamgnn.__file__,m.version("HamGNN"))'
python -IB -m unittest discover -s "$H/tests" -p 'test_emc*.py'
```

建议将本目录的 `pack_abacus.py`、`train.yaml` 和 `next_stage.py` 复制到一个新材料目录，再修改脚本顶部选项。包内不需要 QTrans、ABACUS 源码或其他仓库的符号链接。只加载可信的 PyG NPZ、Lightning 权重和旧式 CSR 字典。每轮实验选择新目录，路径尽量用绝对路径。

## 1. 建立可追溯的样本

- `ref/` 为真实参考磁胞，磁矩沿 ±z。可用 nspin=2 的自洽态。若需与 `gga_grad 2` 的旋量标签匹配，使用同版本、同参数的 nspin=4 共线参考，并在核实横向矩阵块与末态磁矩后设 `REFERENCE_SPINOR_Z=True`。自旋方向、原子序、基组和晶格定义以后续实际投影所用的参考磁胞为准。
- `labels/0001/` 等按 ID 放置 nspin=4 非共线超胞，使用一致的电子填充、轨道和赝势。随机扰动应覆盖目标 q 和相对自旋变化。统一旋转整个磁构型不能独立确定各个磁源。分出未参与训练的有限 q 扰动。
- 无约束且收敛的 SCF 可直接使用，设置 `MOMENTS=None`。约束 SCF 要保留 `moments/0001/` 等对应母计算的末态磁矩、密度、约束收敛记录和必要的 +U 占据。使用同一结构、KPT、轨道和密度，在 `labels/0001/` 中移除外加约束势，运行 `calculation nscf`、`sc_mag_switch 0`、`init_chg file` 的冻结密度计算。程序会核对实际重启文件。若参考磁胞也采用该流程，另填 `REFERENCE_MOMENTS`。未收敛、重启不明或混用版本的数据需先排查。
- 本地验证使用 ABACUS 3.11.0-beta14，LCAO、无 SOC、`gamma_only 0`。保留 INPUT、STRU、KPT、UPF、轨道、OUT.*、日志和版本信息。母 SCF 输出 Mulliken 和电荷密度，标签及参考输出 `out_hsr 1 12`，建议保留 `out_band 1` 供核对。beta14 的翻转块约定为 $X-iY$，旧版本按来源校验。打包以 STRU 代表像为准，处理边界平移、反向边、Ry 转 Ha 和自旋交错转分块。
- 目前 ABACUS EMC 支持最多 4s、2p、2d、1f 径向函数，共 27 个空间槽，按元素有效掩码计算。不能把其他任务的 44 槽或旧 Fe 的哈希填入。实际材料超出容量时需另扩展接口。每个结构可有不同激活磁源，但磁源跨阈值会改变响应定义，先检查 `minMagneticMoment`，0.15 μB 仅是 Fe 示例。

```bash
set -e
python pack_abacus.py
```

得到 `model/graphs/{reference.npz,train.h5,summary.json,split.json}` 和 `model/train.yaml`。检查 `active`、训练磁矩方向的秩、重复态、跨集合等价方向、来源和电子数。默认按种子 42 划分 80/10/10，少量样本调整为非空三组。正式建模建议打包前在模板中指定分组好的 JSON 文件，键为 train、val、test，值为不交叠的字符串 ID 数组，保留前导零。已有兼容图可直接复用，将模板中 graph_data_path 和 split_file 指向原图与分组，按该图的 summary.json 填入 `output_nets.HamGNN_out.abacus_basis` 和 `emc.abacus_settings`，指定 `profiler_params.train_dir`、`emc.reference_path`、`emc.export_dir`。训练与导出共用同一份定义。

## 2. 独立 H₀ 与能量零点

[官方参数](https://hamgnn.readthedocs.io/en/latest/user_guide/parameters.html)建议使用独立 H₀。模板兼容无 H₀ 的旧图，在得到参考矩阵后建议同时测试开启。用固定几何原胞，独立计算只含动能和非局域赝势的裸矩阵。beta14 实测采用 LCAO、PBE、nspin=4、noncolin=1、lspinorb=0、gamma_only=0、sc_mag_switch=0、dft_plus_u=0、t_in_h=1、vnl_in_h=1、vl_in_h=0，保留 `OUT.<suffix>/INPUT.info`、矩阵和原始基组。可将 `BARE_OUT` 指向该目录，或在打包后单独运行以下调用。

```python
from hamgnn.emc.h0 import build_h0
build_h0("model/graphs/reference.npz", "bare/OUT.Fe", "model/graphs/h0.npz")
```

在 `model/train.yaml` 设置 `output_nets.HamGNN_out.add_H0: true` 和 `emc.h0_path: model/graphs/h0.npz`。相对路径相对启动目录。只有几何、轨道、平移和 S 一致的整数超胞才能共享，盲预测也需要相同的 H₀ 文件。没有独立 H₀ 时保持 false 与 null。去约束标签包含自洽势，用它作 H₀ 会泄漏目标。

`zero_point_shift: true` 只对训练或评估损失生效。按图计算 $c_H=\sum_{S>10^{-6}}\mathrm{Re}(D_{\uparrow\uparrow}+D_{\downarrow\downarrow})/(2\sum_{S>10^{-6}}S)$，$D=H_{pred}-H_{ref}$，同时从两个对角自旋块减去 $c_H S$。能带单独减平均偏差。验证记录 raw_H_MAE_Ha、raw_band_MAE_Ha、spin_RMS_Ha 和对齐后的分量。预测矩阵和磁响应不做标签平移。

## 3. 训练、续训和选模

```bash
set -e
hamgnn --config model/train.yaml
```

在计算节点运行。默认单 GPU、每批一图。CPU 小测设 `accelerator: cpu` 和 `num_gpus: null`。三层 HamGNNConvE3、gate、64 个径向基、cutoff 26、use_corr_prod=false。上游通用 25x2e 和 18x3o 低于 27 槽所需的 29 和 20，模板用 30 和 20。第一阶段使用官方 AdamW、学习率 0.01 和 H 的 MAE 权重 27.211。按有效 AO 对的四个自旋块实部与虚部共 8 个标量平均，不再乘稀疏补偿。训练总损失驱动调度和早停，验证总损失选择检查点。初始学习率不稳定时先排查数据和梯度，再降低。最大轮数是上限，短测时同步调低 min_epochs。

每个版本目录有 TensorBoard 记录、`emc.json`、`checkpoints/` 和成功结束写出的 `best.json`。同一任务中断时使用 `setup.resume: true`、`load_from_checkpoint: false` 并指定 `checkpoint_path` 为 last.ckpt。若显式指定 checkpoint_sha256，需与实际恢复文件匹配。不要混用不同 split、H₀、磁矩阈值或损失配方。训练结束不自动访问测试集。

[官方训练说明](https://hamgnn.readthedocs.io/en/latest/user_guide/training.html)给出的 H 误差参考为约 $10^{-5}$ Ha。确认平均口径一致，并另查未平移带能、费米能附近色散与磁响应。若需微调，在材料目录编辑 `next_stage.py` 顶部的 PREVIOUS、BEST、STAGE、K_POINTS、BAND_WINDOW，执行 `python next_stage.py` 生成一份新配置。每次仅生成指定阶段。

| STAGE | 生成与运行 | 选择 |
|---|---|---|
| tune | `hamgnn --config model/tune.yaml` | 用第一阶段最佳参数，新优化器 lr=0.0001。保留 H，带能相对权重 0.001–0.01。离散 k 列表按给定分数坐标逐点计算，不插值 |
| test | `hamgnn --config model/test.yaml` | 确定方案后评估一次。若选择了微调，请把 PREVIOUS 和 BEST 同时改为微调的配置和最优记录 |
| export | `hamgnn --config model/export.yaml` | 采用同一选中权重，自动构建共线输出头，CPU 导出。每次选择不存在的输出目录 |

能带使用 $H(k)u=ES(k)u$ 的复双精度 Cholesky 变换。`band_num_control: null` 取全部带，元素字典按各原子贡献的条数取最低若干带，正整数取标称价电子数附近的带窗，掺杂与金属应自行核定窗口。求解精度不能还原已舍入的输入。能带较多时先以少数 k 点试显存。节点、超胞、磁源及训练统计需记录在材料目录。

## 4. 从 Δ 到 QTrans

取磁矩数值 $\mathbf M=L\hat{e}$，$S=L/2$。令 $K$ 为每 μB 的磁性系数，则 $H_{mag}=\sum K_{p\kappa}\mathbf M_{p\kappa}\cdot\boldsymbol\sigma$，$\Delta_{p\kappa}=2K_{p\kappa}$（Ha/spin）。激活条件为 $L>$ minMagneticMoment。H₀ 与固定几何下的自旋无关。新版从同一 J 和 W 构造 H 与 Δ，按目标端所在原胞平移处理反向边。导出不通过读取工作目录里的 mat_info_sc 自动触发。

`model/export/` 中包含 `config.yaml`、`run.json`、`hamiltonian.npy`、`response.npz` 和成功标记 `complete.json`。预测不使用 H 标签，导出后才能用参考 H 做诊断。`emc.response_format: csr` 可额外生成 `qtrans/` 下的配套文件，`emc.threshold` 单位为 Ha/spin，设 0 可用于无截断对照。默认因子化。单点诊断示例为

```python
import numpy as np
from hamgnn.emc import bloch_delta

path = "model/export/response.npz"
with np.load(path, allow_pickle=False) as data:
    source = int(data["sources"][0])
delta = bloch_delta(path, [0, 0, 0], [0.125, 0, 0], source)
```

返回从 k 到 k+q 的空间 AO 矩阵，未乘磁振子模矢。磁源为从零开始的原胞全局原子序号。QTrans 使用 DFT 参考图的电子态，另需与该磁胞匹配的交换参数。下面假定已有支持此接口的 QTrans_EMC 和材料自己的交换表。

```bash
set -e
module load compiler/gcc/10.2.0
conda activate QTrans_EMC
unset PYTHONPATH
QTrans_EMC_prep --root "$PWD/model" --bonds "$PWD/exchange/bonds.yaml"
QTrans_EMC_run --config "$PWD/model/qtrans.yaml" --check
```

在正式积分前应确认激活磁源、交换符号、双计数、能带窗、填充、k/q 网格和展宽。至少用一个独立有限 q 超胞做小角度正反扰动的中心差分，检查幅值、相位和随角度的线性区间。零信号用绝对误差，简并带按子空间投影比较。读回通过只代表程序和文件相容。

## 5. 代码入口

`hamgnn/main.py` 按 `emc.enabled` 分派。`hamgnn/emc/pack.py` 与 `prepare.py` 处理数据和 ID，`data.py` 提供单图 Lightning DataModule，`h0.py` 对应裸矩阵。`models/hamgnn_output.py` 的磁性分支调用 `emc/response.py`，`emc/objectives.py` 处理监督量，`emc/training.py` 继承官方 Model 并使用官方 Trainer，`emc/export.py` 和 `sparse.py` 负责交付。OpenMX 29 槽支持按真实 `openmx_paos` 选择轨道，遗留下半块重构仅供明确适用的旧数据。本页完整流程针对 ABACUS。旧版固定背景和自旋额外权重尚未并入此训练配方。

## 1. 研究背景与问题定义

考虑大模型持续后训练中的一种常见场景：我们拥有一批新任务的高质量 SFT 数据，但初始模型 $\pi_0$ 几乎无法完成该任务，即

$$
p_0=\Pr_{\tau\sim\pi_0}[r(\tau)>0]\approx 0.
$$

此时直接从 $\pi_0$ 开展 on-policy RL 会面临严重的启动困难。对于 GRPO 等组内相对策略优化算法，如果一个 rollout group 的奖励全部为零，其 advantage 几乎不包含有效学习信号；当 $p_0$ 极低时，获得一个包含成功与失败轨迹的 informative group 所需 rollout 数量近似与 $1/p_0$ 成正比。

SuperRL、HAPO 等工作均将“纯 RL 在稀疏奖励下难以采到成功轨迹”视为核心瓶颈，并通过监督轨迹或教师轨迹提供临时学习信号。

因此，标准做法是先从 base model 训练得到 SFT 模型：

$$
\pi_0\xrightarrow{\mathrm{SFT}}\pi_S,
$$

再从 $\pi_S$ 开展 RL。

已有实验表明，在长程 Web Agent 和复杂推理任务中，SFT warm start 能显著提高初始 reward density，并将模型送入 RL 可学习区域。SFT→RL 在部分 Web Agent 设置中，能够以约纯 SFT 55% 的计算量达到相同峰值性能。经过正确实现和充分训练的 SFT checkpoint，也可能使大部分 RL 增益集中在较少的后续 RL steps 内。

然而，SFT warm start 并非没有代价。SFT 通过逐 token 模仿有限的 demonstrations，将策略从 $\pi_0$ 拉向一个任务特定分布：

$$
D_{\mathrm{KL}}(\pi_S\Vert\pi_0)\uparrow.
$$

RL’s Razor 和 Retaining by Doing 发现，在达到相近新任务性能时，on-policy RL 往往比 SFT 产生更小的策略偏移和更少的旧能力遗忘；其关键因素不只是 KL penalty，而是模型在自身状态分布上进行选择性更新。

更重要的是，SFT 可能不仅移动策略中心，还会压缩原模型中多样的成功轨迹支持集。RL Excursions 发现，直接作用于 base checkpoint 的 RL 可以同时提高 pass@1 和 pass@K，表现为有效分布扩展；而当 RL 接在 SFT 之后时，更容易出现 pass@1 上升、pass@K 不升甚至下降的 distribution sharpening。

这说明所谓 RL 的 mode-seeking 性质取决于其初始化：

* 从较宽的 base distribution 出发，RL 可以选择靠近原策略的成功解；
* 从已经收窄的 SFT distribution 出发，RL 可能继续放大少数 demonstration-style 模式。

因此，当前持续后训练面临一个三难问题：

$$
\boxed{
\text{新任务正奖励覆盖}
\quad-\quad
\text{旧能力保留}
\quad-\quad
\text{成功轨迹多样性}
}
$$

具体来说：

* **Direct RL** 更接近 base distribution，可能遗忘更少，但在 $p_0\approx0$ 时需要大量无效 rollout，甚至无法启动；
* **SFT→RL** 能低成本进入可学习区域，但 SFT 已产生策略漂移和支持集收缩，后续 RL 可能在狭窄分布上继续锐化；
* **过度 SFT** 还可能降低策略熵和 RL plasticity，使后续 RL 更难重塑模型。

Rejuvenation 通过将过度 SFT 模型向 base 插值并重置部分僵化神经元恢复可塑性，说明 SFT-to-RL handoff 本身是一个独立的优化问题。

需要注意，RL 并不总是继续加剧 SFT 遗忘。RL Fine-Tuning Heals OOD Forgetting in SFT 发现，从适中的 SFT checkpoint 开始 RL，可以恢复一部分 SFT 后期丢失的 OOD 能力；但这种恢复只存在于有限的 SFT 初始化区间：

* SFT 太少时缺乏正奖励；
* SFT 太多时能力支持和可塑性已经受损。

这表明关键问题不是简单选择 direct RL 或 SFT→RL，而是：

> 能否仅借助维持 RL 可学习性所必需的最小 SFT 支持，同时让最终可部署策略仍从 base model 出发学习，从而改善训练成本、旧能力保留和成功轨迹覆盖之间的 Pareto frontier？

---

## 2. 核心 Insight

SFT 最有价值的作用可能不是提供最终 RL 初始化，而是临时回答：

$$
\text{“成功轨迹大致位于策略空间的什么区域？”}
$$

换言之，SFT 应当作为一种 **exploration scaffold**，而不应永久决定 RL 的起始分布与最终解空间。

将 SFT 学到的参数增量表示为

$$
\Delta_S=\theta_S-\theta_0.
$$

传统 SFT→RL 相当于从

$$
\theta_S=\theta_0+\Delta_S
$$

直接开始优化。所有后续 rollout 都来自已经偏移、可能收窄的策略。

我们的核心假设是：如果将 $\Delta_S$ 作为一个可撤除的临时 scaffold，使一个从 base model 出发的可训练策略在早期获得足够的正奖励轨迹，并随着其能力增强逐渐移除 scaffold，则可能同时实现：

1. 避免 direct RL 产生大量全零 reward rollout；
2. 避免将 SFT policy 作为永久 RL 初始化；
3. 使 RL 能接触比 final SFT policy 更宽的策略区域；
4. 根据部署目标完全撤除 guide，或保留经校准的最小 guide 系数；
5. 减少相对于 base model 的旧任务行为漂移。

这一思想与 Jump-Start RL、HAPO 和 $\alpha$-RPO 中“辅助策略只负责早期 bootstrap、随后逐渐退出”的原则相关。

* JSRL 利用 guide policy 构造由易到难的探索课程；
* HAPO 在失败时注入教师成功轨迹，并随模型能力提高自动消除教师信号；
* $\alpha$-RPO 则逐渐衰减固定控制器，使 residual policy 最终独立部署。

因此，**单纯的线性 $\alpha$ 退火不是本工作的主要创新**。本工作的差异在于将该思想用于 LLM 持续后训练中的 SFT-to-RL handoff。

---

## 3. 方法设计

### 3.1 双分支策略

冻结 base model $\theta_0$，将 SFT task vector $\Delta_S$ 固定，同时初始化一个可训练 RL residual：

$$
\Delta_R^{(0)}=0.
$$

训练时使用的 bridge policy 为

$$
\pi_t^{\mathrm{bridge}}
=

\pi_{\theta_0+\Delta_R^{(t)}+\alpha_t\Delta_S},
$$

其中

$$
\alpha_t\in[0,1].
$$

最终部署的 bare policy 为

$$
\pi_t^{\mathrm{bare}}
=

\pi_{\theta_0+\Delta_R^{(t)}}.
$$

RL rollout 来自当前 bridge policy；更新时使用下一步 guide 系数，并通过一个统一的 PPO ratio 吸收相邻退火步带来的策略变化。

训练过程中：

* $\Delta_S$ 始终冻结；
* 仅更新 $\Delta_R$。

工程上可以使用一个 frozen SFT LoRA 和一个 trainable RL LoRA：

$$
W_t
=

W_0
+
\alpha_t\Delta W_{\mathrm{SFT}}
+
\Delta W_{\mathrm{RL}}^{(t)}.
$$

训练初期，SFT LoRA 提供新任务能力；随后将其权重退火到预设终值。终值为 0 时得到只依赖 RL LoRA 的 standalone policy；终值大于 0 时保留 composed policy，并将 target 的净增益作为主要判据。

### 3.2 当前算法实现

当前方法将冻结 SFT LoRA 视为 guide，将从零输出初始化的 RL LoRA 视为可训练
residual。为避免与 LoRA 的 `lora_alpha` 混淆，记第 $k$ 步的 guide 系数为 $g_k$：

$$
\pi_{\psi_k,g_k}
=
\pi_{\theta_0+\Delta_R(\psi_k)+g_k\Delta_S}.
$$

Guide 系数采用从 $g_{\mathrm{init}}$ 到 $g_{\mathrm{final}}$ 的线性调度：

$$
g_k
=
g_{\mathrm{init}}
+
\left(g_{\mathrm{final}}-g_{\mathrm{init}}\right)
\min\left(\frac{k}{K},1\right),
\qquad
0\le g_{\mathrm{final}}\le g_{\mathrm{init}}.
$$

第 $k$ 步 rollout 来自 $\pi_{\psi_k,g_k}$。生成时保存行为策略的 token
log-prob；优化前将 actor 的 guide 系数切换为 $g_{k+1}$，并使用唯一的 PPO ratio：

$$
\rho_{i,t}(\psi)
=
\frac{
\pi_{\psi,g_{k+1}}(a_{i,t}\mid s_{i,t})
}{
\pi_{\psi_k,g_k}(a_{i,t}\mid s_{i,t})
}.
$$

结合 GRPO group-relative advantage $A_i$，优化目标为

$$
L(\psi)
=
-\mathbb E\left[
\min\left(
\rho A,
\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)A
\right)
\right].
$$

因此当前方法不再使用“独立 token IS × PPO ratio”，而是让同一个 ratio 同时处理
参数更新和 $g_k\rightarrow g_{k+1}$ 的策略变化。单步过程可概括为

$$
\boxed{
\pi_{\psi_k,g_k}\ \mathrm{rollout}
\longrightarrow
\frac{\pi_{\psi,g_{k+1}}}{\pi_{\psi_k,g_k}}\ \mathrm{update}
\longrightarrow
\pi_{\psi_{k+1},g_{k+1}}\ \mathrm{sync}
}.
$$

训练中始终冻结 $\Delta_S$，只更新 $\psi$；guide 分支参与 actor 前向，使 composed
policy 对 target residual 可微。终态分为：

- $g_{\mathrm{final}}=0$：guide 完全退出，最终得到 standalone target policy；
- $g_{\mathrm{final}}>0$：保留 composed policy，最终必须同时报告 composed、
  guide-only 与 target-only 性能，区分 guide 强度收益和 RL residual 的真实增益。

---

## 4. 与现有工作的主要差异

现有相关工作主要分为三个方向。

### 4.1 提高 sparse-reward RL 的启动效率

SuperRL、ReLIFT、HAPO 等方法通过 SFT、教师轨迹或混合目标，提高纯 RL 在低成功率任务中的样本效率。

它们证明了问题提出的合理性：

$$
p_0\approx0
\Rightarrow
\text{direct RL 的大部分 rollout 没有有效学习信号}.
$$

但这类工作主要决定何时加入监督信号或教师轨迹，通常没有：

* 将 SFT policy 表示为连续可衰减的参数 scaffold；
* 区分 bridge policy 和最终 deployable bare policy；
* 直接研究旧任务遗忘和成功轨迹支持集收缩。

---

### 4.2 改善 SFT-to-RL handoff

Rejuvenation 在 RL 前将 SFT checkpoint 向 base model 静态插值，以恢复熵和可塑性。

RL Fine-Tuning Heals OOD Forgetting 则揭示，不同 SFT checkpoint 对后续 RL 恢复能力具有显著影响，说明最佳 SFT checkpoint 不一定是 final SFT checkpoint。

这类工作支持以下 insight：

$$
\text{SFT strength 是后续 RL 的关键状态变量}.
$$

但它们通常：

* 在 RL 前一次性选择一个静态中间 checkpoint；
* 没有在 RL 过程中根据独立策略能力动态撤除 SFT influence；
* 没有显式要求最终策略从 base-anchored 分支独立部署。

---

### 4.3 临时 guide policy 或 scaffold stripping

JSRL、HAPO、$\alpha$-RPO 等工作验证了：

> 辅助策略应当负责早期 bootstrap，但不应永久限制最终策略。

这类工作印证了方法设计的基本合理性。

不过，与这些工作的差异在于，本方法研究的是 LLM 中特有的 SFT-to-RL handoff 问题，重点包括：

* SFT task vector 对策略分布的影响；
* SFT 后 success support 的收缩；
* RL 在狭窄 SFT 分布上的 mode seeking；
* pass@1 与 pass@K 的分化；
* 旧任务遗忘和 base-policy behavioral drift；
* RL residual 是否机械复制 SFT delta。

因此，本工作的预期贡献不应表述为“提出新的 $\alpha$ 退火机制”，而应表述为：

1. 将 SFT-to-RL handoff 定义为 **minimum-assistance continuation** 问题；
2. 区分提供正奖励的 bridge policy 与最终可部署的 base-anchored bare policy；
3. 根据 bare-policy readiness 自适应移除 SFT task vector；
4. 统一评估 rollout 成本、旧任务遗忘和成功轨迹支持集；
5. 分析最终 RL residual 是选择性吸收 reward-relevant skill，还是仅机械复制完整 SFT delta。

---

## 5. 核心研究假设

### H1：降低 direct RL 的启动成本

$$
C_{\mathrm{rollout}}^{\mathrm{ours}}
<
C_{\mathrm{direct\ RL}}.
$$

在达到相同新任务性能时，SFT scaffold 能减少 direct RL 的 bootstrap rollout 成本。

主要指标包括：

* 全零奖励 group 比例；
* informative-group ratio；
* 达到目标 reward 所需 rollout tokens；
* 达到目标性能所需总 FLOPs。

---

### H2：比标准 SFT→RL 更少遗忘

$$
F_{\mathrm{old}}^{\mathrm{ours}}
<
F_{\mathrm{SFT\rightarrow RL}}^{\mathrm{old}}.
$$

最终 bare policy 比标准 SFT→RL 更好地保留 base model 的既有能力。

遗忘应采用 sample-wise 指标，而不是只看平均准确率：

$$
F
=

\Pr[
\text{base correct},
\text{final incorrect}
].
$$

同时测量 RL 是否恢复了 SFT 忘掉的样本：

$$
R
=

\Pr[
\text{base correct},
\text{SFT incorrect},
\text{final correct}
].
$$

---

### H3：缓解 SFT 后 RL 的分布锐化

$$
\operatorname{pass@K}^{\mathrm{ours}}

>

\operatorname{pass@K}^{\mathrm{SFT\rightarrow RL}}.
$$

目标不是只提高 top-1 reward，而是在相同 pass@1 下，维持或扩展成功轨迹的有效支持集。

需要同时测：

$$
\operatorname{pass@1},
\qquad
\operatorname{pass@K},
$$

以及成功轨迹的语义或结构多样性。

如果只观察到

$$
\operatorname{pass@1}\uparrow,
\qquad
\operatorname{pass@K}\downarrow,
$$

则说明模型可能仍然只是进行了更强的 sharpening。

---

### H4：RL residual 不是机械复制 SFT delta

$$
\Delta_R\not\approx\Delta_S.
$$

如果随着 $\alpha$ 下降，RL residual 只是满足：

$$
\Delta_R\approx(1-\alpha)\Delta_S,
$$

那么最终：

$$
\theta_0+\Delta_R
\approx
\theta_S,
$$

方法只是把 SFT 参数重新复制到 RL adapter，并没有真正缓解 SFT bias。

因此需要测：

$$
\cos(\Delta_R,\Delta_S),
$$

$$
\frac{
\left|\operatorname{Proj}_{\Delta_S}\Delta_R\right|
}{
\left|\Delta_R\right|
},
$$

以及最终策略相对于 base 和 SFT 的行为 KL。

理想情况是：

$$
J_{\mathrm{new}}\uparrow,
$$

同时

$$
D_{\mathrm{KL}}^{\mathrm{old}}
(\pi_{\mathrm{final}},\pi_0)
<
D_{\mathrm{KL}}^{\mathrm{old}}
(\pi_{\mathrm{SFT+RL}},\pi_0),
$$

而且 $\Delta_R$ 没有完整复制 $\Delta_S$。

---

## 6. 预期贡献与研究定位

本研究不试图证明 direct RL、SFT 或 RL 中任何一种训练形式天然更优，而是聚焦一个具体区域：

$$
\boxed{
\text{base reward support 极低，}
\newline
\text{但 final SFT policy 又产生显著漂移与支持集收缩的}
\newline
\text{low-support SFT-to-RL handoff regime}
}
$$

核心贡献可以概括为：

1. **问题定义**：揭示 LLM 持续后训练中 reward support、旧能力保留与成功轨迹覆盖之间的三难关系；
2. **核心 insight**：SFT 更适合作为临时 exploration scaffold，而不是永久 RL initialization；
3. **方法**：使用基于成功率和 bare-policy readiness 的 minimum-assistance $\alpha$ 调度，使 SFT task vector 逐渐退出；
4. **评估框架**：同时评价 rollout 成本、旧任务 sample-wise forgetting、base behavioral KL 和 pass@K support；
5. **机制分析**：区分 RL 对 SFT 能力的选择性吸收与对完整 SFT delta 的机械复制。

一句话概括：

> 当 base policy 无法直接为 RL 提供足够的成功轨迹时，SFT 应当告诉 RL“成功轨迹在哪里”，但不应永久决定模型“只能以何种方式到达成功轨迹”。



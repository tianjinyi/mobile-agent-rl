# Mobile Agent RL 面试问答稿

这份问答稿对应 README 中“我完成的复现与工程化工作”。回答时不要一次讲完所有细节：先用 60-90 秒说明问题、方案、个人工作和结果，再根据面试官追问进入具体模块。

## 一、项目总述

### Q1：请用一分钟介绍这个项目

**建议回答：**

我做的是一个面向长链路 Agent 的强化学习复现与工程化实验，主要环境是 WebShop。Agent 需要根据用户需求连续完成搜索、筛选、查看商品和购买等多步操作。

这个任务最大的训练难点是奖励非常稀疏：通常只有整条轨迹结束后才能知道成功还是失败，所以很难判断中间哪一步做对了、哪一步导致了失败，也就是 credit assignment 问题。

我的方案是复现 SPA-RL 的逐步进度归因思路：先用 SFT 模型和环境交互生成轨迹，再训练 Progress Estimator 估计每一步对最终结果的增量贡献，把终局奖励拆成 step-level reward，最后用这些更稠密的奖励做 PPO。我主要完成了整条训练链路的串联、FastChat 与 vLLM 推理服务、WebShop 轨迹采集、Progress Estimator 的 FP16/LoRA 训练变体、PPO 数据整理，以及训练稳定性和小显存适配。

### Q2：这个项目里 Agent 的核心作用是什么？

**建议回答：**

Agent 是闭环决策者，不是单次文本生成器。每一轮它接收三类信息：用户目标、历史轨迹和当前页面 observation；然后输出一个结构化动作，例如 `search[keywords]` 或 `click[value]`。环境执行动作后返回新的 observation 和可执行动作集合，Agent 再继续决策，直到成功、失败或达到最大步数。

在训练阶段，Progress Estimator 对每一步的进展进行打分，PPO 根据 step-level reward 调整策略。因此系统里有两个学习目标：一是动作要可执行，二是动作要真正推进最终任务。

### Q3：为什么不用固定 workflow？

**建议回答：**

固定 workflow 适合页面结构稳定、分支很少的任务，但 WebShop 或手机 GUI 会遇到搜索结果变化、弹窗、缺货、页面加载失败和不同布局。硬编码流程一旦 observation 不符合预设状态就容易中断。

Agent 的价值在于根据实时 observation 重新规划。工程上我不会完全排斥 workflow，而是会采用“确定性流程 + Agent 决策”的混合方式：登录、权限校验、支付确认等高风险步骤使用确定性控制；搜索、筛选、异常恢复等开放步骤交给 Agent。

## 二、端到端训练链路

### Q4：你是怎么串联 SFT、轨迹探索、进度估计和 PPO 的？

**建议回答：**

整条链路分成六步：

1. 使用 `sft/webshop_llama3b.sh` 对基础模型做 LoRA SFT，让模型先学会 WebShop 的 observation、thought 和 action 格式。
2. 合并 LoRA 权重，通过 FastChat controller 注册 vLLM worker。
3. 使用 `exploration/webshop/run_explo.sh` 让策略在 WebShop 环境中 rollout，保存完整多轮轨迹和最终奖励。
4. 使用 `prm/data_org.py` 整理轨迹，训练 Progress Estimator。
5. 使用 `prm/inference_prm.py` 给轨迹中的每一步预测进度贡献，再由 `prm/rl_data_org.py` 转成 PPO 所需数据。
6. 使用 `ppo/train_ppo.sh` 更新策略，最后用 `eval/run_eval*.sh` 做独立评测。

这条链路的关键不是某一个训练脚本，而是保证每一步的数据 schema 能和下一步准确对接。

### Q5：为什么先做 SFT，再做 PPO？

**建议回答：**

直接从基础模型开始 PPO，动作空间太大，早期绝大部分 rollout 都可能是格式错误或无效动作，采样效率很低。SFT 先让模型学会基本的任务格式、动作语法和常见路径，相当于给策略一个合理初始化。

PPO 再解决 SFT 不擅长的问题：SFT 只是模仿已有轨迹，不会直接优化长期任务成功率，也很难从在线失败中学习。两者的分工是 SFT 学“怎么做”，PPO 优化“怎样做得更好”。

## 三、推理服务与轨迹采集

### Q6：为什么使用 FastChat controller 和 vLLM worker？

**建议回答：**

轨迹采集会产生大量多轮推理请求。如果把模型加载逻辑直接写进环境进程，环境、模型和采样代码会强耦合，而且多 worker 扩展困难。

我的做法是把它拆成三层：

- `run_controller.sh` 启动 FastChat controller，负责模型注册和请求路由；
- `run_vllm.sh` 启动模型 worker，利用 vLLM 提高 rollout 吞吐；
- `run_explo.sh` 启动环境交互，只依赖统一的推理接口。

这样环境侧不用关心模型部署细节，更容易替换不同 checkpoint，也可以扩展多个 worker。

### Q7：轨迹中保存哪些字段？

**建议回答：**

核心字段包括任务 instruction、每轮 observation、模型 thought、结构化 action、环境反馈和最终 reward。训练 Progress Estimator 时还需要保留动作顺序和整条轨迹上下文，因为某一步是否有进展取决于之前已经完成了什么。

样例数据可以在 `exploration/webshop/exploration_outputs/` 中看到。采集后我会先检查动作格式、轨迹长度、终止原因和 reward 分布，再进入训练，避免把大量异常轨迹直接喂给奖励模型。

## 四、Progress Estimator

### Q8：Progress Estimator 的输入和输出是什么？

**建议回答：**

输入是当前任务以及截至某一步的交互上下文，包括 observation、thought 和 action；输出是这一步对最终任务完成度的增量贡献。

可以把任务进度写成 \(P_t\)，第 \(t\) 步的奖励近似为：

```text
r_t = P_t - P_(t-1)
```

这样最终只有一个终局奖励的轨迹，就能得到每一步更稠密的学习信号。训练时仍要约束累计进度和最终结果一致，避免模型只追逐局部的“看起来有进展”。

### Q9：它和普通 reward shaping 有什么区别？

**建议回答：**

普通 reward shaping 通常由人手写规则，例如“搜索加 0.1、点击商品加 0.2”。这种规则开发成本高，也容易产生 reward hacking：策略可能不断触发容易得分的动作，却不完成最终任务。

Progress Estimator 是从成功和失败轨迹中学习每一步的贡献，理论目标是让逐步贡献与最终结果对齐。它仍然不是完美的，所以我会用终局 reward、动作可执行性和离线 case 检查共同约束，而不是完全相信单一奖励模型。

### Q10：你对 Progress Estimator 做了哪些工程修改？

**建议回答：**

我增加了 FP16 和 LoRA 训练变体，对应 `prm/train_our_progress_model_fp16.py`、`prm/train_our_progress_model_lora.py` 和 `prm/train_our_progress_model_lora_fp16.py`。

主要考虑是完整训练会占用较多显存。FP16 降低激活和权重存储开销；LoRA 冻结基础模型，只训练低秩适配参数，进一步减少可训练参数和优化器状态。代价是低秩约束可能限制奖励模型容量，所以我会把 full fine-tuning 作为效果上限，把 LoRA 版本作为快速迭代方案。

### Q11：你修复的“空有效 token”问题是什么？

**建议回答：**

训练时会根据对话模板对 token 做 mask，只在特定位置计算逐步预测。有些异常样本经过截断或模板处理后，可能找不到任何有效 token。

如果这时直接返回一个独立的常量零张量，它不在当前模型的计算图里，反向传播可能出现没有梯度连接的问题。我的处理是在 `prm/train_our_progress_model.py` 中检查 `valid_indices`；为空时构造一个数值接近零、但与当前模型输出保持计算图连接的兜底值，同时打印 warning，后续再定位异常样本。

这个修复的原则是：训练先不中断，但不能静默吞掉数据问题。

### Q12：为什么把标签精度统一为 float32？

**建议回答：**

进度贡献是回归目标，数值差异可能比较小。标签直接使用 bfloat16 会损失一部分精度，特别是在数据量不大或 reward 接近时可能放大训练噪声。

所以本地版本把 reward label 统一为 float32；模型前向仍可使用混合精度，loss 计算保留更稳定的目标精度。这是显存和数值稳定性的折中。

## 五、PPO 数据与训练

### Q13：为什么要把 PPO 数据扁平化？

**建议回答：**

原始整理结果按字段分别保存多个数组，例如 `prompt[]`、`response[]` 和 `reward[]`。这种结构依赖各数组严格同长且索引完全对应，调试时也不容易直接观察一条完整样本。

我在 `prm/rl_data_org.py` 中增加了逐样本扁平化，将每条数据保存为：

```json
{
  "prompt": "...",
  "response": "...",
  "reward": 0.18
}
```

这样训练器可以按样本直接读取，也方便 shuffle、过滤、抽样检查和后续扩展字段。对应产物是 `prm/sampled_data_rl_training_webshop_flatten.json`。

### Q14：PPO 在这个项目里具体优化什么？

**建议回答：**

策略模型根据当前上下文生成 action，奖励由逐步进度贡献、终局结果和动作有效性信号共同决定。PPO 使用优势函数提高高回报动作的概率、降低低回报动作的概率，同时用 clipping 限制新旧策略差异，避免一次更新把 SFT 学到的基本能力破坏掉。

实际训练还要关注 KL、clip fraction、entropy、平均轨迹长度、无效动作率和任务成功率。如果 step reward 上升但最终成功率下降，说明奖励模型可能被策略利用，需要回查 reward hacking。

### Q15：你做了哪些小显存适配？

**建议回答：**

我调整了 `config/StepTool_ppo.json` 中的 batch size 和 gradient accumulation，并增加 LoRA/FP16 进度模型训练方案。小显存调试时先缩短最大序列长度、减小 micro batch，并用 LoRA 验证数据流和 loss 是否正常。

但减小 batch 会让梯度方差变大，所以正式实验不能只看“能跑起来”，还要通过梯度累积、学习率和多次评测保证结果稳定。

## 六、评测、排障与工程判断

### Q16：你怎么验证整条数据流是正确的？

**建议回答：**

我会分层验证：

- 语法层：检查 Python、JSON 和 shell 参数；
- schema 层：抽样核对 observation、action、reward 是否对齐；
- 服务层：确认 controller 能发现 worker，模型名和端口一致；
- 环境层：手动回放几条 search/click 轨迹；
- 奖励层：检查明显正向动作是否得到正贡献、无效动作是否被惩罚；
- 训练层：观察 loss、KL、reward 和异常样本 warning；
- 任务层：最终只用独立评测集的任务成功率判断策略是否真的提升。

仓库中的样例轨迹和扁平 PPO 数据主要就是用来做 schema 与数据流检查。

### Q17：项目中最难排查的问题是什么？

**建议回答：**

最难的是跨模块错误。比如 PPO loss 异常，根因不一定在 PPO，也可能是轨迹模板切分错误、Progress Estimator 没找到有效 token、reward 和 response 索引错位，或者 worker 加载了错误 checkpoint。

我的排查顺序是从数据边界向模型内部推进：先固定一条最小轨迹，逐阶段打印样本数量、字段 shape、token mask、step reward 和模型路径，再定位是哪一个阶段首次出现异常。这样比直接调超参数更有效。

### Q18：如果 reward 提升但成功率下降，你怎么分析？

**建议回答：**

我会优先怀疑 reward hacking 或奖励分布漂移：

1. 抽取 reward 高但最终失败的轨迹；
2. 检查策略是否重复执行容易得分的动作；
3. 对比 Progress Estimator、grounding signal 和终局奖励三部分；
4. 检查训练后动作长度和无效动作率是否异常；
5. 降低中间奖励权重，增强最终奖励或加入长度惩罚；
6. 用人工标注的小型 challenge set 校准 Progress Estimator。

核心原则是中间 reward 只是训练代理指标，最终任务成功率才是目标。

### Q19：WebShop 的经验怎样迁移到手机 Agent？

**建议回答：**

两者的决策闭环相同：目标、observation、动作、环境反馈和下一步决策。WebShop 中的 `search/click` 可以映射为手机端的 tap、swipe、type 和 back。

迁移时需要重点补齐三个模块：

- perception：把截图、OCR 和 accessibility tree 转成结构化 observation；
- grounding：把模型选择的元素映射到真实坐标，并判断元素是否可点击；
- safety：支付、发送消息、删除内容等高风险动作必须增加用户确认和权限控制。

SPA-RL 的价值主要在策略训练和长链路 credit assignment，执行器与安全层仍需要单独工程化。

### Q20：如果让你继续迭代，你会先做什么？

**建议回答：**

我会优先做三件事：

1. 把脚本里的模型路径、端口和训练参数统一到 YAML 配置，减少硬编码；
2. 建立可重复的评测命令，固定数据版本、随机种子、checkpoint 和指标输出；
3. 增加失败轨迹分类，例如状态误判、无效 grounding、目标遗忘和超时，让优化从“调总成功率”变成针对具体失败模式迭代。

如果进入手机场景，我会先做一个低风险、可验证的最小闭环，例如跨应用信息收集和结构化摘要，而不是直接从支付或消息发送开始。

## 七、个人贡献与归属追问

### Q21：哪些是你的工作，哪些来自上游？

**建议回答：**

SPA-RL 方法、原论文框架和基础代码来自上游 `SPA-RL-Agent`，仓库保留了 MIT 许可证和 NOTICE。

我的工作集中在复现和工程化：串联 WebShop 的端到端流程，增加 controller/worker/exploration/evaluation 启动脚本，增加 Progress Estimator 的 FP16/LoRA 训练变体，处理空有效 token 和标签精度问题，整理扁平 PPO 数据，并针对本地资源调整训练配置和样例数据检查。

我会明确区分方法原创与工程复现。这个项目想证明的不是“我发明了 SPA-RL”，而是我能读懂研究代码、定位跨模块问题，并把论文流程变成可运行、可检查的 Agent 实验链路。

### Q22：如何证明你真正跑过，而不是只看过代码？

**建议回答：**

我会从具体工程证据回答：

- 能解释 controller、worker 和 exploration 三个进程如何通信；
- 能指出轨迹从哪里产生、怎样进入 Progress Estimator、怎样变成 PPO 样本；
- 能解释空有效 token 为什么会切断计算图，以及修改位置；
- 能说明 LoRA、FP16、batch size 和 sequence length 的实际取舍；
- 能打开一条样例轨迹，逐字段说明 observation、action 和 reward；
- 能描述 reward hacking、模型路径错配和服务注册失败的排查方式。

面试时最好同时打开 README、`prm/rl_data_org.py`、`prm/train_our_progress_model.py` 和 `exploration/webshop/` 下的三个启动脚本，用代码回答追问。

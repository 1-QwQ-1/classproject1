# 第三阶段最终整合交付包 · 中文 + 英文 TF-IDF + 逻辑回归

本文件夹 `stage3_final/` 把中文最终模型成果与英文最终模型成果整合成一个对称、自包含的交付目录：**两种语言的最终模型、冻结配置、阈值与不确定区间、报告、验证集、逐条测试预测和统一推理脚本都在这里**。它由 `functions/modeling/packagedelivery.py` 从项目既有第三阶段规范产物生成，没有重新调参，也没有改动原始语料、训练/测试 CSV 或既有 NB 模型。原有的 `stage3_en/` 仍作为英文单语言快照保留；本目录是整合后的最终交付。

## 文件夹内容

| 路径 | 内容 |
| --- | --- |
| `config.json` | 两语言统一配置：每语言的最终模型、C、词表、训练来源 SHA-256、特征/优化器状态、验证协议、阈值/不确定区间、关键指标 |
| `decision_policy.json` | 两语言最终 LR 的冻结策略：`lr:zh` 与 `lr:en`（阈值 τ、半宽 δ、区间 [L,U]、复核预算） |
| `models/lr_zh.json`、`models/lr_en.json` | 中文 / 英文最终全量重训模型（均 C=128），与规范 `models/` 文件字节一致 |
| `reports/stage3_report.md`、`reports/stage3_results.json` | 全量中英文第三阶段报告与机器可读结果（规范文件原样副本） |
| `reports/stage3_report_zh.md`、`reports/stage3_results_zh.json` | 中文专属交付报告与中文机器可读结果 |
| `reports/stage3_report_en.md`、`reports/stage3_results_en.json` | 英文专属交付报告与英文机器可读结果 |
| `validation/chinese.csv`、`validation/english.csv`、`validation/manifest.json` | 中文 1,481 条 / 英文 754 条分组无泄漏验证集及双语划分清单 |
| `predictions/test_predictions_zh.csv`、`predictions/test_predictions_en.csv` | 最终模型对中文 1,097 条 / 英文 557 条测试文本的逐条 `score`、`log_odds_spam`、`default_label`、三路 `decision` |
| `predict.py`、`runtime/` | 纯 Python 标准库统一推理入口；以及 `normalize.py`、`tokenizer.py`、`tfidf_logistic.py`、`validation.py` 的逐字节副本。可在任意当前目录运行，自动或显式选择语言 |
| `manifest.json` | 除自身外包内每个文件的 SHA-256 与字节数，用于完整性校验 |

## 两语言最终模型

| 语言 | 模型文件 | 正则化 C | 词表 V | 训练文档（normal / spam） | 大小（字节） | SHA-256 |
| --- | --- | ---: | ---: | --- | ---: | --- |
| 中文 (`zh`) | `models/lr_zh.json` | 128 | 75990 | 9876（3567 / 6309） | 3566575 | `1617090559dbcf2747466939a7b76cc69ba91a80cbbcb4bebdb5e1e25f922959` |
| 英文 (`en`) | `models/lr_en.json` | 128 | 8269 | 5017（4344 / 673） | 393454 | `66b9b8f5851f8a6b24550ef97731d6bf218e4c107f1151c7bb13cbec300feda5` |

两种语言均为 `tfidf_logistic_regression`：平滑 idf、原始 tf、L2 归一化、L2 正则（截距不惩罚）、纯 Python 全批量 L-BFGS。最终模型是在验证集上选定 C 之后在完整原始训练集上重训的版本；测试集从未参与选择。英文模型复用英文词法，中文模型复用汉字单字+相邻二元组与字母数字词。

## 冻结的决策策略（以 `decision_policy.json` 为准）

令 `s = P(spam | text)`。两语言各自使用自己的阈值与区间：`s < L` → `normal` 自动；`L ≤ s ≤ U` → `uncertain` 转人工复核；`s > U` → `spam` 自动。关闭复核带时退回 `s > τ` 判 spam。

| 语言 | 阈值 τ | 半宽 δ | 不确定区间 [L, U] | 复核预算 | 验证集复核占比 / 自动准确率 | 测试集自动覆盖率 / 复核占比 / 自动准确率 |
| --- | ---: | ---: | --- | ---: | --- | --- |
| 中文 (`zh`) | 0.57 | 0.3200 | [0.2500, 0.8900] | 10% | 7.56% / 97.74% | 95.53% / 4.47% / 98.38%（复核 49 条） |
| 英文 (`en`) | 0.24 | 0.2150 | [0.0250, 0.4550] | 10% | 5.31% / 99.72% | 95.69% / 4.31% / 98.87%（复核 24 条） |

τ 在验证集 0.01 网格上最大化 Macro-F1（平局靠近 0.5 再取小）；δ 在 0.0025 网格上扫描，先要求验证集复核占比不超过 10%，再最大化自动判定准确率，平局取更窄带。`uncertain` 应送人工复核，不能自动当作 spam 或 normal。**最终动作看三路 `decision`，不要只看默认 0.5 的原始 `label`。**

## 核心指标（逻辑回归）

| 语言 | 评估集与规则 | Accuracy | Macro-F1 | spam P / R / F1 | Log loss |
| --- | --- | ---: | ---: | --- | ---: |
| 中文 | 验证集默认 0.5（拟合侧候选） | 95.48% | 0.9507 | 0.9573 / 0.9725 / 0.9649 | 0.1391 |
| 中文 | 验证集 τ=0.57 | 95.81% | 0.9545 | 0.9643 / 0.9704 / 0.9673 | 0.1391 |
| 中文 | 原始测试集默认 0.5（全量最终模型） | 96.90% | 0.9670 | 0.9695 / 0.9809 / 0.9752 | 0.0951 |
| 中文 | 原始测试集 τ=0.57 | 96.90% | 0.9670 | 0.9709 / 0.9794 / 0.9751 | 0.0951 |
| 英文 | 验证集默认 0.5（拟合侧候选） | 98.54% | 0.9676 | 0.9892 / 0.9020 / 0.9436 | 0.0431 |
| 英文 | 验证集 τ=0.24 | 99.07% | 0.9801 | 0.9703 / 0.9608 / 0.9655 | 0.0431 |
| 英文 | 原始测试集默认 0.5（全量最终模型） | 98.56% | 0.9681 | 0.9714 / 0.9189 / 0.9444 | 0.0638 |
| 英文 | 原始测试集 τ=0.24 | 98.56% | 0.9681 | 0.9714 / 0.9189 / 0.9444 | 0.0638 |

对照基线/朴素贝叶斯（默认 0.5）：中文验证 NB Accuracy 88.72% / Macro-F1 0.8740，测试 NB 93.35% / 0.9295；英文验证 NB 98.01% / 0.9562，测试 NB 98.38% / 0.9647。中文 LR 提升大且一致；英文 LR 仅略优于 NB，完整测试集 Accuracy +0.18 个百分点，且在“未在训练集逐字出现的非空文本”诊断子集上 NB 略高，应继续监控真实流量。

## 统一推理入口

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
# 自动识别语言：含汉字用中文模型，否则用英文模型；也可显式 --lang zh / en
python predict.py --text "恭喜您中奖！立即点击领取免费奖金" --json
python predict.py --text "Claim your free prize now" --json
python predict.py --lang en --text "Claim your free prize now"
"Claim your free prize now" | python predict.py --json
```

JSON 顶层包含 `language`、`label`（默认 0.5 的原始标签）、`decision`（最终三路 normal/spam/uncertain）、`score`（P(spam | text)）、`probabilities`、`log_odds_spam`、`classifier="lr"`、`model`，以及 `policy`（`binary_label`、`threshold`、`band_half_width`、`uncertain_interval`、`review_budget`）。不同语言的阈值/区间不同，`policy` 字段始终是实际使用的那一种语言。中文模型只按中文词法处理；纯英文自动走英文模型；混合文本若含汉字自动归中文模型，也可显式指定语言。`score` 是模型内后验，不是现实概率校准的置信度。

## 来源、校验与重建

本包由 `functions/modeling/packagedelivery.py` 从项目规范产物生成：`models/lr_zh.json`、`models/lr_en.json`、`models/decision_policy.json`、`output/evaluation/stage3_results.json`、`output/evaluation/stage3_report.md`、`output/validation/{chinese,english}.csv`、`output/test/{chinese,english}.csv`。规范模型 SHA-256 与全部来源哈希记录在 `config.json` 的 `canonical_sources`，包内全部文件的 SHA-256/字节数记录在 `manifest.json`。

打包前会重新加载两个模型，逐一核验正则化 C、词表、训练来源 SHA-256、模型字节数、优化器收敛；核验 `lr:zh`/`lr:en` 策略与已发布结果一致；重算两种语言的测试集指标、复核带统计与逐条决策数量，全部一致后才写入新目录。任何不一致都会拒绝替换（退出码 2）。

```powershell
python -X utf8 functions\modeling\packagedelivery.py    # 重建本整合交付包
python -X utf8 functions\modeling\packageenglish.py      # 仅重建英文单语言快照 stage3_en/（可选）
```

## 采用结论与局限

- **结论**：第三阶段中文与英文都采用 TF-IDF + L2 逻辑回归作为最终模型（均 C=128），NB 保留为简单可解释对照/降级方案。中文优势大且稳定；英文完整测试集提升较小，在未见逐字文本子集中 NB 反而略高，因此英文上线后应继续监控。现有证据只支持采用 LR，不足以断言需要更重的模型。
- 原随机测试集存在逐字重复泄漏：中文测试非空文本 393/1,092、英文 68/557 逐字出现在训练集；完整测试集指标偏乐观。各语言报告的诊断子集排除了逐字重复，但仍有近重复、模板和同源样本，不能当作真实部署泛化率。
- 验证集从原训练集按完整文本分组切出（拟合/验证逐字重合为 0），但未去近重复；最终模型重训包含验证行，阈值/带宽来自拟合侧候选模型，存在轻微分数分布迁移。
- 概率是模型内后验，未做 Platt/isotonic 校准；`uncertain` 必须人工复核，不能自动标为垃圾或正常。模型是词袋/TF-IDF 线性模型，不理解词序、反讽、图片或链接目的地。

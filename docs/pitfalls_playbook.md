# 热线 NLP 工程六大踩坑实录与排障手册（Pitfalls Playbook）

按「刻意复现 → 观测报错/曲线 → 根因剖析 → 修复与前后对比」记录每个 Phase 6 实验。

## 坑 1：CUDA OOM 显存溢出
- **复现命令**：调大 `--batch-size 128 --max-seq-length 512`（关闭 `--fp16`）
- **观测现象**：TBD
- **根因剖析**：反向传播激活值显存与 `batch_size * seq_len^2`（Attention 矩阵）成正比。
- **修复方案**：启用 `--fp16` + 减小单步 `batch_size` + `--grad-accum-steps` 保持等效总批量。

## 坑 2：学习率过大导致训崩
- **复现命令**：`--lr 5e-4` 运行 `benchmarks/train_intent_encoder.py`
- **观测现象**：TBD（Loss 震荡不降、Macro-F1 归零）
- **根因剖析**：预训练 Transformer 权重对过大梯度更新极其敏感，破坏底层语义表示。
- **修复方案**：使用 `--lr 2e-5 --warmup-ratio 0.1`。

## 坑 3：数据泄露制造“假高分”
- **复现方式**：对比未去重直接随机切分 vs `data_pipeline/build_splits.py` 严格先去重再切分。
- **观测现象**：TBD
- **根因剖析**：重复语料同时出现在训练集与测试集，模型死记硬背导致虚高 F1。

## 坑 4：并发攒批 Bug 现场复现
- **复现方式**：50 并发混合不同 `target_labels` 压测（`python benchmarks/load_test.py --concurrency 50 --requests 2000 --mixed-targets`）。
- **修复验证**：`pytest tests/test_batch_queue.py -v` 已验证无锁常驻消费协程 + 每请求独立后处理，0 跨请求污染且超批量永不挂起。

## 坑 5：Unknown 拒识阈值科学调优
- **复现方式**：在验证集扫描 `unknown_max_prob`（0.40 ~ 0.80），绘制「拦截率 vs 非 Unknown 准确率」Trade-off 曲线。
- **观测结论**：TBD

## 坑 6：热路径误调 `torch.cuda.empty_cache()` 掉速
- **复现方式**：对比每次推理后调用 `empty_cache()` vs 不调用的 P99 延迟。
- **根因剖析**：PyTorch Caching Allocator 负责显存池复用，频繁清空会强制触发昂贵的 CUDA 同步与重新向驱动申请显存。

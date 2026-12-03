# 服务器导出一个真实样例

本包仅更新导出脚本，不改训练代码、数据、缓存或权重。

在服务器 /home/qq/yiyu/RIND_Phase2_Training_Minimal 内解压：

```bash
tar -xzf /home/qq/yiyu/RIND_Architecture_Export_Update.tar.gz
./run_export_architecture_sample.sh
```

可先执行 ./run_export_architecture_sample.sh --check 检查依赖。

默认：冻结 best16 epoch46、Phase1 100k best 权重、验证集 scene3017/view12。自动读取检查点里的真实合并数据路径和冻结索引，自动选择一张可见且至少有8GiB可用显存的GPU；不要求空闲进程，按剩余显存选择。单样例不需要DDP、多卡或重新训练。

输出：
Phase2_Multi_Source/outputs/architecture_sample_scene3017_view12/
压缩包：
Phase2_Multi_Source/outputs/architecture_sample.tar.gz

原始响应、教师分层、物理教师概率、学生预测分层、每层位置场、融合场、源和障碍物几何，以及检查状态一并导出。若学生守恒拒绝，仍保留其真实预测并明确标为拒绝，不伪造成功定位结果。现有单源RL轨迹不放进这个多源样例。

需要服务器保留真实原始数据的几何和可见性数组，以及两个真实训练权重。预检会检查这些依赖；仅有训练缓存不够生成新的物理教师图。读取原有数据，不重渲染整个数据集，只评估这个视窗的一轮候选。

可指定参数：
./run_export_architecture_sample.sh --device cuda:0
./run_export_architecture_sample.sh --device cpu
./run_export_architecture_sample.sh --data-root /actual/union --index /actual/mask_records.json
./run_export_architecture_sample.sh --locator-checkpoint /actual/phase1/best.pt

如果已有C2输出，为避免覆盖原始实验，脚本会要求指定新 --output。

本地已检查：shell语法、Python编译、合并读取器与原始样例数值一致、教师掩码一致、GPU选择遵循可见设备和显存、冻结快照路径重定位及SHA校验。真实大模型权重仅在服务器，因此真实GPU推断须由服务器执行。

当前默认替换为验证集 scene3017/view12。真实K=3、有效R=3；教师三层是斜带、下方区域、左上小三角，两两IoU为0.1847、0、0。本例按已保存结果与形状差异选择，仅作说明。

显式运行：
./run_export_architecture_sample.sh --scene 3017 --view 12 --split validation

可以用 --scene、--view、--split 选其他样例，其他样例还需 --selection-note 记录选取依据。结果输出到新的scene/view目录，不覆盖旧769样例。下载用的 architecture_sample.tar.gz 名称保持不变；压缩包内顶层目录为 architecture_sample_scene3017_view12。

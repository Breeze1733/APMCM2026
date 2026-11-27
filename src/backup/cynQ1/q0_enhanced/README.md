# CYN 第一问增强版 · Q0 半秒网格

**结果为 6,336 个已修补的观测读数。** 上游使用时标映射版本 `112d8ec`，求解依赖固定在仓库快照 `2914969`。十炉数据共 27,816,683 个实测节点，另对 1,828 个推断空时槽逐波长给出估计。正式方案保留 14,805 个顶格原值。附件 5 和 7 的两个记录段各用独立时间轴。

|查看内容|文件|
|---|---|
|公式、分炉计数与检验|[增强版求解报告](增强版求解报告.pdf)|
|十炉连续三维曲面及时间缺口|[十炉图册](figures/十炉连续光谱图册.pdf)|
|各炉段修补数量和证据位计数|[逐段汇总](results/summary.csv)|
|6,336 个点的原始序号、Q0 时间、实际波长、原值、修补值和证据位|[逐点表（gzip 压缩 CSV）](results/modified_points.csv.gz)|
|碰到持续窄峰代理的 793 个修补点，需结合原谱审阅|[谱峰复核清单](results/持续峰复核清单.csv)|
|两轮盲测的命中率和修复误差（含漏检）|[验证汇总](validation/validation_summary.csv)|
|阈值敏感性、缺口插值压力测试|[阈值对照](validation/threshold_sensitivity.csv) · [连续缺帧](validation/gap_stress.csv)|

旧 CYN 的 98 点对应名义时钟；按新版 Q0 分段重跑旧判据得到 103 点。新版保留其中 101 点，又识别出 6,235 点。在两段之间或时间间隔过大的位置，本版限制双侧时间证据，因此两个列表不完全嵌套。第 5 炉主段有 776 个推断空槽，尾段另有 44 个；主段的 Q0 模型历时为 763.5 s。

## 复现

将共享版放在 APMCM2026 仓库的 `src/backup/cynQ1/q0_enhanced/`。在该目录启动 PowerShell，以下路径自动指向本机仓库。先用上一级 CYN 工程的 `scripts/prepare.py` 从英文官方包及补发的中文第 1 炉生成 `heat01.npz` 至 `heat10.npz`。也可将下列 `$raw` 改为已经生成好的输入数组目录。

```powershell
$repo = git rev-parse --show-toplevel
$raw = Join-Path $repo 'src/backup/cynQ1/data'
python -m pip install -r "$repo/src/backup/cynQ1/requirements.txt" -r "$repo/src/Q1/requirements.txt"
python audit_q0.py --repo $repo --inputs $raw
python run.py --repo $repo --raw $raw
python verify.py --repo $repo --raw $raw
python plot_surfaces.py
python evaluate.py 5 0 200.25 765.5
```

查询参数依次为附件号、段号（主段 0，尾段 1）、段内秒数和波长 nm。完整曲面保存在 `data/gridNN_segS.npz`，其中 `source_sequence=0` 对应 Q0 推断空时槽。在实测时刻回查节点，使用 `data/surfaceNN.npz`。其中 `mask` 表示实际修补，`flags` 是修补证据位，`quality` 是单独的质量标记。两套位字段的含义见 [来源和配置](results/provenance.json)，同一点可以有多项证据。报告及图册可直接阅读；共享版省略可再生成的全量数组。

## 重新验证与编译

```powershell
foreach ($method in 'CYN','HYX','enhanced') { python validation/validate_upgrade.py --method $method --repo $repo --data $raw }
python validation/validate_upgrade.py --method summarize
python validation/threshold_sensitivity.py --repo $repo --raw $raw
python validation/check_gaps.py --repo $repo --raw $raw
python validation/peak_review.py --raw $raw
python make_tables.py
latexmk -xelatex -halt-on-error -outdir=build 增强版求解报告.tex
```

对旧 CYN，本版显著增强了成片干扰和连续两帧扰动的处理；对 HYX，选择性修补更容易追溯哪些真实读数被保留，但在两轮人工块异常的恢复上误差更高。持续窄峰标记的增加是扩大修补的实际代价。自然异常缺少逐点真值。本模型和 Q0 时间校准均是整炉离线计算，不能直接用作 Q3 在线预测接口。

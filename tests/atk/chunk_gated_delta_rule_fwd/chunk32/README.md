# chunk32 ATK

`chunk_size=32` 走 `npu_chunk_gated_delta_rule_fwd` 的融合核，只在 Ascend950 上选 tiling key 32。精度标杆是 `mixed_tolerance_bm` 的 CPU 仿真。这个目录不挂第二路标杆。

## 用例

`chunk_gated_delta_rule_fwd_chunk32.yaml` 声明 `q/k/v/g/beta` 和每个开关。`gen_chunk_gated_delta_rule_fwd_chunk32.py` 在 `atk case` 里按套件写上 shape 和属性，不把规格打成一条字符串。

| 文件 | 套件 | 条数 | 用途 |
| --- | --- | --- | --- |
| `atk_chunk_gated_delta_rule_fwd_chunk32.json` | `accuracy` | 1121 | 混合容差精度。重新生成是 1085 |
| `atk_chunk_gated_delta_rule_fwd_chunk32_slim.json` | `slim` | 35 | 精度冒烟。重新生成是 32 |
| `atk_chunk_gated_delta_rule_fwd_chunk32_perf.json` | `perf` | 2 | 性能 |
| `atk_chunk_gated_delta_rule_fwd_chunk32_mss.json` | `mss` | 60 | 内存检测，精度标准仍是 `mixed_tolerance_bm` |
| `atk_chunk_gated_delta_rule_fwd_chunk32_dc.json` | `dc` | 1 | 确定性，H=28、T=8192、导出全开。这条不写精度标准 |

在本目录生成精度套：

```bash
atk case -f chunk_gated_delta_rule_fwd_chunk32.yaml \
  -p gen_chunk_gated_delta_rule_fwd_chunk32.py -dt 1085 -en 0
```

其它套件加上 `CHUNK32_ATK_SUITE`，`-dt` 用生成脚本打出来的条数，例如 `CHUNK32_ATK_SUITE=slim -dt 32`。产物在 `result/chunk_gated_delta_rule_fwd_chunk32/json/`。ATK 写出的顺序不一定是矩阵顺序，入库时按用例名里的序号排好。

`q/k/v` 的采样区间是 `[-0.05, 0.05]`，`g` 是 `[-0.02, 0.02]`，`beta` 是 `[-1, 1]`。正常门控保持在这个小区间里，避免 `exp2(cumsum(g))` 在长序列上溢出；大衰减仍由 `g_mode` 写入。`g_mode=normal` 使用采样到的 `g`；`strong` 把 `g` 写成 -4，`spike` 把前两个 token 写成 -100 和 1，`mix` 把第二个 chunk 写成 -4。初始状态不作为张量输入：`state_dtype` 为 `none` 时没有初始状态，`zero` 为全 0，`bf16` 和 `fp32` 用同一组固定小数。

执行器是 `executor_chunk_gated_delta_rule_fwd_chunk32.py`。NPU 侧是 DUT，CPU 侧只认 `mixed_tolerance_bm`。

十元组里，`disable_recompute=false` 时 g_cumsum、A、q_hat、k_hat 和两个 rstd 是 None。`true` 时这几项都导出。`beta_eff` 在 chunkSize=32 上总会导出。h 只看 `out_h`。

## 环境变量

`run_npu` 在这次调用期间把 `TBE_PARALLEL_COMPILE_ENABLE` 和 `PARALLEL_COMPILE` 设为 `0`，返回前恢复进入函数时的值。没有别的路径开关。

## 跑法

在本目录下，设备号按现场改。精度：

```bash
atk node --name npu_dut --backend npu --devices 0 \
  task -c atk_chunk_gated_delta_rule_fwd_chunk32.json \
  -p executor_chunk_gated_delta_rule_fwd_chunk32.py \
  --task accuracy -sp -mt 1
```

确定性把 `--task` 换成 `accuracy_dc`，用例换成 `atk_chunk_gated_delta_rule_fwd_chunk32_dc.json`，并加 `--dc_loop_nums 50`。内存检测在同一执行器外面包 `mssanitizer`，用例用 `atk_chunk_gated_delta_rule_fwd_chunk32_mss.json`。

### Ascend 950 上的 L1 Potential WAW

在 issue #1320 的长序列用例中，带调试行号的内核将两组告警定位到
`CopyStatePanels` 和 `CopyHalfNz` 的 MTE3 搬运。两组地址对应
[`chunk_gated_delta_rule_fwd_32.h`](../../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_kernel/internal/arch35/chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_32.h)
中的跨 chunk L1 复用。此处的发布和回收使用 AIC/AIV 跨核事件。

| L1 缓冲区 | AIV 间的地址分工 | 同一地址再次写入前的依赖 |
| --- | --- | --- |
| `l1H_`，偏移 `0x00000` | 一个 panel 跨 `0x1000` 字节，每个 AIV 写其中连续且互不重叠的 `0x800` 字节。 | MTE3 用 `kFlagH0`、`kFlagH` 分别发布前、后四个 panel。AIC 在 MTE1 等待两个 AIV 的相应事件，把状态搬到 L0 做 `w @ H`，并重新搬入供 `q @ H` 使用。AIV 等待这轮 AIC 从 FIX 发出的 `kFlagD` 后才上传下一份状态。 |
| `l1Vn_`、`l1Vg_`，偏移 `0x28000`、`0x2a000` | 每个 NZ 分形内，两个 AIV 分别写 16 行，各占 `0x200` 字节，搬运步长跳过另一半。 | MTE3 通过 `kFlagV` 发布两份值。AIC 等待两个 AIV 的事件后，把 `l1Vg_` 和 `l1Vn_` 搬入 L0，分别完成状态增量和输出累加。下一轮的 `kFlagP` 由 AIC 在这些读取完成后发布，AIV 等到它才写下一份值。 |

固定长度和打包变长循环均遵循这两组依赖。对于 `state_v_first` 和 `out_h` 同时启用的路径，`ApplyDGeneral` 还会在 `FlushH` 之后发布下一份状态的两个事件。

如果调试日志中的两次写来自同一 AIV、同一 MTE3 指令和同一地址，并归入上述循环复用，则根据生产与消费的顺序，可判断这组 `Potential WAW` 为保守告警。其他地址、访问指令、管道或同步告警仍需按实际调用栈分析。

在 Ascend 950PR / CANN 9.2.0 上，BNSD 的 `T=8192/8200` 和 BSND 的 `T=8192` 定向复测均完成算子执行，并再次将长序列的 WAW 定位到上述搬运。BSND 使用 `racecheck` 单独检查 block 0。组合检查另外报告了 flag 诊断，BSND 组合检查在超时前未完成。

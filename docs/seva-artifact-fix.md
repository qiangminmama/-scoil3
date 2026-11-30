# SEVA 24 视图瑕疵定位与修复（A 服务器实测）

更新：2026-11-29。全部实验在 A（RTX 3080 10GB，`/opt/wm/seva/run_a.py`）上完成，
输入统一为 `anchor-woman.png`，短边 576，seed 23，`interp-gt`。

## 1. 现象

网页当前的 24 张（run `1835e894…`）是 120° 弧 + 704px，第 16 帧起出现第二个身体、
腿间白色楔形、手臂与躯干粘连；侧后段还有手部红块和头发异常。
`woman25`（60°、576、cfg 4/2）在中段出现手部红点，末段（021–024）出现背后重影。
`exp-cfg35-60`（cfg 4/3.5）红点消失，但背后重影仍在。

## 2. 实测结论

| 实验 | 弧长 | 帧数 | 采样窗口 | 结果 |
|---|---|---|---|---|
| `1835e894…` | 120° | 24 @704 | 默认 | 16 帧后身体重复，不可用 |
| `woman25` | 60° | 25 | 默认 | 约 40° 后开始重影，手部红点 |
| `exp-cfg35-60` | 60° | 24 | 默认 | 红点消失，重影仍在 |
| `diag-t17` | 60° | 18（单窗口） | 默认 | 12 帧（约 40°）后仍重影 |
| `prod-chain40-h1` | 40° | 24 | 默认 | 无整片重影，但 018–023 帧手臂后有翻边雏形 |
| `prod-chain40-h2` | 40°，锚在 h1 末帧 | 24 | 默认 | 不干净：翻片被当成真实结构继承并放大 |
| `tune-win10-40` | 40° | 24 | **10** | 全程干净：无重影、无红块、脸型一致 |
| `tune-right-40w10` | 40° cw | 13 | **10** | 全程干净，脸部逐帧一致 |
| `tune-win10-60` | 60° | 24 | 10 | 仍重影（窗口不是万能，弧长仍受 40° 限制） |
| `tune-left-16` | 16° ccw | 12 | 默认 | 干净，但覆盖太小 |

关键结论：

1. **重影不是分块接缝造成的**。18 帧已经能装进单个采样窗口，60° 仍然在第 12 帧后重影，
   说明限制来自单参考图能推断的偏航角，约 40°。
2. **提高第二段 CFG（4→3.5）只能压掉手部红块，压不掉重影**。
3. **帧密度本身不是主因**：40°/24 帧干净，60°/24 帧和 60°/18 帧都重影。
4. **真正的修复是缩短采样窗口**。把窗口从默认的整段改成 10 帧（`--window 10`）后，
   40°/24 帧的重影、手臂粘连、脸部变形全部消失，峰值显存从 8.2GB 降到 5.44GB，
   单段耗时约 527s。窗口太短会牺牲一致性，10 帧是实测的平衡点。
5. **弧长上限仍是约 40°**。60° 即使 `window 10` 也会重影，所以不能靠加长单段弧
   换取覆盖。
6. **以上一段末帧重新锚定会继承并放大瑕疵**。h2 的第 0 帧就是 h1 的 023 帧
   （逐像素最大差 1/255），模型把翻边当真实结构继续画。链式方案因此不采用。

## 3. 修复（已落地）

`seva-views-v1` 与 `seva-mvs-v1` 改为**两条各约 40° 的短弧**，都从参考图出发、一左一右，
合并成一条环绕轨道（`app/runner.py`）：

- 右弧：`12` 个目标、`40°`、顺时针；
- 左弧：`11` 个目标、`36.6667°`、逆时针（与右弧同一步长，保证 24 帧均匀）；
- 合并顺序 `left[:0:-1] + right`：左远 → 左近 → 参考 → 右近 → 右远，共 **24 帧**；
- 两条弧都带 `--window 10`，短边 576，cfg 4/2，`interp-gt`，串行执行（一次只占一张卡）。

这样总覆盖约 77°，同时每一段都在单参考图可靠的 40° 以内，避免了旧 120° 弧的重影，
也不需要链式重锚定。

落地时一并修掉的既有问题：

- **启动脚本的 `trap` 行**：f-string 里的花括号没有转义，`execute()` 一运行就抛
  `ValueError: Invalid format specifier`，SEVA 任务根本发不出去。现为 `'\\''{{…}}\\n'\\''`。
- **`publish_seva_run()` 只发布第 0 帧**：诊断帧下载循环被插进了帧循环体内，函数发完第 0 帧就
  `return`，网页只能拿到 1 张图。现改为先发完全部帧，再取一次诊断帧。

前端 `MultiView.tsx` 的说明文字同步改为“从参考图向左右各约 40°、共 24 张、短边 576px”。

验证：`tests/test_reference_views.py` 4 项通过（断言两条弧的参数、`--window 10`、
`left[:0:-1]+right` 合并与 24 帧）。

### 生效条件

线上 runner 进程是旧代码启动的，内存里仍是 120°/704px 的旧命令，这也是网页一直拿到坏图的原因。
重启 runner 后新任务才走两段 40° + `window 10`：

```powershell
# 关掉旧的 runner 窗口后，在仓库根目录执行（.env 里的 SF_REMOTE_* 会被自动加载）
D:\Users\zhengqm\AppData\Local\Programs\Python\Python311\python.exe -m app.runner
```

## 4. 复现命令

```bash
# 单段干净基线（40°，窗口 10，24 帧）
/opt/wm/venv/bin/python /opt/wm/seva/run_a.py --image /opt/wm/seva/anchor-woman.png \
  --name prod-40w10 --num_targets 23 --orbit_degrees 40 --L_short 576 \
  --camera_scale 2.0 --chunk_strategy interp-gt --window 10

# 生产同款两段（右 40° cw + 左 36.6667° ccw）
/opt/wm/venv/bin/python /opt/wm/seva/run_a.py --image /opt/wm/seva/anchor-woman.png \
  --name prod-right --num_targets 12 --orbit_degrees 40 --orbit_direction cw \
  --L_short 576 --camera_scale 2.0 --chunk_strategy interp-gt --window 10
/opt/wm/venv/bin/python /opt/wm/seva/run_a.py --image /opt/wm/seva/anchor-woman.png \
  --name prod-left --num_targets 11 --orbit_degrees 36.6667 --orbit_direction ccw \
  --L_short 576 --camera_scale 2.0 --chunk_strategy interp-gt --window 10
```

```powershell
# 本机合并两条弧成 24 帧（实验/离线核对用）
python tools/seva/merge_runs.py --name woman-two-arc \
  --runs prod-right prod-left --frames 24 --anchor data/seva-views/anchor-woman.png
```

## 5. 尚未验证 / 遗留

- **两段合并后的身份一致性**：两条弧各自从参考图出发，交接处（参考帧两侧）需要目视确认
  光照/脸型不跳变；`tune-right-40w10` 已确认右弧内部一致。
- **40° + 40° 覆盖对 COLMAP/OpenMVS 重建的实际影响**。SfM 门控只看注册率、轨迹长度、
  重投影误差，没有针对窄弧的门控。
- **704px 在 `window 10` 下是否仍然干净**：显存会更低，但尚未实测；当前生产固定 576。
- **诊断帧下载路径**：A 上实际是 `first-pass/forward_<i>/samples-rgb/<NNN>.png`，
  而 `publish_seva_run()` 的列表用的是 `frame-*.png`；空列表不报错，但诊断帧实际没被取回。

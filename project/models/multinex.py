"""
[INPUT]: 依赖 third_party/Multinex 的 Multinex_arch.py（按文件路径加载，不装 basicsr）与 Options/*.yaml 的 network_g 配置
[OUTPUT]: 对外提供 pick_device、load_multinex、enhance、CHECKPOINTS
[POS]: models 的增强网络入口。experiments、app.py、analysis 都经它取模型，不直接碰官方代码
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
import contextlib
import importlib.util
import io
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
MX_DIR = ROOT / "third_party" / "Multinex"

# ============================================================
# 权重 → 配置文件。NoRef 权重按官方 README 配 v2-synthetic 的结构
# ============================================================
CHECKPOINTS = {
    "Multinex_LOL-v1": "Multinex_LOL-v1.yaml",
    "Multinex_LOL-v2-real": "Multinex_LOL-v2-real.yaml",
    "Multinex_LOL-v2-synthetic": "Multinex_LOL-v2-synthetic.yaml",
    "Multinex_dagger_NoRef": "Multinex_LOL-v2-synthetic.yaml",
}


def pick_device(name=None):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _arch_module():
    path = MX_DIR / "basicsr" / "models" / "archs" / "Multinex_arch.py"
    spec = importlib.util.spec_from_file_location("multinex_arch", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_multinex(checkpoint="Multinex_LOL-v1", device=None):
    """按官方配置建网络并严格加载权重，返回 eval 模式的模型。"""
    cfg = yaml.safe_load((MX_DIR / "Options" / CHECKPOINTS[checkpoint]).read_text(encoding="utf-8"))["network_g"]
    cfg.pop("type")
    # 官方构造函数在 target_params 收缩宽度时会 print，这里吞掉
    with contextlib.redirect_stdout(io.StringIO()):
        net = _arch_module().Multinex(**cfg)
    state = torch.load(MX_DIR / "pretrained_weights" / f"{checkpoint}.pth", map_location="cpu")["params"]
    net.load_state_dict(state, strict=True)
    net.checkpoint_name = checkpoint
    return net.eval().to(pick_device(device) if not isinstance(device, torch.device) else device)


@torch.no_grad()
def enhance(net, x):
    """x: (B,3,H,W) in [0,1]。与官方 test.py 一致：奇数边长反射补到偶数，推理后裁回并截断到 [0,1]。"""
    h, w = x.shape[-2:]
    x = F.pad(x, (0, w % 2, 0, h % 2), mode="reflect")
    y = net(x)[..., :h, :w]
    return y.clamp(0, 1)

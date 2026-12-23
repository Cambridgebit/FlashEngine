'FP16 数值/参数精度检查（验收与图初始验证用，依赖 torch）。'
import torch


def compare_logits(reference, candidate, atol=0.005, rtol=0.003) -> dict:
    '比较两份 logits 的形状/有限性/误差/top-1；不满足门禁抛 RuntimeError。'
    ref = reference.detach().to(device="cpu", dtype=torch.float32)
    got = candidate.detach().to(device="cpu", dtype=torch.float32)
    if ref.shape != got.shape:
        raise ValueError(
            f"参考与候选 logits 形状不一致：{tuple(ref.shape)} vs {tuple(got.shape)}"
        )
    finite = bool(torch.isfinite(ref).all() and torch.isfinite(got).all())
    difference = (ref - got).abs()
    bad = int((difference > atol + rtol * ref.abs()).sum()) if finite else ref.numel()
    top1_equal = finite and torch.equal(ref.argmax(dim=-1), got.argmax(dim=-1))
    result = {
        "finite": finite,
        "bad": bad,
        "top1_equal": bool(top1_equal),
        "max_abs": float(difference.max()) if finite else None,
        "atol": atol,
        "rtol": rtol,
        "elements": ref.numel(),
    }
    if not finite or bad or not top1_equal:
        raise RuntimeError(f"FP16 logits 数值检查失败：{result}")
    return result


def _iter_parameters(models):
    for model in models:
        yield from model.named_parameters()


def audit_fp16_parameters(*models) -> dict:
    '要求参与计算的全部参数为 FP16；不合法参数抛 RuntimeError。'
    checked = 0
    skipped = 0
    for name, param in _iter_parameters(models):
        if not param.is_floating_point():
            skipped += 1
            continue
        if param.dtype != torch.float16:
            raise RuntimeError(f"计算参数必须是 FP16：{name}={param.dtype}")
        checked += 1
    return {
        "checked": True,
        "runtime_dtype": "float16",
        "quantization": "none",
        "parameters_checked": checked,
        "parameters_skipped": skipped,
    }


def audit_parameter_dtypes(*models) -> dict:
    '只统计参数 dtype 分布并给出告警，不抛异常（非 fp16_only 路径用）。'
    counts: dict[str, int] = {}
    warnings: list[str] = []
    for name, param in _iter_parameters(models):
        key = str(param.dtype)
        counts[key] = counts.get(key, 0) + 1
        if param.is_floating_point() and param.dtype != torch.float16:
            warnings.append(f"{name}={param.dtype}")
    return {
        "dtypes": counts,
        "warnings": warnings,
        "warning_count": len(warnings),
        "checked": True,
    }

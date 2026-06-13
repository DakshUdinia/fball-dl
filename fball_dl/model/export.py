import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger("fball-dl.export")


def export_pytorch_to_numpy(
    model,
    output_dir: str | Path,
    version: str = "v1",
) -> str:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    weights = model.get_weights_dict()
    save_path = output_dir / f"weights_{version}.npy"
    np.save(str(save_path), weights)

    symlink = output_dir / "weights.npy"
    if symlink.exists():
        symlink.unlink()
    symlink.symlink_to(save_path.name)

    logger.info("Exported PyTorch weights to %s", save_path)
    return str(save_path)


def export_to_onnx(
    model,
    output_dir: str | Path,
    version: str = "v1",
    input_size: int = 24,
    seq_len: int = 60,
) -> str:
    import torch

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    dummy_input = torch.randn(1, seq_len, input_size)

    save_path = output_dir / f"lstm_{version}.onnx"
    torch.onnx.export(
        model,
        dummy_input,
        str(save_path),
        input_names=["features"],
        output_names=["price_delta", "reversion_prob", "outcome_probs", "inefficiency_score"],
        dynamic_axes={
            "features": {0: "batch_size"},
            "price_delta": {0: "batch_size"},
            "reversion_prob": {0: "batch_size"},
            "outcome_probs": {0: "batch_size"},
            "inefficiency_score": {0: "batch_size"},
        },
        opset_version=17,
    )

    symlink = output_dir / "lstm_latest.onnx"
    if symlink.exists():
        symlink.unlink()
    symlink.symlink_to(save_path.name)

    logger.info("Exported ONNX model to %s", save_path)
    return str(save_path)

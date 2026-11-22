"""Export PPO actor as ONNX with a strict observation/action contract."""
from __future__ import annotations

import json
from pathlib import Path

from .contracts import ACTION_DIM, OBSERVATION_DIM, observation_contract
from .checkpoint import select_checkpoint


def export_onnx(run: Path, checkpoint_name: str = "latest") -> Path:
    """Runs in regular Python without launching Isaac Sim."""
    import torch
    from rsl_rl.modules import ActorCritic

    run = Path(run).expanduser().resolve()
    checkpoint = select_checkpoint(run, checkpoint_name)
    agent = run / "configs" / "agent.yaml"
    if not agent.is_file():
        raise FileNotFoundError(f"Run missing agent YAML: {agent}")
    from .settings import load_yaml, write_json

    a = load_yaml(agent)
    if a.get("empirical_normalization"):
        raise NotImplementedError("Export of actor with empirical normalization is not yet supported")
    policy_params = {k: v for k, v in a["policy"].items() if k != "class_name"}
    model = ActorCritic(OBSERVATION_DIM, OBSERVATION_DIM, ACTION_DIM, **policy_params).eval()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "model_state_dict" not in saved:
        raise ValueError("Unknown RSL-RL checkpoint layout: no model_state_dict")
    model.load_state_dict(saved["model_state_dict"], strict=True)

    class Inference(torch.nn.Module):
        def __init__(self, actor):
            super().__init__()
            self.actor = actor

        def forward(self, obs):
            return self.actor.act_inference(obs)

    wrapper = Inference(model).eval()
    sample = torch.randn(4, OBSERVATION_DIM)
    dest = run / "export"
    dest.mkdir(exist_ok=True)
    filename = dest / "policy.onnx"
    torch.onnx.export(wrapper, sample, filename, input_names=["obs"], output_names=["delta_q_normalized"],
                      dynamic_axes={"obs": {0: "batch"}, "delta_q_normalized": {0: "batch"}},
                      opset_version=17)
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("Install onnxruntime to verify exported ONNX parity") from exc
    actual = ort.InferenceSession(str(filename), providers=["CPUExecutionProvider"]).run(
        None, {"obs": sample.numpy()})[0]
    expected = wrapper(sample).detach().numpy()
    import numpy as np
    max_error = float(np.max(np.abs(actual - expected)))
    if max_error > 1e-5:
        raise RuntimeError(f"ONNX/PyTorch mismatch: max error {max_error:.3g}")
    snapshot = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    effective = json.loads((run / "experiment.json").read_text(encoding="utf-8"))
    write_json(dest / "deployment_manifest.json", {
        **observation_contract(),
        "checkpoint": checkpoint.name,
        "max_onnx_parity_error": max_error,
        "action_scale_rad": float(effective["policy"]["action_scale_rad"]),
        "nominal_mode": effective["controller"]["mode"],
        "control_runtime_commit": snapshot["git"].get("legged-runtime-cpp"),
        "robot": effective["robot"]["name"],
        "policy_frequency_hz": effective["policy"]["frequency_hz"],
    })
    print(f"Verified ONNX: {filename}, max absolute error={max_error:.3g}")
    return filename

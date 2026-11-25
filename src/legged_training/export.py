"""Export PPO actor as ONNX with a strict observation/action contract."""
from __future__ import annotations

import json
from pathlib import Path

from .contracts import contract_for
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
    effective = json.loads((run / "experiment.json").read_text(encoding="utf-8"))
    contract = contract_for(effective)
    dim = contract["total_dim"]
    import importlib.metadata
    version = importlib.metadata.version("rsl-rl-lib")
    if int(version.split(".")[0]) != 3:
        raise RuntimeError(f"ONNX export requires RSL-RL 3.x, got {version}")
    policy_params = {k: v for k, v in a["policy"].items() if k != "class_name"}
    if a.get("empirical_normalization") is not None:
        for key in ("actor_obs_normalization", "critic_obs_normalization"):
            policy_params.setdefault(key, bool(a["empirical_normalization"]))
    # RSL-RL 3.x constructs ActorCritic from an observation dictionary,
    # observation-group mapping and action count (not v2's integer dimensions).
    template = {"policy": torch.zeros((1, dim), dtype=torch.float32)}
    obs_groups = a.get("obs_groups", {"policy": ["policy"], "critic": ["policy"]})
    model = ActorCritic(template, obs_groups, contract["action_dim"], **policy_params).eval()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "model_state_dict" not in saved:
        raise ValueError("Unknown RSL-RL checkpoint layout: no model_state_dict")
    model.load_state_dict(saved["model_state_dict"], strict=True)

    class Inference(torch.nn.Module):
        def __init__(self, actor):
            super().__init__()
            self.actor = actor

        def forward(self, obs):
            # Direct actor MLP consumes the flattened V1/V2 policy group.
            # This avoids embedding TensorDict operations into the ONNX graph.
            return self.actor.actor(self.actor.actor_obs_normalizer(obs))

    wrapper = Inference(model).eval()
    sample = torch.randn(4, dim)
    dest = run / "export"
    dest.mkdir(exist_ok=True)
    filename = dest / "policy.onnx"
    output_name = "delta_q_dq_normalized" if contract["action_dim"] == 24 else "delta_q_normalized"
    torch.onnx.export(wrapper, sample, filename, input_names=["obs"], output_names=[output_name],
                      dynamic_axes={"obs": {0: "batch"}, output_name: {0: "batch"}},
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
    write_json(dest / "deployment_manifest.json", {
        **contract,
        "normalization_embedded": bool(policy_params.get("actor_obs_normalization", False)),
        "checkpoint": checkpoint.name,
        "max_onnx_parity_error": max_error,
        "action_scale_rad": float(effective["policy"]["action_scale_rad"]),
        "action_scale_rad_s": float(effective["policy"].get("action_scale_rad_s", 0.0)),
        "nominal_mode": effective["controller"]["mode"],
        "control_runtime_commit": snapshot["git"].get("legged-runtime-cpp"),
        "robot": effective["robot"]["name"],
        "policy_frequency_hz": effective["policy"]["frequency_hz"],
    })
    print(f"Verified ONNX: {filename}, max absolute error={max_error:.3g}")
    return filename

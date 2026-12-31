"""Replay only the unresolved initial-state comparison in initialization-protocol.md."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch

from hyperhyperllm import data, networks
from hyperhyperllm.model import decode
from hyperhyperllm.study import DATA, RESULTS, RUNS, save


def compare(reference, candidate):
    """Keep exact, tolerance-based and worst-case errors distinct."""
    error = (reference.double() - candidate.double()).abs()
    if not torch.isfinite(error).all():
        raise ValueError("Nonfinite initial predictions")
    return {"max_abs": error.max().item(), "unequal": int(error.count_nonzero()),
                "outside_tolerance": int((error > 2e-5 + 2e-5 * reference.double().abs()).sum()),
                "total": error.numel()}


def predict(rid, story):
    """Verify the checkpoint and use a fresh forward pass without calling the evaluation cache."""
    net = networks.load(RUNS[rid], step=0)
    weights = net.generate_weights(story[:, :32])[1]
    logits = decode(story[:, :-1], weights)[:, 31:]
    return weights, logits[story[:, 32:] != data.PAD]


@torch.inference_mode()
def main():
    if networks.DEVICE.type != "cpu":
        raise RuntimeError("The audit must run on CPU")
    torch.set_num_threads(1)
    story = torch.tensor(data.load(DATA, "dev")[:1], dtype=torch.long, device="cpu")
    checks = []
    for primary, one, matched in (("01", "04", "03"), ("05", "08", "07"), ("09", "12", "11")):
        weights, logits = predict(primary, story)
        for rid in (one, matched):
            candidate, scores = predict(rid, story)
            changes = int((scores.argmax(-1) != logits.argmax(-1)).sum())
            checks.append({"reference": primary, "control": rid, "weights": compare(weights, candidate),
                               "logits": compare(logits, scores), "top_changes": changes, "targets": len(scores)})
    result = {"device": "cpu", "dtype": str(logits.dtype), "torch": str(torch.__version__),
                  "dev_index": 0, "atol": 2e-5, "rtol": 2e-5, "checks": checks}
    save(RESULTS / "independent-initial-predictions.json", result)
    print(result)


if __name__ == "__main__":
    main()

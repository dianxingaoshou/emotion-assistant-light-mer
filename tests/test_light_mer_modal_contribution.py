from itertools import combinations

import numpy as np
import pytest

from emotion_assistant.light_mer_modal_contribution import (
    AXES, BLOCKS, MODALITIES, VERSION, ModalContributionHead, make_network,
)


def export(net, dims, hidden, estimate_utility):
    return {"version": VERSION, "input_dims": dims, "hidden": hidden, "estimate_utility": estimate_utility,
            "normalization": {name: {"mean": [0.2] * n, "scale": [1.5] * n} for name, n in dims.items()},
            "state_dict": {name: t.tolist() for name, t in net.state_dict().items()}}


@pytest.mark.parametrize("estimate_utility", [False, True])
def test_numpy_and_torch_agree_across_all_observed_input_masks(estimate_utility):
    torch = pytest.importorskip("torch")
    torch.manual_seed(17)
    dims = {name: 5 + i for i, name in enumerate(BLOCKS)}
    net = make_network(dims, hidden=3, estimate_utility=estimate_utility)
    with torch.no_grad():
        if net.contribution is not None:
            net.contribution.bias.uniform_(-2, 2)
            net.contribution.weight.uniform_(-2, 2)
    model = ModalContributionHead(export(net, dims, 3, estimate_utility))
    vectors = {name: np.linspace(-1, 1, dim, dtype=np.float32) for name, dim in dims.items()}
    for count in (1, 2, 3):
        for observed in combinations(MODALITIES, count):
            # Nonzero entries in missing inputs must never affect Torch prediction.
            standardized = {
                name: torch.as_tensor(((value - .2) / 1.5)[None, :]) for name, value in vectors.items()
            }
            mask = torch.as_tensor([[name in observed for name in MODALITIES]])
            with torch.no_grad():
                logits, utility = net(standardized, mask)
                noisy_missing = {name: value if name in (*observed, "fused") else value * 100
                                 for name, value in standardized.items()}
                untouched, _ = net(noisy_missing, mask)
            actual = model.predict({name: vectors[name] for name in (*observed, "fused")}, observed)
            np.testing.assert_allclose(actual["axis_logits"], logits[0].tolist(), atol=1e-6)
            np.testing.assert_allclose(untouched[0].tolist(), logits[0].tolist(), atol=1e-6)
            for name in observed:
                expected = utility[0, MODALITIES.index(name)].tolist()
                np.testing.assert_allclose(list(actual["modality_utility"][name].values()), expected, atol=1e-6)
            assert set(actual["modality_weights"]) == set(observed)
            for axis in AXES:
                assert sum(value[axis] for value in actual["modality_weights"].values()) == pytest.approx(1.0)
            assert sum(actual["scores"].values()) == pytest.approx(1.0)
    assert model.predict({}, ())["label"] is None
    with pytest.raises(ValueError, match="observed modalities"):
        model.predict(vectors, ("text",))

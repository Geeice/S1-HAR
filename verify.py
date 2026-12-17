"""Recompute main and exhaustive-panel paired differences without training."""

from pathlib import Path
import csv, json
from collections import defaultdict
import numpy as np

root = Path(__file__).resolve().parent
results = root / "results"
with (results / "subject_results.csv").open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
data = json.loads((root / "S1_plot_data.json").read_text())
external = json.loads((results / "external.json").read_text())
references = ["decoupled_confidence", "no_shared", "direct_readout"]
expected = {
    "DSADS": (1.014, 1.071, 1.207, 4.147, 1.257),
    "PAMAP2": (1.556, 1.350, 1.350, 3.656, 0.378),
    "REALDISP": (4.675, 4.834, 3.768, 5.558, -0.041),
}
for ds, methods in external.items():
    name = ds.split("_")[0].upper()
    first = methods["shared_dynamic"]["majority"]["mean"] - max(
        v["majority"]["mean"] for m, v in methods.items() if m != "shared_dynamic"
    )
    scores = defaultdict(dict)
    for row in rows:
        if (
            row["dataset"] == ds
            and row["part"] in ("main", "combinations")
            and row["method"] in references + ["shared_dynamic"]
        ):
            key = (row["part"], row["method"], int(row["subject"]))
            scores[key][int(row["seed"])] = float(row["majority"])

    def difference(panel, ref):
        paired = []
        for sub in range(10 if name == "REALDISP" else 8):
            model = scores[panel, "shared_dynamic", sub]
            baseline = scores[panel, ref, sub]
            assert set(model) == set(baseline) == {20261015, 20261016, 20261017}
            paired.append(np.mean([model[i] - baseline[i] for i in model]))
        return np.array(paired)

    main, shared, fusion = [difference("main", m) for m in references]
    full = difference("combinations", references[0])
    assert np.all(shared > 0)
    assert np.allclose(shared, data[name]["gains"]["no_shared"][1])
    assert np.allclose(fusion, data[name]["gains"]["direct_readout"][1])
    for model, curve in data[name]["curves"].items():
        assert np.isclose(
            np.mean(curve["mean"][4:]), methods[model]["majority"]["mean"]
        )
    for matrix in data[name]["confusion"].values():
        assert np.allclose(np.sum(matrix, axis=1), 100.0)
    values = np.round(
        [first, main.mean(), full.mean(), shared.mean(), fusion.mean()], 3
    )
    assert np.allclose(values, expected[name])
    print(name, values)
print(
    "Verified: single seed, main panel, exhaustive panel, shared branch, base fusion (pp)."
)

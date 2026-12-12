"""Every public loader returns validated arrays that match the raw source."""

import numpy as np
import pytest

from survopt.data import DATASETS, load_dataset

# Expected (n, p, number of events) after each loader's documented processing.
EXPECTED = {
    "gbsg2": (686, 9, 299),
    "whas500": (500, 14, 215),
    "veterans": (137, 8, 128),
    "rossi": (432, 7, 114),
}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_loader_shapes_and_types(name):
    data = load_dataset(name)
    n, p, n_events = EXPECTED[name]
    assert data.X.shape == (n, p)
    assert len(data.feature_names) == p
    assert data.time.dtype == np.float64 and data.event.dtype == np.bool_
    assert np.all(data.time > 0) and np.all(np.isfinite(data.X))
    assert int(data.event.sum()) == n_events


def test_flchain_exclusions_are_counted():
    data = load_dataset("flchain")
    # 7874 raw rows; 1350 missing creatinine and 3 with futime == 0 (disjoint or not,
    # the loader reports exactly how many rows it removed).
    assert data.n_samples + data.n_excluded == 7874
    assert data.n_excluded >= 1350
    assert "chapter" not in " ".join(data.feature_names)


def test_unknown_dataset_name_raises():
    with pytest.raises(KeyError, match="unknown dataset"):
        load_dataset("not-a-dataset")


def test_registry_lists_all_loaders():
    assert set(DATASETS) == {"gbsg2", "whas500", "veterans", "flchain", "rossi"}

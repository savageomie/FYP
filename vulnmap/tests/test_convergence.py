"""Tests for vulnmap.convergence (polygenic convergence bias)."""

import numpy as np
import pandas as pd
import pytest

from vulnmap.convergence import (
    GeneSampler,
    convergence_curve,
    decompose_pair_similarity,
    expression_gradients,
    gradient_partial_similarity,
    run_convergence_analysis,
    zscore_genes,
)


@pytest.fixture(scope="module")
def gradient_expression():
    """Toy regions x genes matrix with one strong shared spatial gradient."""
    rng = np.random.default_rng(0)
    n_regions, n_genes = 60, 2000
    gradient = np.linspace(-1, 1, n_regions)
    loadings = rng.normal(0.4, 0.3, n_genes)
    noise = rng.normal(0, 1, (n_regions, n_genes))
    x = gradient[:, None] * loadings[None, :] * 3 + noise
    genes = [f"G{i}" for i in range(n_genes)]
    return pd.DataFrame(x, index=[f"R{i}" for i in range(n_regions)], columns=genes)


def test_gradient_recovered(gradient_expression):
    pcs, load, evr = expression_gradients(gradient_expression, 2)
    r = np.corrcoef(pcs["PC1"], np.linspace(-1, 1, 60))[0, 1]
    assert abs(r) > 0.95
    assert evr[0] > evr[1]


def test_convergence_increases_with_size(gradient_expression):
    curve = convergence_curve(gradient_expression, sizes=(5, 50, 400), n_draws=60)
    assert curve["r_pair_mean"].is_monotonic_increasing
    assert curve["r_pc1_mean"].iloc[-1] > 0.9  # large random sets ~ gradient


def test_random_sets_show_no_excess(gradient_expression):
    z = zscore_genes(gradient_expression).values
    s = GeneSampler(gradient_expression.columns, seed=1)
    rng = np.random.default_rng(3)
    a = rng.choice(2000, 300, replace=False)
    b = rng.choice(np.setdiff1d(np.arange(2000), a), 300, replace=False)
    res = decompose_pair_similarity(z, a, b, s, n_draws=200)
    assert res["r_obs"] > 0.8               # convergence: high raw similarity ...
    assert abs(res["r_excess"]) < 0.1        # ... but no excess over the null
    assert res["p_excess"] > 0.05


def test_shared_signal_detected(gradient_expression):
    """Two sets sharing a specific non-gradient pattern should show excess."""
    df = gradient_expression.copy()
    rng = np.random.default_rng(5)
    pattern = rng.normal(0, 1, 60)
    a = np.arange(0, 40)
    b = np.arange(40, 80)
    df.iloc[:, np.r_[a, b]] += pattern[:, None] * 4
    z = zscore_genes(df).values
    s = GeneSampler(df.columns, seed=2)
    res = decompose_pair_similarity(z, a, b, s, n_draws=200)
    assert res["r_excess"] > 0 and res["z_excess"] > 3 and res["p_excess"] < 0.05


def test_overlap_accounted(gradient_expression):
    z = zscore_genes(gradient_expression).values
    s = GeneSampler(gradient_expression.columns, seed=4)
    a = np.arange(0, 30)
    b = np.arange(10, 40)  # 20 shared genes
    res = decompose_pair_similarity(z, a, b, s, n_draws=200)
    assert res["n_shared"] == 20
    assert res["r_null_overlap"] > res["r_null_generic"]


def test_gradient_matched_sampler_preserves_strata(gradient_expression):
    _, load, _ = expression_gradients(gradient_expression, 1)
    s = GeneSampler(gradient_expression.columns, pc1_loading=load["PC1"], seed=0)
    template = np.argsort(load["PC1"].values)[-50:]  # top-loading genes
    draws = s.sample(template, 20, mode="gradient")
    assert draws.shape == (20, 50)
    assert np.all(s.bins[draws] == s.bins[template].max())


def test_partial_similarity_removes_gradient(gradient_expression):
    pcs, _, _ = expression_gradients(gradient_expression, 1)
    z = zscore_genes(gradient_expression)
    maps = pd.DataFrame({
        "A": z.iloc[:, :300].mean(1), "B": z.iloc[:, 300:600].mean(1)
    }).T
    raw = np.corrcoef(maps.values)[0, 1]
    part = gradient_partial_similarity(maps, pcs).loc["A", "B"]
    assert raw > 0.8 and abs(part) < raw - 0.3


def test_pipeline_writes_outputs(gradient_expression, tmp_path):
    sets = {
        "d1": list(gradient_expression.columns[:40]),
        "d2": list(gradient_expression.columns[30:90]),
        "d3": list(gradient_expression.columns[500:520]),
    }
    res = run_convergence_analysis(
        gradient_expression, sets, n_draws=50, output_dir=tmp_path
    )
    assert len(res["pairs"]) == 3 * 2  # 3 pairs x 2 nulls
    assert (tmp_path / "convergence_pairs.csv").exists()
    assert set(res["pairs"]["null"]) == {"naive", "gradient_matched"}


def test_joint_overlap_keeps_shared_sets_identical():
    from vulnmap.convergence import evaluate_joint_overlap

    rng = np.random.default_rng(19)
    genes = [f"g{i}" for i in range(18)]
    expression = pd.DataFrame(rng.normal(size=(12, len(genes))), columns=genes)
    gene_sets = {name: genes[:10] for name in ("a", "b", "c")}
    categories = {"a": "psychiatric", "b": "psychiatric", "c": "neurodegenerative"}
    result = evaluate_joint_overlap(expression, gene_sets, categories, n_draws=40)
    assert np.isclose(result["delta_obs"], 0)
    assert np.isclose(result["null_mean"], 0)
    assert result["p_value"] == 1

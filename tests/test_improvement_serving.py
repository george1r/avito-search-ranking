"""Check the frozen release, packed order and temporal cache compatibility."""
import json
from shutil import copytree

import pandas as pd
import pytest

from src import deliver_champion
from src.improvement_models import compatible_recipe
from src.improvement_submission import compare_top10
from src.paths import ROOT


def test_release_checks_all_seven_models():
    _, setting, fitted, checks, release = deliver_champion.load_release()
    assert release["reference_stepik_ndcg_at_10"] == 0.29841544
    assert setting == checks["selected"]
    assert {family: len(members) for family, members in fitted.items()} == {
        "cat_ir": 3,
        "cat_weighted": 3,
        "yeti": 1,
    }


def test_release_rejects_changed_feature_manifest(tmp_path, monkeypatch):
    bank = copytree(deliver_champion.BANK, tmp_path / "models")
    monkeypatch.setattr(deliver_champion, "BANK", bank)
    manifest = bank / "d8" / "cat_ir_s271" / "manifest.json"
    data = json.loads(manifest.read_text())
    data["columns"][0], data["columns"][1] = data["columns"][1], data["columns"][0]
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="SHA-256 mismatch.*cat_ir_s271"):
        deliver_champion.load_release()


def test_churn_counts_order_and_membership_separately_with_lexical_ties():
    old = pd.DataFrame([("large", str(i), 30. - i) for i in range(11)] +
                       [("small", "2", 1.), ("small", "10", 1.)],
                       columns=["search_id", "item_id", "score"])
    new = old.copy()
    new.loc[(new.search_id == "large") & (new.item_id == "10"), "score"] = 100
    new.loc[(new.search_id == "small") & (new.item_id == "2"), "score"] = 2
    result = compare_top10(old, new.sample(frac=1, random_state=1))
    assert result["changed_order_share"] == 1
    assert result["changed_membership_share"] == .5
    assert result["mean_retained_share"] == .95
    assert result["positions"] == 12


def test_cache_hash_exception_is_limited_to_unmasked_unchanged_inputs():
    old, new = json.loads((ROOT / "configs/improvement_cache_compatibility.json").read_text())["old_and_new"]
    natural = dict(code_sha256=old, masked=False, features_sha256="features")
    current = dict(natural, code_sha256=new)
    assert compatible_recipe(natural, current, training=False)
    assert not compatible_recipe(natural, dict(current, features_sha256="different"), training=False)
    assert not compatible_recipe(dict(natural, masked=True), dict(current, masked=True), training=False)
    fit = dict(inputs={"src/improvement_models.py": old}, training_days=[0])
    new_fit = dict(fit, inputs={"src/improvement_models.py": new})
    assert compatible_recipe(fit, new_fit, training=True)
    assert not compatible_recipe(fit, dict(new_fit, training_days=[0, 1]), training=True)

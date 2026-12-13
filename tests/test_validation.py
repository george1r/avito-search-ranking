import pandas as pd
import pytest
import src.validation as validation
from src.history import prior


def test_purge_and_final_train(tmp_path,monkeypatch):
    for d in range(5): (tmp_path/"train"/f"day={d}").mkdir(parents=True)
    monkeypatch.setattr(validation,"CACHE",tmp_path)
    assert validation.training_days(2)==[0]
    assert validation.training_days(4)==[0,1,2]
    assert validation.training_days(8)==list(range(5))
    with pytest.raises(ValueError): prior(4,3)


def test_equal_score_neighbors_and_complete_groups(tmp_path,monkeypatch):
    d=tmp_path/"features"
    d.mkdir()
    frame=pd.DataFrame(dict(search_id=["x"]*4+["y"]*2,item_id=list("abcdef"),
                            pctr=[.8,.4,.4,.1,.2,.2],target=[1,0,0,0,0,0],
                            ctx_p_prev=[None,.4,0,.3,None,0],ctx_p_next=[.4,0,.3,None,0,None]))
    frame.to_parquet(d/"00.parquet",index=False)
    monkeypatch.setattr(validation,"CACHE",tmp_path)
    out=validation.load_day(0,["search_id","item_id","ctx_p_prev","ctx_p_next"],positive_only=True)
    assert out.search_id.tolist()==["x"]*4
    assert out.ctx_p_prev.tolist()==[0,.4,.4,.3]
    assert out.ctx_p_next.tolist()==[.4,.3,.3,0]


def test_retrieval_join_matches_both_keys_despite_different_physical_order(tmp_path, monkeypatch):
    base = pd.DataFrame({"search_id": ["b", "a", "a"], "item_id": ["01", "2", "01"],
                         "ctx_size": [1, 2, 2]})
    retrieval = pd.DataFrame({"search_id": ["a", "a", "b"], "item_id": ["01", "2", "01"],
                              "ir_bm25": [3.0, 7.0, 11.0]})
    for folder, frame in (("features", base), ("ir", retrieval)):
        (tmp_path / folder).mkdir()
        frame.to_parquet(tmp_path / folder / "00.parquet", index=False)
    monkeypatch.setattr(validation, "CACHE", tmp_path)
    joined = validation.load_day(0, ["search_id", "item_id", "ctx_size", "ir_bm25"])
    assert list(joined.itertuples(index=False, name=None)) == [
        ("a", "01", 2, 3.0), ("a", "2", 2, 7.0), ("b", "01", 1, 11.0)]

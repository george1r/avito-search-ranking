import numpy as np
import pandas as pd
from src.features import RAW_FEATURES, feature_block, text_pair, TEXT
from src.retrieval import relevance


def example():
    return pd.DataFrame([{**dict.fromkeys(RAW_FEATURES,0),"day":0,"target":int(i==0),
                          "search_id":s,"item_id":str(i),"query":"Ёлка 10","title":title,"pctr":p}
                         for i,(s,title,p) in enumerate([("a","елка 10",.8),("a","ель",.3),("b","",0.)])])


def test_candidate_context_is_local_and_label_free():
    frame=example()
    expected=feature_block(frame.iloc[:2])
    got=feature_block(frame.assign(target=3)).iloc[:2]
    pd.testing.assert_frame_equal(expected.drop(columns="target"),got.drop(columns="target"))
    assert not np.isinf(got.select_dtypes("number")).any().any()


def test_text_normalization_and_missing():
    a=dict(zip(TEXT,text_pair("Ёлка 10","[скрыто] елка 10")))
    assert a["exact"] and a["num_match"]==1 and a["t_redacted"]
    assert text_pair("","")[TEXT.index("coverage")]==0


def test_retrieval_permutation_and_missing():
    titles=["Мотор 150","Мотор 50","","Мотор 150"]
    expected=relevance("мотор 150",titles)
    np.testing.assert_allclose(relevance("мотор 150",titles[::-1])[::-1],expected)
    assert expected[0,0]>expected[1,0] and np.isfinite(expected).all()

import base64
import zlib
import numpy as np
import pandas as pd
import pytest
from src.features import KEY
from src.submission import align,verify_top10


def test_align_preserves_keys_and_catches_missing():
    sample=pd.DataFrame({"search_id":["001","001"],"item_id":["2","10"]})
    predictions=sample.iloc[::-1].assign(score=[.5,.5])
    result=align(sample,predictions)
    assert result[KEY].equals(sample)
    with pytest.raises(ValueError): align(sample,predictions.assign(item_id=["2","03"]))
    with pytest.raises(ValueError): align(sample,predictions.assign(score=[1,np.nan]))
    with pytest.raises(ValueError): align(sample,predictions.assign(item_id="2"))


def test_decoded_order_and_corruption():
    frame=pd.DataFrame({"search_id":["2","001","001"],"item_id":["001","2","10"],"score":[0,.5,.5]})
    header="BOOTCAMP-TOP10-1\nfingerprint\n"
    def payload(ix): return header+base64.b64encode(zlib.compress(bytes(ix))).decode()
    assert verify_top10(frame,payload([0,1,0]),payload([0,0,0]))["verified_positions"]==3
    with pytest.raises(ValueError): verify_top10(frame,payload([1,0,0]),payload([0,0,0]))

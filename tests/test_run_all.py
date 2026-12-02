import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from make_tables import NAMES  # noqa: E402
from run_all import publish  # noqa: E402


def test_publish_leaves_only_tables_and_keeps_work_if_incomplete(tmp_path):
    work, results = tmp_path / "r_work", tmp_path / "r"
    (work / "tables").mkdir(parents=True)
    for n in list(NAMES.values())[:-1]:
        pd.DataFrame({"a": [1]}).to_csv(work / "tables" / f"{n}.csv", index=False)
    with pytest.raises(SystemExit):
        publish(str(work), str(results))
    assert work.exists() and not results.exists()
    pd.DataFrame({"a": [1]}).to_csv(work / "tables" / f"{NAMES[10]}.csv", index=False)
    publish(str(work), str(results))
    assert not work.exists() and sorted(os.listdir(results)) == sorted(n + ".csv" for n in NAMES.values())

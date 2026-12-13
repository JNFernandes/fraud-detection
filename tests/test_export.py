"""Docker serves an exported model folder: it must load and answer like the champion."""

import mlflow
from conftest import make_dataset
from test_models import with_frauds_in_every_split

from fraud_detection.api import ExportedModel
from fraud_detection.models import FraudModel, LightGBMModel, load_split


def test_exported_folder_serves_the_model(tmp_path):
    splits = make_dataset(tmp_path, with_frauds_in_every_split).run()
    m = LightGBMModel("tiny", {"n_estimators": 20, "min_child_samples": 1})
    m.fit(splits)
    folder = tmp_path / "models" / "champion"
    mlflow.pyfunc.save_model(
        folder, python_model=FraudModel(m.estimator, m.calibrator, m.features, m.alert_cost)
    )
    (folder / "VERSION").write_text("7")

    holder = ExportedModel(folder)
    assert holder.refresh(force=True)
    assert not holder.refresh()  # a folder never changes on its own
    X, y, amount = load_split(splits.test)
    out, version = holder.predict(X.assign(amt=amount))
    assert version == "7"
    assert out.alert[y.to_numpy() == 1].all()
    assert holder.model.unwrap_python_model().explain(X.head(2).assign(amt=amount.head(2)))

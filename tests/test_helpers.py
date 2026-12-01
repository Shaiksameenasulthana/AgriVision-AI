from io import BytesIO
from PIL import Image
from agrivision.ml.predict import prepare_image, predict_image
import numpy as np

class DummyModel:
    def predict(self, batch, verbose=0):
        assert batch.shape == (1, 224, 224, 3)
        return np.array([[0.1, 0.9]])

def test_prepare_image_rgb_and_shape():
    image = Image.new("RGB", (80, 40), "green")
    batch = prepare_image(image, 224)
    assert batch.shape == (1, 224, 224, 3)
    assert batch.dtype == np.float32

def test_prediction_confidence_and_labels():
    result = predict_image(DummyModel(), Image.new("RGB", (30, 30)), ["healthy", "disease"])
    assert result["top_class"] == "disease"
    assert result["predicted_class"] == "disease"
    assert result["is_confident"] is True

def test_uncertain_prediction_is_not_forced():
    class LowConfidenceModel:
        def predict(self, batch, verbose=0): return np.array([[0.51, 0.49]])
    result = predict_image(LowConfidenceModel(), Image.new("RGB", (30, 30)), ["a", "b"], confidence_threshold=0.6)
    assert result["predicted_class"] == "Uncertain"

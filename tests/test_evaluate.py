import unittest

import numpy as np

from src.evaluate import collect_predictions


class FakeLabels:

    def __init__(self, values):
        self.values = np.asarray(values)

    def numpy(self):
        return self.values


class FakeModel:

    def __init__(self, predictions):
        self.predictions = iter(predictions)

    def predict(self, images, verbose=0):
        return next(self.predictions)


class TestCollectPredictions(unittest.TestCase):

    def test_labels_and_probabilities_are_one_dimensional(self):

        dataset = [
            (None, FakeLabels([[0], [1]])),
            (None, FakeLabels([[1]])),
        ]

        model = FakeModel([
            np.array([[0.10], [0.90]]),
            np.array([[0.80]]),
        ])

        y_true, y_prob = collect_predictions(
            model,
            dataset,
        )

        np.testing.assert_array_equal(
            y_true,
            np.array([0, 1, 1]),
        )

        np.testing.assert_allclose(
            y_prob,
            np.array([0.10, 0.90, 0.80]),
        )

        self.assertEqual(y_true.ndim, 1)
        self.assertEqual(y_prob.ndim, 1)
        self.assertEqual(len(y_true), len(y_prob))

    def test_empty_dataset_is_rejected(self):

        model = FakeModel([])

        with self.assertRaisesRegex(
            ValueError,
            "evaluation dataset is empty",
        ):
            collect_predictions(model, [])

    def test_non_finite_predictions_are_rejected(self):

        dataset = [
            (None, FakeLabels([[0], [1]])),
        ]

        model = FakeModel([
            np.array([[0.10], [np.nan]]),
        ])

        with self.assertRaisesRegex(
            ValueError,
            "non-finite values",
        ):
            collect_predictions(model, dataset)

    def test_out_of_range_predictions_are_rejected(self):

        dataset = [
            (None, FakeLabels([[0], [1]])),
        ]

        model = FakeModel([
            np.array([[-0.10], [1.10]]),
        ])

        with self.assertRaisesRegex(
            ValueError,
            "outside the \\[0, 1\\] range",
        ):
            collect_predictions(model, dataset)


if __name__ == "__main__":
    unittest.main()
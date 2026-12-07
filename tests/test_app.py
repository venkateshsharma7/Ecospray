import io
import unittest

import cv2
import numpy as np

import app as ecospray


def bgr_from_hsv(hsv_colour):
    pixel = np.uint8([[hsv_colour]])
    return tuple(int(value) for value in cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0])


class EcoSprayTests(unittest.TestCase):
    def setUp(self):
        ecospray.app.config.update(TESTING=True)
        ecospray.REQUIRE_MONGO = False
        ecospray.use_mongo = False
        ecospray.collection = None
        ecospray.in_memory_data.clear()
        self.client = ecospray.app.test_client()

    def test_analysis_uses_leaf_area_and_non_overlapping_damage(self):
        # A black background must not be mistaken for chewing damage. The black
        # circle inside the saturated leaf should be measured as a hole.
        image = np.zeros((120, 120, 3), dtype=np.uint8)
        image[20:100, 20:100] = bgr_from_hsv((60, 220, 200))  # green leaf
        cv2.circle(image, (45, 45), 8, (0, 0, 0), -1)
        cv2.circle(image, (65, 60), 8, bgr_from_hsv((30, 220, 220)), -1)
        cv2.circle(image, (78, 78), 8, bgr_from_hsv((10, 220, 120)), -1)

        result = ecospray.analyze_pest_damage(image)

        self.assertGreater(result['total_area'], 0)
        self.assertGreater(result['chewing_damage_pct'], 0)
        self.assertGreater(result['sucking_damage_pct'], 0)
        self.assertGreater(result['discoloration_pct'], 0)
        self.assertLessEqual(result['severity'], 100)
        self.assertLessEqual(result['infected_area'], result['total_area'])

    def test_analysis_rejects_image_without_a_leaf_region(self):
        image = np.full((80, 80, 3), 255, dtype=np.uint8)
        result = ecospray.analyze_pest_damage(image)
        self.assertEqual(result['total_area'], 0)
        self.assertEqual(result['severity'], 0)

    def test_invalid_area_returns_a_client_error(self):
        image = np.full((20, 20, 3), 255, dtype=np.uint8)
        ok, encoded = cv2.imencode('.png', image)
        self.assertTrue(ok)

        response = self.client.post(
            '/upload',
            data={'area': 'not-a-number', 'image': (io.BytesIO(encoded.tobytes()), 'leaf.png')},
            content_type='multipart/form-data',
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn('area must be a number', response.get_json()['error'])

    def test_upload_rejects_photo_without_a_leaf(self):
        image = np.full((80, 80, 3), 255, dtype=np.uint8)
        ok, encoded = cv2.imencode('.png', image)
        self.assertTrue(ok)

        response = self.client.post(
            '/upload',
            data={'image': (io.BytesIO(encoded.tobytes()), 'white.png')},
            content_type='multipart/form-data',
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn('No leaf-like region', response.get_json()['error'])

    def test_recommendation_rejects_invalid_area(self):
        response = self.client.get('/pesticide-recommendation?area=Infinity')
        self.assertEqual(response.status_code, 400)

    def test_debug_route_is_disabled_by_default(self):
        response = self.client.get('/_debug_ssl')
        self.assertEqual(response.status_code, 404)

    def test_missing_ml_checkpoint_uses_fallback(self):
        original_path = ecospray.ML_MODEL_PATH
        try:
            ecospray.ML_MODEL_PATH = 'missing-checkpoint.pt'
            ecospray.ml_classifier = None
            ecospray.ml_model_load_attempted = False
            image = np.full((20, 20, 3), 255, dtype=np.uint8)
            self.assertIsNone(ecospray.predict_with_disease_model(image))
        finally:
            ecospray.ML_MODEL_PATH = original_path


if __name__ == '__main__':
    unittest.main()

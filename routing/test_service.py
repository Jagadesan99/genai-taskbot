import os
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from service import app, suggest
from benchmark import choose_threshold, ranked


class RoutingTests(TestCase):
    def test_margin_and_threshold(self):
        _, gaps = ranked(np.array([[1, 1, 0], [1, 3, 4]]))
        np.testing.assert_equal(gaps, [0, 1])
        self.assertEqual(choose_threshold(np.repeat(gaps, 100),
                                         np.repeat([False, True], 100)), .02)

    def test_drafts(self):
        ctx = {"declined": "card rejected"}
        for bad in ['{}', 'junk', '{"intent":"other","quote":"card"}',
                    '{"intent":"declined","quote":"fake"}']:
            self.assertIsNone(suggest(lambda _: bad, "my card", ctx))
        self.assertEqual(suggest(lambda _: '{"intent":"declined","quote":"card"}',
                                 "my card", ctx)["intent"], "declined")

    @patch.dict(os.environ, {"OLLAMA_MODEL": ""})
    def test_api_and_review_fallback(self):
        with TestClient(app) as client:
            def post(text):
                return client.post("/route", json={"text": text})
            self.assertEqual(post(" ").status_code, 422)
            self.assertEqual(post("🧊🧊🧊").json()["route"], "review")
            self.assertEqual(len(post("Where is my card?").json()["candidates"]), 3)
            app.state.router.cutoff = 100

            def offline(context):
                self.assertEqual(len(context["examples"]), 3)
                raise TimeoutError()

            app.state.router.generate = offline
            result = post("I can't pay with my card").json()
            self.assertIsNone(result["draft"])
            self.assertEqual(result["route"], "review")

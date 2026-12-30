import os
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app as server
from utils.preprocessing import clean_text, to_model_input

ARTICLE = "The committee agreed on Tuesday to send the budget back to members for another review. " * 20


@pytest.fixture(scope="module")
def client():
    with TestClient(server.app) as c:
        yield c


def test_input_uses_the_length_the_model_was_trained_on(client):
    padded = to_model_input(server.tokenizer, [ARTICLE], server.model.input_shape[1])
    assert padded.shape == (1, 200)
    assert np.count_nonzero(padded) == 200  # nothing cut short at 50 words


@pytest.mark.parametrize("text, expected", [
    ("WASHINGTON (Reuters) - The vote passed.", "the vote passed"),
    ("CHARLOTTE, North Carolina - The vote passed.", "the vote passed"),
    ("The vote passed. Featured image via Getty Images", "the vote passed"),
    ("The vote passed. pic.twitter.com/abc https://t.co/x", "the vote passed"),
    ("The vote - held on Tuesday - passed.", "the vote held on tuesday passed"),
])
def test_publisher_marks_are_removed(text, expected):
    assert clean_text(text) == expected


@pytest.mark.parametrize("before, after", [
    ("WASHINGTON (Reuters) - ", ""), ("", " Featured image via Getty Images"),
])
def test_publisher_marks_cannot_change_the_answer(client, before, after):
    def ask(text):
        body = client.post("/predict", json={"text": text}).json()
        return body["prediction"], body["confidence"]
    assert ask(before + ARTICLE + after) == ask(ARTICLE)


def test_prediction_and_explanation_use_the_same_score(client):
    body = client.post("/predict", json={"text": ARTICLE}).json()
    fake, real = server.explainer.predict_proba([clean_text(ARTICLE)])[0]
    assert body["prediction"] == ("REAL" if real >= 0.5 else "FAKE")
    assert body["confidence"] == pytest.approx(max(fake, real) * 100, abs=0.02)
    assert body["explanation"]


@pytest.mark.parametrize("text", ["   ", "Senate passes budget bill"])
def test_empty_or_short_text_is_rejected(client, text):
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 400
    assert response.json()["detail"]

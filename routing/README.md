# Which banking messages need a person?

A standalone FastAPI router for the step before a chatbot answers. "Where is my card?" can mean a missing delivery or a request for a delivery estimate. The wrong automated handoff is worse than showing a reviewer three candidates.

## Reproduce

Use Python 3.12 in a fresh environment from this directory. No API key is required. The first run caches checksum-verified splits from [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data), Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807), 2020.

~~~sh
python -m pip install -r requirements.txt
python benchmark.py
python -m unittest -v
python -m uvicorn service:app
~~~

In another terminal, try a fictional example or open http://127.0.0.1:8000/docs.

~~~sh
curl -X POST http://127.0.0.1:8000/route -H 'Content-Type: application/json' -d '{"text":"My top up is still pending"}'
~~~

## Decision and evidence

I lowercased text, collapsed punctuation and whitespace for duplicate detection, and kept original text for feature extraction. The 10,003 training messages yielded 7,977 fit and 1,995 validation rows. Of 3,080 official test rows, 25 matched normalized training messages. Scores below exclude those 25, so comparisons with leaderboard scores would be misleading.

| Test measure | Result |
|---|---:|
| Word unigram + bigram LinearSVC macro F1 | 0.8883 |
| Add character n-grams of length 3 to 5 | 0.9067 |
| Correct intent within top three | 96.92% |
| Automatically routed at margin 0.36 | 2,693 / 3,055 |
| Errors among those routed | 107 |
| Routed accuracy | 96.03% |
| Sent for review | 362 |

The margin is the difference between the largest two decision scores. The original 90% validation goal accepted every message, so I raised the goal to 95% to explore selective routing. The threshold is the smallest qualifying validation grid point. The original run had already exposed test performance, so this is an exploratory benchmark. A new time slice would be needed before making a service commitment.

At 0.50 the queue grows to 484 while routing errors fall to 79. This trades 122 extra reviews for 28 fewer errors assuming reviewers resolve each case. See [results.json](results.json) for the sweep and frequent confusions.

## Optional reviewer draft

With a local Ollama model installed and running, set OLLAMA_MODEL to its model tag before starting the server. Only borderline messages enter this path. The router retrieves the closest training example within each candidate intent using the two TF-IDF feature sets. It sends those examples and the message to localhost for a JSON suggestion. A Pydantic schema, intent allowlist and verbatim source check reject invalid drafts. On timeout or malformed output the review route stands. The API never executes payment actions.

Tests exercise the contract with simulated responses. The scores above measure only the classifier. A quote can be verbatim yet irrelevant. Before enabling suggestions, compare blinded reviewer accuracy and handling time with and without drafts. This closed-set dataset does not test novel requests or changing topics. Use only fictional inputs for the demo.

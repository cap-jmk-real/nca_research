import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from extract_llamacpp_gen import parse_completion
vocab = {"a": 1, "b": 2, "c": 3}
resp = {"completion_probabilities": [{"token": "a", "logprob": -0.2, "top_logprobs": [{"token": "a", "logprob": -0.2}, {"token": "b", "logprob": -2.0}]}]}
ids, ti, tl, tlp = parse_completion(resp, vocab.get, 4)
assert ids == [1] and ti[0][:2] == [1, 2] and tl[0][2] == -30.0 and tlp == [-0.2]; print("parse ok")

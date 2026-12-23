# Third-party code adapted into this release

| Our file | Adapted from | Licence | Source |
|--|--|--|--|
| `inputs/tools/node_miner_client.py` | gliner2 2.0.0: `gliner2/api_client.py` (the `gliner-2` request and its errors), `gliner2/inference/chunking.py` (word windows and the merge of their results), `gliner2/inference/overlap.py` (overlap resolution), `gliner2/processing/word_splitter.py` (the whitespace word splitter) | Apache-2.0 | https://github.com/fastino-ai/GLiNER2 |

The licence is in `licences/gliner2-2.0.0/LICENSE`. Changes from the original are listed at the top of
`node_miner_client.py`: the request sent with the standard library through our vetted, pinned sender instead of a
`requests` session; each request counted under the job's cap of model calls; only the entity and relation calls.
The gliner2 package itself is not installed.

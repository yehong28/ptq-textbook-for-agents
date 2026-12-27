# PTQ textbook for agents

**[Start with AGENTS.md](AGENTS.md)** and open one topic. Each topic gives the central idea, a way to tell competing explanations apart and citations to the relevant parts of the papers.

For a method or paper ID, run `python lookup.py "QuIP#"` or `python lookup.py 2402.02750`. Narrow a cross-listed method with `python lookup.py GPTQ --topic calibration`. Search uses Python 3.10+ and its standard library.

The paper lists provide search cues. The core files give claims with source locators. The numerical probes use synthetic inputs. With NumPy installed, run one with `python checks/cache.py` or check all links, lookups and probes with `python verify.py --numerics`.

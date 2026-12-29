# Dataset acquisition

Download the original ISOT Fake News Dataset from the [University of Victoria ISOT page](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/). Extract `Fake.csv` and `True.csv` into this directory, then run `python -m src.reliability_train --data-dir data` from the project root. This experiment uses the full cleaned collection rather than a 3,000-per-class sample.

The [dataset description](https://onlineacademiccommunity.uvic.ca/isot/wp-content/uploads/sites/7295/2023/02/ISOT_Fake_News_Dataset_ReadMe.pdf) says it combines Reuters articles with articles from sites characterized as unreliable, primarily from 2016–2017. The publisher does not state a clear reuse license on that page. The raw articles are therefore excluded from this repository. Verify your rights before redistributing any dataset content. The trained model is a derived artifact; hosting terms should be reviewed before public release.

`external_claims.jsonl` contains 32 short, original paraphrases of source-linked claims across Indian and global topics. Each row records a headline, short article, label, topic, year, verifier, evidence URL and split. Matched Real/Fake pairs stay in the same split: 16 validation examples, 14 reserved test examples and two WHO historical diagnostics. The collection is deliberately small and includes visual-provenance cases that text alone cannot settle. It is an audit set, not a comprehensive factuality benchmark. Evidence URLs and exact wording should be reviewed again before academic submission.

# Second reliability experiment

The new workflow downloads two hash-pinned research collections into a local cache using `src/robust_data.py`: [BharatGather](https://huggingface.co/datasets/l3cube-pune/BharatGather) for native Indian Fact/Claim examples and [Zenodo 22068587](https://zenodo.org/records/22068587) for a reserved 184-article final test. Both records state CC BY 4.0. Raw third-party news text is not committed. Synthetic and LLM-extracted BharatGather records are excluded. The 32 entries in `external_claims.jsonl` were inspected in the earlier study and are development diagnostics now. The hand-written, source-linked pairs in `development_challenges.jsonl` are diagnostics only and never used for training or final model selection. See `docs/dataset_provenance.md` for label and license limitations.


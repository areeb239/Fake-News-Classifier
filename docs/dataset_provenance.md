# Dataset provenance and compatibility

This is an English text-classification experiment, not a fact-verification corpus. Raw third-party articles are downloaded into a local cache and are **not** republished in this repository. `src/robust_data.py` pins the byte hashes used for the experiment.

The BharatGather download is pinned to repository revision `8ef4f2ff27a53420e5ae66e4f634acd9be9dd91e`; the Zenodo download is pinned to record `22068587`. Hash mismatches stop execution rather than silently changing the study.

The locally used ISOT CSVs had SHA-256 hashes `bebf8bcfe95678bf2c732bf413a2ce5f621af0102c82bf08083b2e5d3c693d0c` (`Fake.csv`) and `ba0844414a65dc6ae7402b8eee5306da24b6b56488d6767135af466c7dcb2775` (`True.csv`). These identify the input files without distributing them.

| Collection | License/provenance checked | Decision |
|---|---|---|
| [ISOT, University of Victoria](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/) | Existing project source; redistribution rights for the original publisher articles were not established. | Use all 38,812 cleaned rows locally. Do not commit raw CSVs. Labels: `Fake.csv` → 0, `True.csv` → 1. |
| [BharatGather, L3Cube](https://huggingface.co/datasets/l3cube-pune/BharatGather) | Dataset card declares CC BY 4.0. Contains 10,626 scraped records, 360 transcripts, and 3,483 synthetic records. | Exclude all synthetic records, transcripts, LLM-extracted fact/claim fields, non-English rows and non-native sources. Use only native English `fact_checked` Fact/Claim summaries from BoomLive, Factly and NewsMeter, with label 0 = false claim, 1 = corrected fact. Keep paired rows together by source URL. Raw content stays local. |
| [Gambarra et al., Zenodo 22068587](https://zenodo.org/records/22068587) | Record states CC BY 4.0; 184 manually collected English articles (92 real, 92 fake). Upstream news publisher rights should not be inferred from the repository license. | Use the 184 original article files as a reserved final external test. Exclude all model-output files and markup indicating the false excerpt. Do not use it for feature, model or threshold selection. Do not republish raw articles. |
| [KEANE, Zenodo 10802196](https://zenodo.org/records/10802196) | CC BY 4.0, but released JSON has sentence IDs/classes without sentence text. | Exclude: cannot train or evaluate text classifiers from the released fields. |
| [LIAR](https://www.cs.ucsb.edu/~william/data/liar_dataset.zip) | Fine-grained ratings of short political statements, rather than genuine/fabricated full articles. A clear reusable license for this project was not established. | Exclude from merged training. Binary mapping would discard important verdict distinctions. |
| [FakeNewsNet](https://github.com/KaiDMML/FakeNewsNet) | Its maintainers state that complete articles cannot be distributed due to publisher copyright and social-platform policies. | Exclude from merged training. |

## Leakage and label audit

- ISOT rows are normalized, exact-deduplicated and conservatively near-deduplicated **before** train/test splitting. `subject` and `date` are excluded from features. Reuters and common page tags are removed at fit and predict time.
- The BharatGather authors' original train/test split shares many fact-check URLs across splits (310 URLs among the inspected native English subset). We discard those split labels and create a new **URL-grouped** split. Explicit `Fact:`/`Claim:` and opening verdict phrases are removed. The resulting claims are still a different task from whole news articles; this is a material limitation.
- BharatGather's filtered records are exact-deduplicated and screened with the same conservative SimHash rule before URL splitting. The audit records any conflicting or removed near-duplicate groups.
- The 32 previously inspected source-linked examples are development cases, including the former 14-case external “test.” They are not reported as a new unseen test.
- The Zenodo test is loaded only after the representation, classifier, hyperparameters and abstention thresholds have been selected from development data. Its rows are checked for exact normalized duplicates and conflicting labels. The source supplies no reliable per-article event or publisher metadata, so publisher/event/temporal group splitting is unsupported for it.
- ISOT supports a 2016-to-2017 diagnostic because both years have both labels. The 2015 rows have only Fake labels, so they cannot form a balanced temporal test. ISOT `subject` categories do not overlap between Real and Fake, and publisher names are not a verified field; a balanced publisher- or topic-held-out split cannot be built from those metadata without inventing labels. The Indian development split is event-grouped by fact-check URL.

This selection does not establish that every individual publisher article was cleared for redistribution. The project ships code, evaluation summaries and source links, not raw third-party text.

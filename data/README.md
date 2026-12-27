# Dataset acquisition

Download the original ISOT Fake News Dataset from the [University of Victoria ISOT page](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/). Extract `Fake.csv` and `True.csv` into this directory, then run `python -m src.train --data-dir data` from the project root.

The [dataset description](https://onlineacademiccommunity.uvic.ca/isot/wp-content/uploads/sites/7295/2023/02/ISOT_Fake_News_Dataset_ReadMe.pdf) says it combines Reuters articles with articles from sites characterized as unreliable, primarily from 2016–2017. The publisher does not state a clear reuse license on that page. The raw articles are therefore excluded from this repository. Verify your rights before redistributing any dataset content. The trained model is a derived artifact; hosting terms should be reviewed before public release.


# LaMP user data

Use processed OPPU user splits. Keep router training users separate from test users.

### Download

The OPPU authors provide the pre-processed bundle on Google Drive:
<https://drive.google.com/file/d/1bJ3Rh_sqrw3suwwweFbra5CTV7GVjgxF/view?usp=sharing>.

```bash
# In the repo root:
mkdir -p data
# Download the zip via the link above (UI download or `gdown`).
unzip oppu_data.zip -d data/
```

### Expected layout

After unpacking, the `data/` directory should contain one folder per
task with the following four JSON files:

```
data/
├── citation/
│   ├── user_top_100_history.json   # 100 test users (history + held-out queries)
│   ├── user_others.json            # remaining users for task-LoRA training
│   ├── profile_user_100.json       # (optional) summarised profiles for test users
│   └── profile_user_others.json    # (optional) summarised profiles for train users
├── movie_tagging/
│   └── ...
├── news_categorize/
├── news_headline/
├── product_rating/
├── scholarly_title/
└── tweet_paraphrase/
```

`profile_*` files are only required when running with `--add_profile`.
They can be generated from scratch with `gen_profile.py` from the OPPU
repository if you want to refresh them.

The official LaMP benchmark (Salemi et al., 2023,
<https://github.com/LaMP-Benchmark/LaMP>) is the upstream source if you
prefer to start from raw data and build the splits yourself.


The prompt templates are included under prompt/. See README.md for router inputs.

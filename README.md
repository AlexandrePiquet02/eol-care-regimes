# End-of-life care regimes in Europe

This is a semester project for the course Advanced Data Analytics at HEC Lausanne attended in autumn 2026.

The main question of the analysis is the following. How are older Europeans cared for in the last year of their life? To answer it, I use the end-of-life (EOL) interviews of the Survey of Health, Ageing and Retirement in Europe (SHARE) to describe the care received by about 19,500 people who died between 2004 and 2022. A multiple correspondence analysis (MCA) summarises the care in three dimensions, and a clustering of the deceased on these dimensions gives five EOL care regimes. I then ask whether the regime can be predicted from the last regular interview before death, comparing a multinomial logit with several machine learning models. Afterward, I estimate the effect of three living conditions (living alone, having children, receiving professional home care) with double machine learning.

The research question, the methods and the results are explained in the paper (`paper.pdf`), whose length is approximately 11 pages without the annex.

## Why the data are not in this repository

The project uses SHARE, release 9.0.0. The SHARE data are free for scientific use, but they are not open access: each user has to register with SHARE and accept the SHARE Conditions of Use, and these conditions do not allow the data to be passed on to anyone else. Putting them on GitHub would break this licence. So this repository holds the code and the aggregate results, but no data:

- the SHARE files are not here: the `Data/` folder is excluded in the `.gitignore` file
- the files that the notebooks write directly from the data, with one row per person (such as `Data/Additional data/eol_final.csv`), are also in `Data/`, so they are not here either;
- the Jupyter notebooks and the files in `Results/` only show aggregate results (numbers of persons, shares, means, model scores and effects), never the row of a person. Hence they doesn't violate the SHARE Conditions of Use.

There are therefore two ways to run the code:

1. with the real SHARE data, after registering with SHARE: this gives the results of the paper (option 1 below);
2. with fake data written by a script of this repository, without registering: this only checks that the code runs from start to end (option 2 below).

## Option 1: the real SHARE data

To get the data:

1. Register as a SHARE user through the data access page of the SHARE website (https://share-eric.eu/data/become-a-user). Access is granted for scientific work, students included. It might take a day or two to receive the data, as the SHARE User statement pdf needs to be sent by email to the SHARE team.
2. Download release 9.0.0 in Stata format (`.dta`), waves 1 to 9.
3. Put the files in `Data/Release9-0-0/`, one folder per wave, keeping the SHARE file names, which follow this format:

```
Data/Release9-0-0/W1/sharew1_rel9-0-0_cv_r.dta
Data/Release9-0-0/W2/sharew2_rel9-0-0_xt.dta
...
```

Only six modules are read: `xt` (end-of-life interview, waves 2 to 9), and `cv_r`, `gv_health`, `gv_imputations`, `ph` and `hc` (regular interviews, waves 1, 2 and 4 to 9). Wave 3 is SHARELIFE. Only its EOL interviews are used.

Anyone who publishes results from SHARE has to cite the data and the funding of SHARE as described in their website : https://share-eric.eu/data/data-access/citation-requirements. That has been done in the paper at the root of the repository.

## Option 2: fake data, to test the code without SHARE

Since the SHARE data cannot be shared, the repository contains a script that writes fake SHARE files: `Scripts/make_fake_share_data.py`. The fake files have the same names, the same variables, the same codes (including the negative codes SHARE uses for missing answers) and the same routing of the questions as the real ones, so all the notebooks run on them without changing a line.

After installing the packages (see "Running the code" below), go from the root of the repository to `Scripts/` and run the script:

```
cd Scripts
python make_fake_share_data.py 20000
```

1. The number is how many deceased persons to create. Without it, the script asks for it (20,000 if you just press Enter, which is approximately the number of observation I get with the real SHARE data). I would not go below 10,000: some steps need enough persons in each regime.
2. The script takes a few seconds. It writes 48 files with the SHARE names in `Data/Release9-0-0/W1` to `W9`, exactly where the real files would be.
3. Then run the six notebooks in the order given in "Running the code" chunk below, as with the real data.
4. The notebooks overwrite the figures and tables of `Results/` with those of the fake data. To get the real results back, run `git restore Results/` from the root of the repository (or download the repository again).

One safeguard: the script stops without writing anything if SHARE files are already in `Data/Release9-0-0/`, so it can never overwrite the real data. To go from the fake data to the real data, one should delete the `Data/` folder first.

**The fake data are only meant to check that the code runs.** They are drawn at random from simple rules set by hand (a hidden level of dependency drives the difficulties, the help and the stays in institutions), they are not derived from the real data, and they describe fake persons. The tables and figures obtained on them mean nothing. The results of the paper come from the real SHARE data; they are the ones saved in `Results/`.

The hyperparameter searches are as large on the fake data as on the real data, so the whole chain takes about as long (about 5 h 40 min, see below). To only check that the code runs, the number of random combinations tried by the searches (`n_iter`) can be lowered in `predictions.ipynb` and `double_machine_learning.ipynb`. I checked this way that the script and the six notebooks run from start to end on 20,000 fake persons: with 2 combinations per search and fewer repetitions, it takes about 20 minutes.


## Running the code

Install the packages listed in `requirements.txt` (I used Python 3.14):

```
python -m pip install -r requirements.txt
```

Then run the notebooks of the `Scripts/` folder **in the order specified in the table below. Start with `data_preparation.ipynb` and finish with `double_machine_learning.ipynb **. Each one starts from a fresh kernel and reads what the previous ones saved in `Data/Additional data/`. In JupyterLab, open a notebook and choose "Restart Kernel and Run All Cells"; or, from the `Scripts/` folder, run each notebook from the command line, for example:

```
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 data_preparation.ipynb
```

| Notebook | What it does | Outputs | Time |
|---|---|---|---|
| `data_preparation.ipynb` | reads the SHARE files, recodes the variables, keeps the deceased aged 50 or more with a regular interview before death, and builds one file with one row per person. It also turns the SHARE missing codes into empty cells, as described in the SHARE guidelines | `eol_final.csv` | 0.5 to 1.5 min |
| `descriptive_statistics.ipynb` | describes the active variables of the MCA, by region | table 1 | 10 s |
| `mca.ipynb` | chooses the active variables among 11 candidate sets, checks that the variables left out would not change the axes, computes the specific MCA step by step and checks it, decides the number of axes | table A1, figures 1 and A1 | 30 s |
| `clustering.ipynb` | five clustering methods (Ward, k-means, Gaussian mixture, latent class analysis, HDBSCAN), the choice of the number of clusters, the profile of the five regimes and their stability | tables 2 and A2, figures A2 and A3 | 6 to 11 min |
| `predictions.ipynb` | rebuilds the regimes on the training persons only (the test persons are projected onto the MCA axes and given the closest regime), predicts them from the last regular interview with eight models and a baseline (each model tuned by cross-validation: fine grids, and 300 to 500 random combinations for the random forest, the gradient boosting and the neural network), compares the models, checks their errors, their calibration, their learning curves and the importance of the predictors, and validates them in time and in space | tables 3, A3, A4 and A5, figures 2, A4 and A5 | 3 h 10 min |
| `double_machine_learning.ipynb` | effects of living alone, having children and professional home care on the regime, overall and region by region; the prediction models are tuned for each treatment (60 random combinations each), and the estimation is repeated on 20 random splits into folds | tables A6, A7 and A8, figures 3 and A6 | 2 h 20 min |

The whole chain takes about 5 h 40 min, almost all of it in `predictions.ipynb` and `double_machine_learning.ipynb`. That is because of the hyperparameter searches, and the 20 splits of the double machine learning; the other notebooks take less than 10 minutes together. These times were measured on a laptop equipped with Windows 11, AMD Ryzen 5 5625U with 6 cores alongside 16 GB of memory. At its peak, in `predictions.ipynb`, the code uses about 10 GB of memory, so a machine with less than 16 GB may run short of memory. The cross-validations, the grid searches and some bootstraps run in parallel on all the available cores, so they take longer on a machine with fewer cores, but the results should not change. Afterward, the figures are saved in `Results/Graphs/` and the tables in `Results/Tables/`.


## What is in the repository

```
README.md
paper.pdf: the paper
requirements.txt
.gitignore: keeps the SHARE data and the caches out of the repository
Scripts/
    data_preparation.ipynb
    descriptive_statistics.ipynb
    mca.ipynb
    clustering.ipynb
    predictions.ipynb
    double_machine_learning.ipynb
    eol_tools.py: the code used in several places: the SHARE missing codes turned into empty cells, the MCA, Cramér's V, the heatmaps, the predictors of the last interview, the double machine learning...
    make_fake_share_data.py: fake SHARE files, to test the code
Results/
    Graphs/ : the figures
    Tables/ : the tables
Data/ : not in the repository (because of the SHARE licence)
```


## Statement of tools used

I wrote the coding part of this project with the help of Claude Code (Anthropic), as well as the formatting of the paper on Overleaf. The ideas comes from me, and the different steps of code too. To build the code, I took some inspiration of the lecture slides seen in class, the literature, and sometimes asked for advice to Claude Code. What it was used for is declared in the appendix "Declaration of tools used" of the paper.

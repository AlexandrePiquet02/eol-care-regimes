"""
Code used in several places of the project, to save time and ensure consistency. Each function below is
written step by step, like the notebooks and states where it is used
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, norm, loguniform, uniform
from scipy.cluster.hierarchy import linkage, fcluster
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, roc_auc_score


# names of the five EOL care regimes
CLUSTER_NAMES = {1: "1. hospital and family care", 2: "2. hospital, no daily help", 3: "3. nursing home", 4: "4. sudden death at home", 5: "5. family care at home"}

# search space of the gradient boosting, tuned in the predictions notebook and in the double machine learning notebook:
# learning rate and L2 penalty on a log scale, size of the trees, share of the predictors
BOOSTING_SPACE = {"learning_rate": loguniform(0.005, 0.3), "max_leaf_nodes": [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96], "max_depth": [None, 2, 3, 4, 5, 6, 8, 10], "min_samples_leaf": [5, 10, 20, 40, 80, 150, 300, 500], "l2_regularization": loguniform(0.0001, 100), "max_features": uniform(0.01, 0.99)}

# SHARE missing codes turned into empty cells (data preparation, every SHARE module that is read)
# In Stata, the missing codes are handled by the SHARE command sharetom5 which is unfortunately not
# available in Python.
# The missing codes are described in the SHARE release guide (https://share-eric.eu/data/data-documentation/release-guides), section 11 "Missing Codes"

def share_missing(df, amounts=()):
    # numeric columns that are not money amounts
    others = df.select_dtypes("number").columns.difference(list(amounts))
    # keep the values of 0 and above
    df[others] = df[others].where(df[others] >= 0)
    # money columns: keep everything above -9999990
    df[list(amounts)] = df[list(amounts)].where(df[list(amounts)] > -9999990)
    return df

# Association between two categorical variables (descriptive statistics, clustering)

def cramers_v(x, y):
    table = pd.crosstab(x, y)
    chi2 = chi2_contingency(table, correction=False)[0]
    return np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1)))

# Heatmap with the values written in the cells (clustering notebook, Figure A3, and predictions notebook, Figure A4)

def heatmap(ax, table, vmax, digits=0, white_above=60, fontsize=7, rotate=0):
    """Draws a table (rows x columns) as a blue heatmap from 0 to vmax, writes each value in its cell, and returns the image (for the colour bar)."""
    values = table.to_numpy(dtype=float)
    image = ax.imshow(values, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
    if rotate == 0:
        ax.set_xticks(range(values.shape[1]), table.columns)
    else:
        ax.set_xticks(range(values.shape[1]), table.columns, rotation=rotate, ha="right")
    ax.set_yticks(range(values.shape[0]), table.index)
    ax.set_xticks(np.arange(-0.5, values.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, values.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    ax.spines[:].set_visible(False)
    text_colour = np.where(values > white_above, "white", "black")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.{digits}f}", ha="center", va="center", fontsize=fontsize, color=text_colour[i, j])
    return image

# Multiple correspondence analysis (MCA notebook, and the typology rebuilt in the predictions notebook)

def passive_categories(columns):
    """
    Passive categories of the final MCA (columns: names of the columns of the indicator matrix, "variable=category"):
    every missing answer, the two rare places of death (below 5%), and "no time with help", which is the same group as "no hours of help".
    """
    return list(columns[columns.str.endswith("=missing")]) + ["place=hospice", "place=other", "help_duration=none"]


def specific_mca(Z, Q, active):
    """
    MCA of the indicator matrix Z (n persons x J categories, Q answers per person), computed as the
    correspondence analysis of Z. Only the columns marked True in active build the axes (specific MCA,
    Le Roux and Rouanet 2010); the passive columns keep their mass.
    Returns the eigenvalues, the coordinates of the persons, the coordinates and the masses of the
    active categories, and the standardized residuals of the active columns.
    """
    n = Z.shape[0]
    P = Z / (n * Q)
    r = P.sum(axis=1)
    c = P.sum(axis=0)
    S = (P - np.outer(r, c)) / np.sqrt(np.outer(r, c))
    residuals = S[:, active]
    U, s, Vt = np.linalg.svd(residuals, full_matrices=False)
    eig = s ** 2
    row_coord = U * s / np.sqrt(r)[:, None]
    col_coord = Vt.T * s / np.sqrt(c[active])[:, None]
    return eig, row_coord, col_coord, c[active], residuals


def corrected_rates(eig, Q, residuals, variable):
    """
    Benzécri's modified rates and Greenacre's adjusted rates (in %) of the axes whose eigenvalue is above 1/Q.
    variable gives the variable of each active category (to find the diagonal blocks of the Burt table).
    """
    kept = eig[eig > 1 / Q]
    corrected = (Q / (Q - 1) * (kept - 1 / Q)) ** 2
    benzecri = 100 * corrected / corrected.sum()
    burt = residuals.T @ residuals
    same_variable = variable[:, None] == variable[None, :]
    adjusted_total = Q / (Q - 1) * ((burt ** 2).sum() - (burt[same_variable] ** 2).sum())
    greenacre = 100 * corrected / adjusted_total
    return benzecri, greenacre


def set_mca(act, duplicated):
    """
    Specific MCA of one set of active variables tested in Table A1 (act, one column per variable, "missing" for the missing answers).
    Passive categories: the missing answers, the categories held by less than 5% of the persons, and the duplicated categories.
    Returns the eigenvalues, the coordinates of the persons, the standardized residuals and the variable of each active category.
    """
    Q = act.shape[1]
    Z = pd.get_dummies(act, prefix_sep="=").astype(float)
    active = ~(Z.columns.str.endswith("=missing") | (Z.mean() < 0.05).to_numpy() | Z.columns.isin(duplicated))
    eig, row_coord, col_coord, col_mass, residuals = specific_mca(Z.to_numpy(), Q, active)
    return eig, row_coord, residuals, Z.columns[active].str.split("=").str[0].to_numpy()


def mca_summary(act, duplicated, pool_Z, pool_variable, waves):
    """
    One row of Table A1: the specific MCA of one set of active variables (set_mca), summarised by the criteria of the table.
    pool_Z and pool_variable: indicator matrix of the 24 care variables (same persons) and variable of each of its columns, for the coverage.
    """
    Q = act.shape[1]
    eig, row_coord, residuals, variable = set_mca(act, duplicated)
    benzecri, greenacre = corrected_rates(eig, Q, residuals, variable)
    F = row_coord[:, :3]
    n_category = pool_Z.sum(axis=0)
    between = pd.DataFrame(n_category[:, None] * (pool_Z.T @ F / n_category[:, None]) ** 2, index=pool_variable)
    eta = between.groupby(level=0).sum() / (F ** 2).sum(axis=0)
    alpha = Q / (Q - 1) * (1 - 1 / (Q * eig[0]))
    complete = (act != "missing").all(axis=1).mean() * 100
    return [waves, act.shape[0], Q, benzecri[:3].sum(), greenacre[:3].sum(), alpha, eta.to_numpy().mean(), complete]


def axes_correlation(act_base, act_extended, duplicated):
    """
    Table A1, panel B: do the axes move when variables are added? Correlation between the coordinates of the persons on each of the first three
    axes of the MCA of act_base and on the closest axis of the MCA of act_extended (the same persons, with the added variables).
    The sign of an axis is arbitrary and two close axes can swap rank: hence the absolute value, and the best of the first five axes.
    """
    row_base = set_mca(act_base, duplicated)[1]
    row_extended = set_mca(act_extended, duplicated)[1]
    corr = np.abs(np.corrcoef(row_base[:, :3].T, row_extended[:, :5].T)[:3, 3:])
    return list(corr.max(axis=1))


def category_map(ax, coords, ctr, block, axis_x, axis_y, threshold, colours):
    """
    Map of the active categories on two axes (the two panels of Figure 1): one colour per block of variables,
    the names of the categories whose contribution to one of the two axes is above threshold.
    """
    labels = ["medical and home care", "stays and place of death", "help with daily activities"]
    for b in range(3):
        ax.scatter(coords.loc[block == b, axis_x], coords.loc[block == b, axis_y], s=25, color=colours[b], edgecolor="grey", linewidth=0.5, label=labels[b], zorder=3)
    named = coords.index[(ctr[axis_x] > threshold) | (ctr[axis_y] > threshold)]
    for name in named:
        left = coords.loc[name, axis_x] < 0
        ax.annotate(name, (coords.loc[name, axis_x], coords.loc[name, axis_y]), xytext=(-5 if left else 5, 0), textcoords="offset points", ha="right" if left else "left", va="center", fontsize=8, color="black")
    ax.axhline(0, color="lightgrey", linewidth=1, zorder=1)
    ax.axvline(0, color="lightgrey", linewidth=1, zorder=1)
    ax.set_xlim(coords[axis_x].min() - 0.8, coords[axis_x].max() + 0.8)

# Clustering (clustering notebook, and the typologies rebuilt in the predictions notebook)

def ward_then_kmeans(X, K):
    """
    Ward's hierarchical clustering of all the persons of X, cut into K clusters,
    then consolidation with k-means, starting from the centres of the Ward clusters.
    Returns the fitted k-means (labels_ for the persons of X, predict for other persons).
    """
    tree = linkage(X, method="ward")
    ward_labels = fcluster(tree, t=K, criterion="maxclust")
    centres = pd.DataFrame(X).groupby(ward_labels).mean().to_numpy()
    return KMeans(n_clusters=K, init=centres, n_init=1).fit(X)


def category_indicators(active_vars):
    """
    For the latent class analysis: 0/1 indicator of each observed category of the active variables (the "missing" columns are dropped),
    and, for each person and each of these columns, 1 when the variable of the column was answered.
    """
    dummies = pd.get_dummies(active_vars, prefix_sep="=").astype(float)
    dummies = dummies.loc[:, ~dummies.columns.str.endswith("=missing")]
    variable = dummies.columns.str.split("=").str[0]
    answered = (active_vars[variable] != "missing").to_numpy().astype(float)
    return dummies, answered


def latent_class_membership(Z_obs, class_share, theta):
    """
    E step of the latent class model: probability that each person belongs to each class, given the size of the classes
    and the probability of each category in each class; a missing answer is simply left out. Also returns the log-likelihood.
    """
    log_p = np.log(class_share) + Z_obs @ np.log(theta).T
    log_max = log_p.max(axis=1, keepdims=True)
    membership = np.exp(log_p - log_max)
    log_likelihood = (log_max[:, 0] + np.log(membership.sum(axis=1))).sum()
    membership = membership / membership.sum(axis=1, keepdims=True)
    return membership, log_likelihood


def latent_class_em(Z_obs, answered, membership, iterations):
    """
    One run of the EM algorithm of the latent class model, from a starting membership (probability that each person belongs to each class).
    The EM algorithm alternates two steps: given the memberships, estimate the classes (M step);
    given the classes, update how likely each person is to belong to each of them (E step).
    Returns the log-likelihood, the membership, the size of the classes and the probability of each category in each class.
    Runs from different starts do not depend on each other: the clustering notebook runs them in parallel.
    """
    for iteration in range(iterations):
        class_share = membership.mean(axis=0)
        theta = (membership.T @ Z_obs + 1e-10) / (membership.T @ answered)
        membership, log_likelihood = latent_class_membership(Z_obs, class_share, theta)
    return log_likelihood, membership, class_share, theta


def latent_classes(Z_obs, answered, K, starts, iterations, rng):
    """
    Latent class analysis with K classes: a mixture model for categorical data, fitted by the EM algorithm (latent_class_em).
    In each class the variables are independent. Z_obs and answered come from category_indicators.
    Best of several random starts. Returns the log-likelihood, the probability that each person belongs to each class,
    the size of the classes and the probability of each category in each class.
    """
    runs = []
    for start in range(starts):
        runs.append(latent_class_em(Z_obs, answered, rng.dirichlet(np.ones(K), size=Z_obs.shape[0]), iterations))
    best = np.argmax([run[0] for run in runs])
    return runs[best]

# The typology rebuilt without the test persons (predictions notebook)

def training_typology(active_vars, train, test, reference, K):
    """
    The MCA and the clustering fitted again on the training persons only, with the choices of the MCA and clustering
    notebooks: the active variables of active_vars, the same passive categories, 3 axes, Ward + k-means with K clusters.
    The test persons are then projected onto the 3 axes (supplementary persons) and go to the closest centre:
    they play no part in building the groups they are asked to predict.
    train, test: True/False for each person. reference: regimes of the typology of the clustering notebook, only used to
    give each new cluster the number (so the name) of the regime most of its training persons belong to.
    Returns the regime of the training persons and the regime of the test persons.
    """
    Z = pd.get_dummies(active_vars, prefix_sep="=").astype(float)
    active = ~Z.columns.isin(passive_categories(Z.columns))
    Q = active_vars.shape[1]
    Z_train = Z[train].to_numpy()
    Z_test = Z[test].to_numpy()
    eig, row_coord, col_coord, col_mass, residuals = specific_mca(Z_train, Q, active)
    projection = col_coord[:, :3] / np.sqrt(eig[:3])
    X_train = row_coord[:, :3]
    X_test = (Z_test[:, active] / Q - col_mass) @ projection
    kmeans = ward_then_kmeans(X_train, K)
    number = pd.crosstab(kmeans.labels_, reference[train]).idxmax(axis=1)
    regime_train = number.loc[kmeans.labels_].to_numpy()
    regime_test = number.loc[kmeans.predict(X_test)].to_numpy()
    return regime_train, regime_test

# The predictors of the last regular interview (descriptive statistics, predictions, double machine learning)

def last_interview_predictors(data):
    """What was known about the person at the last regular interview, before the death (35 variables, nothing from the end-of-life interview)."""
    person = pd.DataFrame(index=data.index)

    # sex and age at the interview
    person["female"] = data["female"]
    person["age"] = data["age_last"]

    # household and family
    person["partner"] = np.nan
    person.loc[data["partner_last"] == 1, "partner"] = 1
    person.loc[data["partner_last"] == 3, "partner"] = 0
    person["alone"] = data["alone_last"]
    person["children"] = data["n_children_last"]
    person["widowed"] = np.nan
    person.loc[data["marital_last"].notna(), "widowed"] = 0
    person.loc[data["marital_last"] == "widowed", "widowed"] = 1
    person["divorced"] = np.nan
    person.loc[data["marital_last"].notna(), "divorced"] = 0
    person.loc[data["marital_last"] == "separated or divorced", "divorced"] = 1
    person["never_married"] = np.nan
    person.loc[data["marital_last"].notna(), "never_married"] = 0
    person.loc[data["marital_last"] == "never married", "never_married"] = 1

    # education and money
    person["education"] = data["education_last"]
    person["makes_ends_meet"] = data["make_ends_meet_last"]
    person["income_rank"] = data["income_rank_last"]
    person["wealth_rank"] = data["wealth_rank_last"]

    # health and functioning
    person["self_rated_health"] = data["sphus_last"]
    person["chronic_diseases"] = data["chronic_last"]
    person["adl"] = data["adl_last"]
    person["iadl"] = data["iadl_last"]
    person["mobility"] = data["mobility_last"]
    person["gali"] = data["gali_last"]
    person["depression"] = data["eurod_last"]
    person["orientation"] = data["orienti_last"]
    person["bmi"] = data["bmi_last"]
    person["grip_strength"] = data["maxgrip_last"]

    # diagnoses
    person["heart_attack"] = data["heart_attack_last"]
    person["stroke"] = data["stroke_last"]
    person["diabetes"] = data["diabetes_last"]
    person["lung_disease"] = data["lung_disease_last"]
    person["cancer"] = data["cancer_last"]
    person["parkinson"] = data["parkinson_last"]
    person["dementia"] = data["dementia_last"]

    # care already received
    person["lives_in_nursing_home"] = data["nursing_home_last"]
    person["hospital_stay"] = data["hospital_last"]
    person["doctor_visits"] = data["doctor_visits_last"]
    person["help_from_outside"] = data["help_outside_last"]
    person["home_care_personal"] = data["home_care_personal_last"]
    person["home_care_domestic"] = data["home_care_domestic_last"]

    return person.astype(float)


def country_indicators(data):
    """0/1 indicator of each country (Austria is the reference)."""
    return pd.get_dummies(data["country_name"], prefix="country", drop_first=True).astype(float)

# Measures of the predictions (predictions notebook)

def classification_scores(y, proba):
    """Accuracy, balanced accuracy, macro F1, log-loss, macro AUC (one regime against the others) and Brier score of predicted probabilities (one column per class, in the order of the classes)."""
    classes = np.sort(np.unique(y))
    predicted = classes[proba.argmax(axis=1)]
    y_dummies = pd.get_dummies(pd.Categorical(y, categories=classes)).to_numpy(dtype=float)
    return [accuracy_score(y, predicted), balanced_accuracy_score(y, predicted), f1_score(y, predicted, average="macro"), log_loss(y, proba), roc_auc_score(y, proba, multi_class="ovr"), ((proba - y_dummies) ** 2).sum(axis=1).mean()]


def bootstrap_auc(y, proba, boot_rows):
    """Macro AUC on each bootstrap sample of the test persons (one row of boot_rows per sample), computed in parallel on all the cores."""
    return np.array(Parallel(n_jobs=-1)(delayed(roc_auc_score)(y[rows], proba[rows], multi_class="ovr") for rows in boot_rows))


def parameters_text(params):
    """The hyperparameters of a model as a short text (Table A3, and the tuned models of the double machine learning notebook): name = value, the decimal numbers with 4 significant digits."""
    return ", ".join(name.split("__")[-1] + " = " + (f"{value:.4g}" if isinstance(value, float) else str(value)) for name, value in params.items())


def best_configurations(search, k):
    """
    The k best combinations of a hyperparameter search (GridSearchCV or RandomizedSearchCV): the values of the hyperparameters, and the mean and
    standard deviation over the folds of the cross-validated score (log-loss in the predictions notebook, Brier score in the double machine learning notebook).
    """
    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score").head(k)
    table = pd.DataFrame(list(results["params"]), index=range(1, len(results) + 1))
    table.columns = [name.split("__")[-1] for name in table.columns]
    score_name = {"neg_log_loss": "log-loss", "neg_brier_score": "Brier score"}[search.scoring]
    table[score_name] = -results["mean_test_score"].to_numpy()
    table["sd over the folds"] = results["std_test_score"].to_numpy()
    return table


def search_ranges(search):
    """
    For each hyperparameter of a search: the best value, and the lowest and highest values tried (empty for the hyperparameters that are not numbers).
    A best value equal to the lowest or the highest value tried would mean the range should be widened.
    """
    results = pd.DataFrame(search.cv_results_)
    names = list(search.best_params_)
    table = pd.DataFrame(index=[name.split("__")[-1] for name in names])
    table["best value"] = [f"{search.best_params_[name]:.4g}" if isinstance(search.best_params_[name], float) else str(search.best_params_[name]) for name in names]
    table["lowest tried"] = [pd.to_numeric(results["param_" + name], errors="coerce").min() for name in names]
    table["highest tried"] = [pd.to_numeric(results["param_" + name], errors="coerce").max() for name in names]
    return table

# Double machine learning (double machine learning notebook)

def partialling_out(D_res, Y_res):
    """Effect of the treatment on each outcome from the residuals of the treatment and of the outcomes (one column per outcome), and its robust standard error, in percentage points."""
    effect = (D_res[:, None] * Y_res).sum(axis=0) / (D_res ** 2).sum()
    psi = (Y_res - effect * D_res[:, None]) * D_res[:, None]
    error = np.sqrt((psi ** 2).mean(axis=0) / (D_res ** 2).mean() ** 2 / len(D_res))
    return effect * 100, error * 100


def aipw(Y, D, propensity, outcome_treated, outcome_untreated, trimming):
    """
    Average effect of the treatment on each outcome (one column per outcome) with the interactive model (augmented inverse probability
    weighting), and its standard error, in percentage points. outcome_treated and outcome_untreated are the predicted outcomes of each
    person with the treatment set to 1 and to 0. The propensity scores are kept between trimming and 1 - trimming, since a person
    with an extreme score would get a huge weight.
    """
    propensity = np.clip(propensity, trimming, 1 - trimming)
    psi = outcome_treated - outcome_untreated + D[:, None] * (Y - outcome_treated) / propensity[:, None] - (1 - D)[:, None] * (Y - outcome_untreated) / (1 - propensity)[:, None]
    return psi.mean(axis=0) * 100, psi.std(axis=0) / np.sqrt(len(D)) * 100


def double_ml(X, D, y, treatment_boosting_model, treatment_forest_model, outcome_boosting_model, outcome_forest_model, aipw_boosting_model, folds):
    """
    Effect of a 0/1 treatment D on the probability of each regime (y, numbered 1 to 5), the controls X, with five methods, on one split into folds:
    naive comparison, OLS (partialling out with linear regressions), double machine learning (partially linear model) with
    gradient boosting and with a random forest, and the interactive model (AIPW) with gradient boosting.
    The five prediction models come already tuned (double machine learning notebook): the treatment and the regime with the boosting
    and with the forest, and the regime with the treatment among the predictors (for the AIPW).
    Returns the effects and the standard errors (percentage points), and the cross-fitted predictions (for the diagnostics).
    """
    Y = pd.get_dummies(y).to_numpy(dtype=float)

    # naive comparison
    naive = (Y[D == 1].mean(axis=0) - Y[D == 0].mean(axis=0)) * 100
    naive_se = np.sqrt(Y[D == 1].var(axis=0) / (D == 1).sum() + Y[D == 0].var(axis=0) / (D == 0).sum()) * 100

    # OLS with the controls
    X_filled = SimpleImputer(strategy="median", add_indicator=True).fit_transform(X)
    ols, ols_se = partialling_out(D - LinearRegression().fit(X_filled, D).predict(X_filled), Y - LinearRegression().fit(X_filled, Y).predict(X_filled))

    # double machine learning
    propensity_boosting = cross_val_predict(treatment_boosting_model, X, D, cv=folds, method="predict_proba")[:, 1]
    outcome_boosting = cross_val_predict(outcome_boosting_model, X, y, cv=folds, method="predict_proba")
    dml_boosting, dml_boosting_se = partialling_out(D - propensity_boosting, Y - outcome_boosting)
    # with a random forest, to check that the result does not depend on the learner
    propensity_forest = cross_val_predict(treatment_forest_model, X, D, cv=folds, method="predict_proba")[:, 1]
    outcome_forest = cross_val_predict(outcome_forest_model, X, y, cv=folds, method="predict_proba")
    dml_forest, dml_forest_se = partialling_out(D - propensity_forest, Y - outcome_forest)

    # interactive model
    X_treat = X.assign(treatment=D)
    outcome_treated = np.zeros(Y.shape)
    outcome_untreated = np.zeros(Y.shape)
    for train, test in folds.split(X_treat):
        model = clone(aipw_boosting_model).fit(X_treat.iloc[train], y[train])
        outcome_treated[test] = model.predict_proba(X_treat.iloc[test].assign(treatment=1))
        outcome_untreated[test] = model.predict_proba(X_treat.iloc[test].assign(treatment=0))
    dml_aipw, dml_aipw_se = aipw(Y, D, propensity_boosting, outcome_treated, outcome_untreated, 0.01)

    names = list(CLUSTER_NAMES.values())
    effects = pd.DataFrame({"naive": naive, "OLS": ols, "DML boosting": dml_boosting, "DML forest": dml_forest, "DML AIPW": dml_aipw}, index=names)
    errors = pd.DataFrame({"naive": naive_se, "OLS": ols_se, "DML boosting": dml_boosting_se, "DML forest": dml_forest_se, "DML AIPW": dml_aipw_se}, index=names)
    predictions = {"propensity boosting": propensity_boosting, "propensity forest": propensity_forest, "outcome boosting": outcome_boosting, "outcome forest": outcome_forest, "outcome treated": outcome_treated, "outcome untreated": outcome_untreated}
    return effects, errors, predictions


def repeated_double_ml(X, D, y, treatment_boosting_model, treatment_forest_model, outcome_boosting_model, outcome_forest_model, aipw_boosting_model, splits):
    """
    The five estimates of double_ml on several random splits into five folds, so that they do not depend on one lucky or unlucky split
    (Chernozhukov et al. 2018, section 3.4, median method). For each regime and method: the median of the effects over the splits, and a standard
    error that adds the variation between the splits, the square root of the median over the splits of (standard error squared + (effect - median effect) squared).
    Returns these effects and standard errors (percentage points), the largest gap between two splits, the cross-fitted predictions of the first split (for the diagnostics),
    and the cross-fitted predictions of every split (for the effects by region, aipw_in_group).
    """
    runs = Parallel(n_jobs=5)(delayed(double_ml)(X, D, y, treatment_boosting_model, treatment_forest_model, outcome_boosting_model, outcome_forest_model, aipw_boosting_model, KFold(n_splits=5, shuffle=True, random_state=s)) for s in range(splits))
    effects_splits = np.stack([run[0].to_numpy() for run in runs])
    errors_splits = np.stack([run[1].to_numpy() for run in runs])
    effects = np.median(effects_splits, axis=0)
    errors = np.sqrt(np.median(errors_splits ** 2 + (effects_splits - effects) ** 2, axis=0))
    gap = effects_splits.max(axis=0) - effects_splits.min(axis=0)
    names = runs[0][0].index
    methods = runs[0][0].columns
    return pd.DataFrame(effects, index=names, columns=methods), pd.DataFrame(errors, index=names, columns=methods), pd.DataFrame(gap, index=names, columns=methods), runs[0][2], [run[2] for run in runs]


# written with Claude Code, asked for: the AIPW effect among the persons of one region only (Table A8)
def aipw_in_group(Y, D, splits, members, trimming):
    """
    AIPW effect of the treatment on each outcome among some of the persons only (members: True/False for each person, for instance the persons
    of one region), from the cross-fitted predictions of every split of repeated_double_ml. The prediction models are not fitted again: they were
    fitted on all the persons, and only the mean of the AIPW scores is taken over the members (Semenova and Chernozhukov 2021). As in
    repeated_double_ml, the median over the splits and a standard error that adds the variation between the splits.
    Returns the effects and the standard errors, in percentage points.
    """
    runs = [aipw(Y[members], D[members], split["propensity boosting"][members], split["outcome treated"][members], split["outcome untreated"][members], trimming) for split in splits]
    effects_splits = np.stack([run[0] for run in runs])
    errors_splits = np.stack([run[1] for run in runs])
    effects = np.median(effects_splits, axis=0)
    errors = np.sqrt(np.median(errors_splits ** 2 + (effects_splits - effects) ** 2, axis=0))
    return effects, errors


def effects_table(effects, errors):
    """Text table of the effects: estimate with stars (*** p < 0.01, ** p < 0.05, * p < 0.1) and standard error in brackets."""
    p_value = 2 * (1 - norm.cdf(np.abs(effects / errors)))
    stars = pd.DataFrame(np.where(p_value < 0.01, "***", np.where(p_value < 0.05, "**", np.where(p_value < 0.1, "*", ""))), index=effects.index, columns=effects.columns)
    return effects.round(2).astype(str) + stars + " (" + errors.round(2).astype(str) + ")"
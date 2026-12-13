"""
Fake SHARE data, to test that the code of this project runswithout the real SHARE data.

The SHARE licence does not allow the data to be put on GitHub. This script writes fake files
with the same names, the same variables, the same codes (including the negative missing codes)
and the same routing of the questions as the SHARE files read by data_preparation.ipynb.
All six notebooks can then be run from top to bottom.

The fake data are drawn at random from simple rules written by hand. They are not derived from
the real data and they describe nobody (fake persons). The results obtained on them are meaningless: the
results of the paper come from the real SHARE data

The script stops if SHARE files are already in Data/Release9-0-0, so that the real data are never overwritten.
"""

import os
import sys
import glob
import numpy as np
import pandas as pd

# folders: Data/Release9-0-0 for the SHARE files, Data/Additional data for the outputs of the notebooks
project_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
raw_dir = os.path.join(project_dir, "Data/Release9-0-0")
out_dir = os.path.join(project_dir, "Data/Additional data")

# never overwrite the real SHARE data (useful for a user who has also downloaded them into Data/)
if len(glob.glob(os.path.join(raw_dir, "W*", "*.dta"))) > 0:
    print("SHARE files are already in", os.path.abspath(raw_dir))
    sys.exit(1)

# number of deceased persons
if len(sys.argv) > 1:
    answer = sys.argv[1]
else:
    answer = input("Number of deceased persons to create: ")
n = 20000
if answer.strip() != "":
    n = int(answer)
print("Creating fake SHARE files for that number of deceased persons: ", n)

# random numbers with a fixed seed
rng = np.random.default_rng(2026)

# The deceased persons

# wave of the EOL interview (2 to 9) with more deaths in the recent waves
wave_xt = rng.choice([2, 3, 4, 5, 6, 7, 8, 9], size=n, p=[0.035, 0.06, 0.06, 0.11, 0.17, 0.18, 0.21, 0.175])

# country (SHARE codes); the countries that joined SHARE in wave 7 only have deaths from wave 8
early_countries = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 25, 28, 29, 30, 31, 32, 33, 34, 35, 47]
early_weights = np.array([6, 6, 5, 4, 8, 8, 6, 4, 5, 4, 5, 4, 6, 4, 1, 1, 3, 1, 4, 6, 3])
late_countries = early_countries + [48, 51, 53, 55, 57, 59, 61, 63]
late_weights = np.append(early_weights, [3, 2, 1, 1, 2, 1, 2, 1])
country = rng.choice(early_countries, size=n, p=early_weights / early_weights.sum())
country = np.where(wave_xt >= 8, rng.choice(late_countries, size=n, p=late_weights / late_weights.sum()), country)

# two-letter country code, for the identifier
country_letters = {11: "AT", 12: "DE", 13: "SE", 14: "NL", 15: "ES", 16: "IT", 17: "FR", 18: "DK", 19: "GR", 20: "CH", 23: "BE", 25: "IL", 28: "CZ", 29: "PL", 30: "IE", 31: "LU", 32: "HU", 33: "PT", 34: "SI", 35: "EE", 47: "HR", 48: "LT", 51: "BG", 53: "CY", 55: "FI", 57: "LV", 59: "MT", 61: "RO", 63: "SK"}
mergeid = np.array([country_letters[c] + "-" + str(100000 + i) + "-01" for i, c in enumerate(country)])

# regions, as in data_preparation: northern and western Europe use more nursing homes, southern Europe more family care
north_west = np.isin(country, [13, 18, 30, 35, 48, 55, 57, 11, 12, 14, 17, 20, 23, 31]).astype(float)
south = np.isin(country, [15, 16, 19, 25, 33, 34, 47, 53, 59]).astype(float)

# sex: 1 = man, 2 = woman (gender_xt)
female = (rng.random(n) < 0.47).astype(int)

# age at death (a few under 50, dropped by data_preparation)
age_death = np.clip(np.round(rng.normal(80, 10, n)), 45, 104)

# hidden level of dependency in the last year of life: higher with age
dependency = 0.03 * (age_death - 80) + rng.normal(0, 1, n)

# main cause of death (xt011_): 1 cancer, 2 heart attack, 3 stroke, 4 other cardiovascular, 5 respiratory, 6 digestive, 7 infectious, 8 accident, 9 Covid-19 (wave 9), 97 other
cause = rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 97], size=n, p=[0.25, 0.12, 0.10, 0.17, 0.08, 0.05, 0.04, 0.02, 0.17])
cause = np.where((wave_xt == 9) & (rng.random(n) < 0.05), 9, cause)
cancer = (cause == 1).astype(float)
cardiovascular = np.isin(cause, [2, 3, 4]).astype(float)

# sudden death: more often cardiovascular, less often when dependent
sudden = (rng.random(n) < 1 / (1 + np.exp(-(-2.3 - 1.2 * dependency + 1.0 * cardiovascular)))).astype(float)

# partner still alive at the end, and number of children
partner = (rng.random(n) < 1 / (1 + np.exp(-(0.3 - 0.06 * (age_death - 80) + 0.6 * (1 - female))))).astype(float)
children = np.where(rng.random(n) < 0.11, 0, rng.poisson(2.2, n))

# hidden propensity to be treated in hospital, and to go to a nursing home
hospital_score = 0.8 * cancer - 0.02 * (age_death - 80) + rng.normal(0, 1, n) - 2 * sudden
nursing_score = 0.9 * dependency + 0.04 * (age_death - 80) + 0.8 * north_west - 0.8 * partner - 0.3 * (children > 0) + rng.normal(0, 1, n) - 3 * sudden

# place of death: 0 home, 1 hospital, 2 nursing home, 3 hospice, 4 other (drawn from the scores)
score_home = np.exp(0.1 + 1.2 * sudden + 0.5 * partner + 0.5 * south - 0.3 * hospital_score)
score_hospital = np.exp(1.2 + 1.0 * hospital_score - 0.5 * sudden)
score_nursing = np.exp(-1.5 + 1.2 * nursing_score)
score_hospice = np.exp(-3.0 + 0.8 * cancer + 0.5 * north_west)
score_other = np.exp(-3.5 + 1.5 * sudden)
total = score_home + score_hospital + score_nursing + score_hospice + score_other
cumulated = np.column_stack([score_home, score_home + score_hospital, score_home + score_hospital + score_nursing, score_home + score_hospital + score_nursing + score_hospice]) / total[:, None]
place = (rng.random(n)[:, None] > cumulated).sum(axis=1)

# SHARE code of the place of death (xt014_): 1 own home, 2 another home, 3 hospital, 4 nursing home, 5 residential home, 6 hospice, 7 in transit, 97 other
xt014 = np.select([place == 0, place == 1, place == 2, place == 3], [np.where(rng.random(n) < 0.05, 2, 1), 3, np.where(rng.random(n) < 0.2, 5, 4), 6], np.where(rng.random(n) < 0.5, 7, 97))

# how long the person was ill (xt013_): 1 < 1 month, 2 1-6 months, 3 6-12 months, 4 a year or more, 5 not ill
ill_level = dependency + 0.5 * cancer + rng.normal(0, 0.8, n)
xt013 = np.select([sudden == 1, ill_level < -0.8, ill_level < 0, ill_level < 0.5], [np.where(rng.random(n) < 0.5, 5, 1), 1, 2, 3], 4)

# interview years: last regular interview in the wave before the end-of-life interview (sometimes two waves before)
regular_year = {1: 2004, 2: 2006, 4: 2011, 5: 2013, 6: 2015, 7: 2017, 8: 2019, 9: 2021}
xt_year = {2: 2006, 3: 2008, 4: 2011, 5: 2013, 6: 2015, 7: 2017, 8: 2019, 9: 2021}
previous_wave = {2: 1, 3: 2, 4: 2, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8}
wave_before = {1: 0, 2: 1, 4: 2, 5: 4, 6: 5, 7: 6, 8: 7}
last_wave = np.array([previous_wave[w] for w in wave_xt])
skipped = (rng.random(n) < 0.15) & (last_wave >= 2)
last_wave = np.where(skipped, np.array([wave_before[w] for w in last_wave]), last_wave)
int_year = np.array([regular_year[w] for w in last_wave]) + (rng.random(n) < 0.3)
int_month = rng.integers(1, 13, n)

# date of death: between the last interview and the end of the year of the end-of-life interview
end_year = np.array([xt_year[w] for w in wave_xt])
months_after = 1 + np.floor(rng.random(n) * ((end_year - int_year) * 12 + 12 - int_month)).astype(int)
year_death = (int_year * 12 + int_month - 1 + months_after) // 12
month_death = (int_year * 12 + int_month - 1 + months_after) % 12 + 1

# who answered the end-of-life interview (xt002_): 1 partner, 2 child, 3 child-in-law, 5 grandchild, 6 sibling, 7 other relative, 8 not a relative
proxy = np.where(partner == 1, np.where(rng.random(n) < 0.7, 1, 2), rng.choice([2, 3, 5, 6, 7, 8], size=n, p=[0.55, 0.08, 0.05, 0.05, 0.07, 0.20]))
proxy = np.where((children == 0) & np.isin(proxy, [2, 3, 5]), 8, proxy)
# sex of the proxy (xt006_): the partner has the other sex, the children are more often daughters
proxy_sex = np.where(proxy == 1, np.where(female == 1, 1, 2), np.where(rng.random(n) < 0.6, 2, 1))

# The EOL interviews (xt files)

xt = pd.DataFrame({"mergeid": mergeid, "country": country, "gender_xt": female + 1, "yrbirth_xt": year_death - age_death})
xt["wave_xt"] = wave_xt
xt["xt002_"] = proxy
xt["xt006_"] = proxy_sex
xt["xt008_"] = month_death
xt["xt009_"] = year_death
xt["xt010_"] = age_death
xt["xt011_"] = cause
xt["xt013_"] = xt013
xt["xt014_"] = xt014

# number of stays in a hospital, nursing home or hospice; a death in one of them is a stay, but a third of the proxies do not count it
stays = rng.poisson(np.exp(0.2 + 0.5 * hospital_score + 0.2 * dependency) * (1 - 0.8 * sudden))
stays = np.where(np.isin(place, [1, 2, 3]) & (stays == 0) & (rng.random(n) < 0.67), 1, stays)
# waves 2-5 (xt015_): 1 not at all, 2 1-2 times, 3 3-5 times, 4 6 times or more
xt["xt015_"] = np.where(wave_xt <= 5, np.select([stays == 0, stays <= 2, stays <= 5], [1, 2, 3], 4), np.nan)
# waves 6-9 (xt615_): the number of stays
xt["xt615_"] = np.where(wave_xt >= 6, np.minimum(stays, 30), np.nan)

# filter of the questions on the stays: waves 2-5 if any stay, waves 6-7 if 2 stays or more, waves 8-9 if any stay (wave 9: or died in an institution)
asked_stays = np.select([wave_xt <= 5, wave_xt <= 7, wave_xt == 8], [stays >= 1, stays >= 2, stays >= 1], (stays >= 1) | np.isin(place, [1, 2]))

# total time in institutions (xt016_): 1 less than a week ... 6 the whole year
time_level = 0.6 * dependency + 0.8 * nursing_score + rng.normal(0, 1, n)
xt["xt016_"] = np.where(asked_stays, np.select([time_level < -1, time_level < 0, time_level < 1, time_level < 1.8, time_level < 2.5], [1, 2, 3, 4, 5], 6), np.nan)

# type of care received in the last 12 months (xt018_1 to xt018_9): 1 yes, 5 no
xt["xt018_1"] = np.where(rng.random(n) < 0.84, 1, 5)
xt["xt018_2"] = np.where(rng.random(n) < 1 / (1 + np.exp(-(0.6 + 0.5 * hospital_score))), 1, 5)
xt["xt018_3"] = np.where(asked_stays, np.where(rng.random(n) < 1 / (1 + np.exp(-(1.5 + hospital_score))), 1, 5), np.nan)
xt["xt018_4"] = np.where(asked_stays, np.where(rng.random(n) < 1 / (1 + np.exp(-(-1.0 + 1.5 * nursing_score))), 1, 5), np.nan)
xt["xt018_5"] = np.where(asked_stays, np.where(rng.random(n) < 1 / (1 + np.exp(-(-2.5 + cancer))), 1, 5), np.nan)
xt["xt018_6"] = np.where(rng.random(n) < 0.92, 1, 5)
xt["xt018_7"] = np.where(rng.random(n) < 1 / (1 + np.exp(-(-0.4 + 1.2 * dependency - 2 * sudden))), 1, 5)
xt["xt018_8"] = np.where(rng.random(n) < 1 / (1 + np.exp(-(-0.6 + 1.0 * dependency - 2 * sudden))), 1, 5)
xt["xt018_9"] = np.where(wave_xt >= 6, np.where(rng.random(n) < 1 / (1 + np.exp(-(-0.5 + 0.8 * dependency - 2 * sudden))), 1, 5), np.nan)
# a few don't know (-1)
xt["xt018_1"] = np.where(rng.random(n) < 0.02, -1, xt["xt018_1"])
xt["xt018_2"] = np.where(rng.random(n) < 0.03, -1, xt["xt018_2"])
xt["xt018_7"] = np.where(rng.random(n) < 0.02, -1, xt["xt018_7"])
xt["xt018_8"] = np.where(rng.random(n) < 0.02, -1, xt["xt018_8"])

# out-of-pocket amount for each care received: 0, a positive amount, or "don't know" (-9999991, a money missing code)
# waves 2-5: xt019e_1 to xt019e_8; waves 6-9: xt119e_1 to xt119e_9
for k in range(1, 10):
    received = xt["xt018_" + str(k)].to_numpy() == 1
    amount = np.select([rng.random(n) < 0.55, rng.random(n) < 0.8], [0, np.round(rng.lognormal(6, 1.2, n))], -9999991)
    xt["xt019e_" + str(k)] = np.where(received & (wave_xt <= 5) & (k <= 8), amount, np.nan)
    xt["xt119e_" + str(k)] = np.where(received & (wave_xt >= 6), amount, np.nan)

# difficulties with activities of daily living (xt020d1 to xt020d6, 1 = mentioned)
for k in range(1, 7):
    xt["xt020d" + str(k)] = (rng.random(n) < 1 / (1 + np.exp(-(-0.4 + 1.5 * dependency - 2 * sudden)))).astype(int)
# instrumental activities of daily living: xt020d7 to xt020d10 in waves 2-4, xt620d1 to xt620d10 in waves 6-9
for k in range(7, 11):
    xt["xt020d" + str(k)] = np.where(wave_xt <= 4, (rng.random(n) < 1 / (1 + np.exp(-(-0.5 + 1.5 * dependency - 2 * sudden)))).astype(int), np.nan)
for k in range(1, 11):
    xt["xt620d" + str(k)] = np.where(wave_xt >= 6, (rng.random(n) < 1 / (1 + np.exp(-(-0.5 + 1.5 * dependency - 2 * sudden)))).astype(int), np.nan)
n_adl = xt[["xt020d1", "xt020d2", "xt020d3", "xt020d4", "xt020d5", "xt020d6"]].sum(axis=1).to_numpy()
any_iadl_early = (xt[["xt020d7", "xt020d8", "xt020d9", "xt020d10"]].fillna(0).sum(axis=1) > 0).to_numpy()
any_iadl_late = (xt[["xt620d1", "xt620d2", "xt620d3", "xt620d4", "xt620d5", "xt620d6", "xt620d7", "xt620d8", "xt620d9", "xt620d10"]].fillna(0).sum(axis=1) > 0).to_numpy()

# regular help (xt022_, 1 yes, 5 no), asked when there were difficulties: waves 2-4 any item, waves 5-7 ADL only, waves 8-9 ADL or IADL
asked_help = np.select([wave_xt <= 4, wave_xt <= 7], [(n_adl > 0) | any_iadl_early, n_adl > 0], (n_adl > 0) | any_iadl_late)
helped = asked_help & (rng.random(n) < 1 / (1 + np.exp(-(0.5 + 1.5 * dependency + 0.8 * (n_adl > 3)))))
xt["xt022_"] = np.where(asked_help, np.where(helped, 1, 5), np.nan)

# who helped (xt023d1 to xt023d15 and xt023dot, 1 = mentioned), asked when there was regular help
probability = {2: 0.6 * partner, 3: 0.02, 4: 0.25 * (children > 0), 5: 0.03 * (children > 0), 6: 0.35 * (children > 0), 7: 0.08 * (children > 0), 8: 0.03, 9: 0.04, 10: 0.03, 11: 0.02, 12: 0.04, 13: 0.02, 14: 1 / (1 + np.exp(-(-1.3 + 1.0 * dependency + 0.7 * nursing_score))), 15: 0.05}
for k in range(2, 16):
    xt["xt023d" + str(k)] = np.where(helped, (rng.random(n) < probability[k]).astype(int), np.nan)
xt["xt023dot"] = np.where(helped, (rng.random(n) < 0.03).astype(int), np.nan)
# "yourself": a proxy who helped often ticks this box instead of their own relationship
proxy_helped = (((proxy == 1) & (xt["xt023d2"] == 1)) | (np.isin(proxy, [2, 3]) & ((xt["xt023d4"] == 1) | (xt["xt023d6"] == 1)))).to_numpy()
yourself = helped & proxy_helped & (rng.random(n) < 0.7)
xt["xt023d1"] = np.where(helped, yourself.astype(int), np.nan)
xt.loc[yourself & (proxy == 1), "xt023d2"] = 0
xt.loc[yourself & np.isin(proxy, [2, 3]), "xt023d4"] = 0
xt.loc[yourself & np.isin(proxy, [2, 3]), "xt023d6"] = 0
# nobody ticked: a professional
nobody = helped & (xt[["xt023d" + str(k) for k in range(1, 16)] + ["xt023dot"]].fillna(0).sum(axis=1) == 0).to_numpy()
xt.loc[nobody, "xt023d14"] = 1

# how long the help lasted (xt024_, 1 less than a month ... 5 the whole year) and hours per day (xt025_)
duration_level = dependency + rng.normal(0, 0.8, n)
xt["xt024_"] = np.where(helped, np.select([duration_level < -0.5, duration_level < 0, duration_level < 0.5, duration_level < 1], [1, 2, 3, 4], 5), np.nan)
xt["xt025_"] = np.where(helped, np.clip(np.round(rng.lognormal(1.5 + 0.4 * dependency, 0.7)), 1, 24), np.nan)
xt["xt025_"] = np.where(helped & (rng.random(n) < 0.08), -1, xt["xt025_"])

# last month of life, waves 7-9: intensive care if died in hospital, palliative care, pain, needs met, rating of the care
last_waves = wave_xt >= 7
xt["xt750_"] = np.where(last_waves & (xt014 == 3), np.where(rng.random(n) < 1 / (1 + np.exp(-(-1.0 + 0.5 * hospital_score))), 1, 5), np.nan)
xt["xt751_"] = np.where(last_waves & (xt014 == 3), np.where(rng.random(n) < 0.15, 1, 5), np.nan)
asked_palliative = last_waves & (xt014 != 6) & (xt["xt751_"] != 1).to_numpy()
xt["xt757_"] = np.where(asked_palliative, np.where(rng.random(n) < 1 / (1 + np.exp(-(-1.0 + cancer + 0.3 * dependency - sudden))), 1, 5), np.nan)
xt["xt758_"] = np.where(last_waves, np.where(rng.random(n) < 1 / (1 + np.exp(-(0.3 + cancer + 0.3 * dependency - 2 * sudden))), 1, 5), np.nan)
xt["xt764_"] = np.where(last_waves, rng.choice([1, 2, 3, 4], size=n, p=[0.73, 0.15, 0.08, 0.04]), np.nan)
xt["xt764_"] = np.where(last_waves & (rng.random(n) < 0.15), -1, xt["xt764_"])
xt["xt766_"] = np.where(last_waves, rng.choice([1, 2, 3, 4, 5], size=n, p=[0.30, 0.35, 0.22, 0.09, 0.04]), np.nan)
xt["xt766_"] = np.where(last_waves & (rng.random(n) < 0.15), -2, xt["xt766_"])

# questions that exist only in some waves
columns_all_waves = ["mergeid", "country", "gender_xt", "yrbirth_xt", "xt002_", "xt006_", "xt008_", "xt009_", "xt010_", "xt011_", "xt013_", "xt014_", "xt016_"] + ["xt018_" + str(k) for k in range(1, 9)] + ["xt020d" + str(k) for k in range(1, 7)] + ["xt022_"] + ["xt023d" + str(k) for k in range(1, 16)] + ["xt023dot", "xt024_", "xt025_"]
columns_waves_2_5 = ["xt015_"] + ["xt019e_" + str(k) for k in range(1, 9)]
columns_waves_2_4 = ["xt020d" + str(k) for k in range(7, 11)]
columns_waves_6_9 = ["xt615_", "xt018_9"] + ["xt119e_" + str(k) for k in range(1, 10)] + ["xt620d" + str(k) for k in range(1, 11)]
columns_waves_7_9 = ["xt750_", "xt751_", "xt757_", "xt758_", "xt764_", "xt766_"]
xt_columns = {2: columns_all_waves + columns_waves_2_5 + columns_waves_2_4, 3: columns_all_waves + columns_waves_2_5 + columns_waves_2_4, 4: columns_all_waves + columns_waves_2_5 + columns_waves_2_4, 5: columns_all_waves + columns_waves_2_5, 6: columns_all_waves + columns_waves_6_9, 7: columns_all_waves + columns_waves_6_9 + columns_waves_7_9, 8: columns_all_waves + columns_waves_6_9 + columns_waves_7_9, 9: columns_all_waves + columns_waves_6_9 + columns_waves_7_9}

# one file per wave; in wave 3 (SHARELIFE) the questions carry the prefix sl_ like in the real SHARELIFE data
for w in [2, 3, 4, 5, 6, 7, 8, 9]:
    xt_w = xt.loc[xt["wave_xt"] == w, xt_columns[w]]
    xt_w = xt_w.rename(columns={c: "sl_" + c for c in xt_columns[w] if c.startswith("xt") and w == 3})
    os.makedirs(os.path.join(raw_dir, "W" + str(w)), exist_ok=True)
    xt_w.to_stata(os.path.join(raw_dir, "W" + str(w), "sharew" + str(w) + "_rel9-0-0_xt.dta"), write_index=False, version=118)
    print("  wave", w, "| xt:", len(xt_w), "persons")

# The regular interviews before the death (cv_r, gv_health, gv_imputations, ph, hc files)

# one interview in the last wave before the death, and for 60% of the persons one more in the wave before that
earlier_wave = np.array([wave_before.get(w, 0) for w in last_wave])
has_earlier = (earlier_wave >= 1) & (rng.random(n) < 0.6)
person = np.concatenate([np.arange(n), np.arange(n)[has_earlier]])
interviews = pd.DataFrame({"person": person, "mergeid": mergeid[person]})
interviews["wave"] = np.concatenate([last_wave, earlier_wave[has_earlier]])
interviews["int_year"] = np.concatenate([int_year, np.array([regular_year[w] for w in earlier_wave[has_earlier]])])
interviews["int_month"] = np.concatenate([int_month, rng.integers(1, 13, has_earlier.sum())])
m = len(interviews)

# dependency at the interview
years_before = year_death[person] + month_death[person] / 12 - interviews["int_year"].to_numpy() - interviews["int_month"].to_numpy() / 12
health_level = dependency[person] - 0.25 * years_before + rng.normal(0, 0.7, m) - 1.5 * sudden[person]

# coverscreen: main interview, date, age, size of the household, partner in the household (1 yes, 3 no)
partner_at_interview = (partner[person] == 1) | (rng.random(m) < 0.1)
alone = ~partner_at_interview & (rng.random(m) < 0.7)
interviews["interview"] = 1
interviews["age_int"] = age_death[person] - np.floor(years_before)
interviews["hhsize"] = np.where(alone, 1, np.where(partner_at_interview, 2, 1) + rng.poisson(0.3, m) + (~partner_at_interview & ~alone))
interviews["partnerinhh"] = np.where(partner_at_interview, 1, 3)

# health indicators (gv_health); a few missing values coded -1 or -2
interviews["sphus"] = np.clip(np.round(3.5 + 0.8 * health_level + rng.normal(0, 0.7, m)), 1, 5)
interviews["chronic"] = rng.poisson(np.exp(0.6 + 0.3 * health_level))
interviews["adl"] = np.clip(rng.poisson(np.exp(-0.8 + 0.9 * health_level)), 0, 6)
interviews["iadl"] = np.clip(rng.poisson(np.exp(-0.4 + 0.9 * health_level)), 0, 9)
interviews["mobility"] = np.clip(rng.poisson(np.exp(0.8 + 0.5 * health_level)), 0, 10)
interviews["gali"] = (rng.random(m) < 1 / (1 + np.exp(-(0.5 + 1.2 * health_level)))).astype(int)
interviews["eurod"] = np.where(rng.random(m) < 0.15, -2, np.clip(rng.poisson(np.exp(1.0 + 0.3 * health_level)), 0, 12))
interviews["orienti"] = np.where(rng.random(m) < 0.25, -1, np.clip(np.round(4 - np.maximum(0, rng.normal(0.3 + 0.5 * health_level, 0.8))), 0, 4))
interviews["bmi"] = np.where(rng.random(m) < 0.08, -1, np.round(rng.normal(26.5 - 0.5 * health_level, 4.5), 2))
interviews["maxgrip"] = np.where(rng.random(m) < 0.27, -2, np.clip(np.round(rng.normal(34 - 9 * female[person] - 4 * health_level, 7)), 4, 70))

# imputed variables (gv_imputations): five implicates per person
interviews["thinc"] = np.round(rng.lognormal(10, 0.7, m))
interviews["hnetw"] = np.round(rng.lognormal(11.5, 1.3, m) - 20000)
interviews["fdistress"] = np.clip(np.round(2.6 + rng.normal(0, 0.9, m)), 1, 4)
# marital status (1 married, 2 registered partnership, 3 married living apart, 4 never married, 5 divorced, 6 widowed); some couples are not married, some spouses live elsewhere
interviews["mstat"] = np.where(partner_at_interview, rng.choice([1, 2, 4, 5, 6], size=m, p=[0.86, 0.04, 0.04, 0.04, 0.02]), np.where(age_death[person] > 75, rng.choice([6, 5, 4, 3, 1], size=m, p=[0.72, 0.11, 0.10, 0.03, 0.04]), rng.choice([6, 5, 4, 3, 1], size=m, p=[0.38, 0.29, 0.24, 0.05, 0.04])))
interviews["nchild"] = np.where((interviews["wave"] == 7) & (rng.random(m) < 0.8), -99, children[person])
interviews["nursinghome"] = (rng.random(m) < 1 / (1 + np.exp(-(-3.5 + 1.3 * nursing_score[person] - 0.15 * years_before)))).astype(int)
interviews["hospital"] = (rng.random(m) < 1 / (1 + np.exp(-(-0.8 + 0.5 * health_level + 0.4 * hospital_score[person])))).astype(int)
interviews["doctor"] = rng.poisson(np.exp(1.8 + 0.3 * health_level))
interviews["isced"] = rng.choice([0, 1, 2, 3, 4, 5, 6], size=m, p=[0.06, 0.25, 0.20, 0.27, 0.05, 0.15, 0.02])
interviews["rhfo"] = np.where((interviews["wave"] == 7) & (rng.random(m) < 0.75), -1, rng.poisson(np.exp(-1.0 + 0.6 * health_level)))

# diseases diagnosed by a doctor (ph006d1 heart attack, d4 stroke, d5 diabetes, d6 lung disease, d10 cancer, d12 Parkinson, d16 dementia), 1 = mentioned
interviews["ph006d1"] = (rng.random(m) < 0.20 + 0.05 * cardiovascular[person]).astype(int)
interviews["ph006d4"] = (rng.random(m) < 0.08 + 0.08 * cardiovascular[person]).astype(int)
interviews["ph006d5"] = (rng.random(m) < 0.22).astype(int)
interviews["ph006d6"] = (rng.random(m) < 0.10 + 0.15 * (cause[person] == 5)).astype(int)
interviews["ph006d10"] = (rng.random(m) < 0.05 + 0.35 * cancer[person]).astype(int)
interviews["ph006d12"] = (rng.random(m) < 0.03).astype(int)
interviews["ph006d16"] = (rng.random(m) < 1 / (1 + np.exp(-(-3.0 + 0.6 * health_level + 0.05 * (age_death[person] - 80))))).astype(int)

# professional care at home: personal care and domestic tasks (hc032d1 and hc032d2 in waves 1-2, hc127d1 and hc127d2 in waves 5-9, not asked in wave 4)
interviews["home_personal"] = np.where(rng.random(m) < 0.07, -1, (rng.random(m) < 1 / (1 + np.exp(-(-2.0 + 1.0 * health_level)))).astype(int))
interviews["home_domestic"] = np.where(rng.random(m) < 0.07, -1, (rng.random(m) < 1 / (1 + np.exp(-(-1.6 + 0.8 * health_level)))).astype(int))
hc_names = {1: {"home_personal": "hc032d1", "home_domestic": "hc032d2"}, 2: {"home_personal": "hc032d1", "home_domestic": "hc032d2"}, 4: {}, 5: {"home_personal": "hc127d1", "home_domestic": "hc127d2"}, 6: {"home_personal": "hc127d1", "home_domestic": "hc127d2"}, 7: {"home_personal": "hc127d1", "home_domestic": "hc127d2"}, 8: {"home_personal": "hc127d1", "home_domestic": "hc127d2"}, 9: {"home_personal": "hc127d1", "home_domestic": "hc127d2"}}

# dementia is not asked in wave 1
ph_columns = {1: ["mergeid", "ph006d1", "ph006d4", "ph006d5", "ph006d6", "ph006d10", "ph006d12"], 2: ["mergeid", "ph006d1", "ph006d4", "ph006d5", "ph006d6", "ph006d10", "ph006d12", "ph006d16"]}

# one set of files per wave
for w in [1, 2, 4, 5, 6, 7, 8, 9]:
    interviews_w = interviews[interviews["wave"] == w]
    folder = os.path.join(raw_dir, "W" + str(w))
    os.makedirs(folder, exist_ok=True)
    # coverscreen
    interviews_w[["mergeid", "interview", "int_year", "int_month", "age_int", "hhsize", "partnerinhh"]].to_stata(os.path.join(folder, "sharew" + str(w) + "_rel9-0-0_cv_r.dta"), write_index=False, version=118)
    # health indicators; the number of chronic diseases is called chronicw1, chronicw2...
    interviews_w[["mergeid", "sphus", "chronic", "adl", "iadl", "mobility", "gali", "eurod", "orienti", "bmi", "maxgrip"]].rename(columns={"chronic": "chronicw" + str(w)}).to_stata(os.path.join(folder, "sharew" + str(w) + "_rel9-0-0_gv_health.dta"), write_index=False, version=118)
    # imputations: five copies of each person, the money amounts vary a little between implicates
    imputations_w = pd.concat([interviews_w.assign(implicat=k) for k in range(1, 6)], ignore_index=True)
    imputations_w["country"] = country[imputations_w["person"].to_numpy()]
    imputations_w["thinc"] = np.round(imputations_w["thinc"] * rng.normal(1, 0.05, len(imputations_w)))
    imputations_w["hnetw"] = np.round(imputations_w["hnetw"] * rng.normal(1, 0.05, len(imputations_w)))
    imputations_w[["mergeid", "country", "implicat", "thinc", "hnetw", "fdistress", "mstat", "nchild", "nursinghome", "hospital", "doctor", "isced", "rhfo"]].to_stata(os.path.join(folder, "sharew" + str(w) + "_rel9-0-0_gv_imputations.dta"), write_index=False, version=118)
    # physical health
    interviews_w[ph_columns.get(w, ph_columns[2])].to_stata(os.path.join(folder, "sharew" + str(w) + "_rel9-0-0_ph.dta"), write_index=False, version=118)
    # health care
    interviews_w[["mergeid"] + list(hc_names[w].keys())].rename(columns=hc_names[w]).to_stata(os.path.join(folder, "sharew" + str(w) + "_rel9-0-0_hc.dta"), write_index=False, version=118)
    print("  wave", w, "| regular interviews:", len(interviews_w))

# the folder where the notebooks write their outputs
os.makedirs(out_dir, exist_ok=True)

print("The fake files are in", os.path.abspath(raw_dir))
print("But keep in mind that they are only meant to test the code. Hence the results obtained on them mean nothing")
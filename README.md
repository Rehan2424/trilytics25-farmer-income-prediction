# Trilytics 2025: Farmer Income Prediction

1st place solution to the L&T Finance farmer income prediction case at [Trilytics 2025](https://iimcal.ac.in/programs/pgdba/beyond-curriculum/pgdba-conclave-trilytics), the analytics case competition organised by the PGDBA students of IIM Calcutta, IIT Kharagpur and ISI Kolkata.

We were a team of four Economics students from IIT Roorkee. The finals were held at IIM Calcutta on 10 August 2025, and teams from IIM Calcutta and IIM Sirmaur finished second and third ([results announced by L&T Finance](https://lab.ltfinance.com/?p=2704)).

Slides from our final presentation: [Trilytics25_Deck_IIT_Roorkee.pdf](docs/Trilytics25_Deck_IIT_Roorkee.pdf)

![title slide](assets/slide_title.jpg)

## Problem

L&T Finance lends to farmers. Many of them have little or no credit history, which makes it hard to judge whether they can repay. The task was to predict a farmer's total annual income from what L&T already knows about them:

- demographics
- land holding
- credit bureau data
- local weather
- village-level development indicators

Submissions were scored on MAPE, but the brief said the approach mattered more than the score.

The training data had 47,970 farmers from 17 states, 406 districts and 5,631 villages. We had to predict income for another 9,986.

## Approach

### Cleaning

Location, address type and ownership were usually missing together. We filled each gap from the closest group we could match on, starting at village level and moving up to district and then state.

Mandi names had a lot of spelling variants (Sonipat and Sonepat, Sengaon and Sengoan). We fixed these with fuzzy matching at an 85% similarity cutoff. Some mandi names also appear in more than one state, so we keyed them by state as well.

Everything else was imputed with MICE: 10 iterations of predictive mean matching with LightGBM, averaged over several imputed datasets. Many of the season columns (soil type, water bodies, agro-ecological zone) turned out to be identical from 2020 to 2022, so we merged them.

### External data

We added district-level data from the ICRISAT District Level Database and the Tata-Cornell Institute:

- land use and irrigation
- crop area and yields
- livestock
- fertiliser use
- rainfall and its variability
- water deficit
- socio-economic indicators

One of these, the district's sheep population, ended up among the stronger features in the final model. That shows how much livestock adds to farm income.

### Features

We added:

- land productivity
- loan burden relative to the village score
- a flag for farmers with a lot of land in a high-scoring village
- interaction terms: village agri category with socio-economic category, and ownership with marital status

We also fit a GAM with natural splines, mostly to understand the shape of the effects. Income rises roughly linearly with land, and higher rainfall variability pulls it down.

### Models

We trained on log income and exponentiated the predictions back.

| Model | Tuning | MAE (₹) | MAPE | R² |
|---|---|---|---|---|
| LightGBM (final) | Optuna + CV | 2.5 lakh | 0.210 | 0.901 |
| Random Forest | CV | 2.4 lakh | 0.205 | 0.917 |
| XGBoost | Optuna + CV | 2.8 lakh | 0.215 | 0.740 |
| GAM | | | 0.31 | 0.89 |

Random Forest had a slightly better MAPE, but we went with LightGBM. Most of the location columns (district, village, mandi) are high-cardinality categoricals. LightGBM can treat them as categories, while our Random Forest treated the label codes as ordered numbers. A 0.005 difference in MAPE didn't seem worth that.

We also kept the very high incomes in the training data. Dropping them gave a lower MAPE, but then the model under-predicts the high earners, and those are real farmers.

SHAP puts total agricultural land, district and non-agricultural income at the top, followed by the other location variables.

![model results and SHAP](assets/slide_model.jpg)

## Findings

Villages where at least 97% of households have electricity have a median income of ₹10 lakh, against ₹8 lakh for the rest (Mann-Whitney U, p < 0.001). This data can't show that electricity causes higher income. It does suggest that public infrastructure spending is a useful early signal of where incomes are rising.

![electricity access vs income](assets/slide_eda_electricity.jpg)

We built two scores for each village:

- a credit demand score from 10 features, such as non-agricultural income and infrastructure
- a creditworthiness score from 8 features, including land, income and number of active loans

We then mapped the villages that score high on both. Those are the places we suggested L&T expand into first.

![lending hotspots](assets/slide_eda_lending_hotspots.jpg)

Non-agricultural income is highest in the East (₹3.98 lakh on average) and Central (₹3.70 lakh) regions and lowest in the West (₹1.64 lakh).

## Recommendations

These come from the last part of the deck, with rough costings. The assumptions are in the appendix slides.

1. Go after the high-demand, high-creditworthiness villages first. There are about 4,275 such households. At 15% conversion and ₹50,000 per loan, that's roughly ₹3.2 crore of new loans for about ₹32 lakh in acquisition cost.
2. Give loan officers simple tools that explain the model's output in plain terms, and train them to use them. That's worth roughly ₹50 lakh a year in productivity, for ₹25 lakh up front.
3. Use public infrastructure investment as a leading indicator of where to expand. That's around ₹25 lakh of extra loans per region, for ₹20 lakh a year.
4. Move underwriting towards interpretable models like GAMs, so every decision comes with a reason. That saves around ₹12.5 lakh a year on bad loans, for a one-time ₹30 lakh.

## Repo contents

```
notebooks/01_eda_farmer_income.ipynb   EDA notebook
docs/Trilytics25_Deck_IIT_Roorkee.pdf  final presentation
assets/                                images used in this README
data/README.md                         notes on the data (not included)
```

The notebook is the one we worked in on Colab during the competition. It's exploratory, and some cells depend on earlier ones having run. I cleared all outputs before uploading because they showed customer-level data.

The dataset belongs to L&T Finance and was only shared with participants, so it isn't included here. If you have it, put the two CSVs listed in [data/README.md](data/README.md) in `data/` and run:

```
pip install -r requirements.txt
jupyter notebook notebooks/01_eda_farmer_income.ipynb
```

## Team

Dheerajpreet Singh, Rishit Gakhar, Anshit Das and Rehan Chouhan (IIT Roorkee, Economics).

Thanks to L&T Finance for the problem and data, and to the PGDBA team for running Trilytics.

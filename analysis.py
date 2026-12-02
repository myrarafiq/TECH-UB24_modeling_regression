"""
Used car prices: should the dealer buy this car?

The dealer buys at auction and resells on the lot. Getting a car ready
(inspection, reconditioning, detailing, lot time) costs about $1,500.

Rule: buy if the predicted lot price is higher than the auction price
plus $1,500. Otherwise pass.

Without a model, the only guess is the average sale price. That baseline
buys any car whose auction price plus $1,500 is below the average.
This script checks whether a linear regression does better, on cars it
was not fit to, and on 40 real auction lots.

Run from this folder:
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python analysis.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save image files; don't open a window
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Paths sit next to this script, so it works no matter which folder you run it from.
ROOT = Path(__file__).resolve().parent
SALES_PATH = ROOT / "used_car_sales.csv"
LOTS_PATH = ROOT / "auction_lots.csv"
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "outputs"

# $1,500 to get the car on the lot. Same cost for every car.
READY_COST = 1500

# 30% held out, as the assignment asks. The seed is fixed so the same
# 168 / 72 split comes back every run and the slides stay in sync with the code.
TEST_SIZE = 0.30
RANDOM_SEED = 42

# Sale price is the outcome. These are the columns the buyer can see at the auction.
FEATURE_COLUMNS = ["Mileage_K", "Age_Years", "Horsepower", "Accident_Yes", "Num_Owners"]


def money(value):
    """Format a dollar amount. Negatives use a minus sign, not accounting parentheses."""
    rounded = int(round(value))
    if rounded < 0:
        return f"-${abs(rounded):,}"
    return f"${rounded:,}"


def axis_dollars(value, _position):
    """Tick labels like $25k, so the chart reads as money at slide size."""
    return f"${value / 1000:.0f}k"


def load_sales():
    """Dealer's own lot sales. This is the only file used to fit the model."""
    sales = pd.read_csv(SALES_PATH)
    unexpected = set(sales["Accident"].unique()) - {"yes", "no"}
    if unexpected:
        raise ValueError(f"Unexpected Accident values: {unexpected}")

    # yes = 1, no = 0, so the coefficient is the dollar hit of an accident.
    # This recode is a fixed rule, not something learned from the data,
    # so it is fine to do it before the train/test split.
    sales["Accident_Yes"] = (sales["Accident"] == "yes").astype(int)
    return sales


def load_auction_lots():
    """40 cars from one auction. Used only to test the buy/pass rule, never to fit."""
    lots = pd.read_csv(LOTS_PATH)
    lots["Accident_Yes"] = (lots["Accident"] == "yes").astype(int)
    return lots


# ---------------------------------------------------------------------------
# Part 1. Split the data
# ---------------------------------------------------------------------------

def split_sales(sales):
    """Hold out 30% of the 240 sold cars. Fit on the other 70% only."""
    train, test = train_test_split(
        sales,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        shuffle=True,
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Part 2. Fit the model
# ---------------------------------------------------------------------------

def fit_model(train, features):
    """Ordinary least squares. statsmodels gives coefficients, p-values, and R²."""
    formula = "Sale_Price ~ " + " + ".join(features)
    return smf.ols(formula, data=train).fit()


def choose_model(train):
    """
    Fit every feature first. Drop a feature only if it is not related to
    price (high p-value) and adjusted R² does not get worse without it.

    Num_Owners fails that test. Its p-value is about 0.87, and adjusted R²
    ticks up when it is removed (about 0.869 to 0.870). Owner count mostly
    repeats age and mileage: older, higher-mileage cars have had more owners.
    Once those two are in the model, owner count does not change the prediction.

    Mileage and age also move together, but each still has a p-value far
    below 0.05, and dropping either one lowers adjusted R². Both stay.
    The model handed to the dealer, v1, is the one without Num_Owners.
    """
    full = fit_model(train, FEATURE_COLUMNS)
    kept = [col for col in FEATURE_COLUMNS if col != "Num_Owners"]
    v1 = fit_model(train, kept)
    return full, v1


# ---------------------------------------------------------------------------
# Part 3. Evaluate fit on the test cars
# ---------------------------------------------------------------------------

def rmse(actual, predicted):
    """Typical size of the miss, in dollars. Bigger misses count more."""
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def evaluate_on_test(train, test, model):
    """
    Score the baseline and v1 on the held-out cars only.

    The baseline predicts the training-set average for every car.
    It does not get to use the test-set average: that would be peeking
    at the cars it is being graded on.

    R² here uses sklearn's definition: 1 means perfect, 0 means 'no better
    than the average of these test cars.' The baseline can land slightly
    below 0, because the training average is a bit off for the test cars.
    """
    baseline_prediction = float(train["Sale_Price"].mean())
    model_prediction = model.predict(test)

    actual = test["Sale_Price"]
    baseline_column = np.full(len(test), baseline_prediction)

    scores = {
        "baseline_prediction": baseline_prediction,
        "baseline_r2": float(r2_score(actual, baseline_column)),
        "baseline_rmse": rmse(actual, baseline_column),
        "v1_r2": float(r2_score(actual, model_prediction)),
        "v1_rmse": rmse(actual, model_prediction),
        "actual": actual.to_numpy(),
        "predicted": np.asarray(model_prediction),
    }
    return scores


# ---------------------------------------------------------------------------
# Part 4. Make the decision
# ---------------------------------------------------------------------------

def decide(predicted_sale_price, auction_price, ready_cost=READY_COST):
    """
    Buy or pass for one car.

    Buy when the auction price plus the cost to get the car on the lot
    is below the predicted sale price. If the two sides are equal, pass:
    there is no expected margin left.
    """
    if predicted_sale_price > auction_price + ready_cost:
        return "buy"
    return "pass"


def score_rule(lots, predicted_sale_price):
    """
    Apply one rule to every auction lot.

    Profit is counted only on cars the rule buys:
        later sale price - auction price - $1,500
    A pass makes $0. 'Lose money' means that profit is negative.
    """
    decisions = [
        decide(prediction, auction)
        for prediction, auction in zip(predicted_sale_price, lots["Auction_Price"])
    ]
    bought = pd.Series(decisions) == "buy"
    profit_if_bought = (
        lots["Later_Sale_Price"] - lots["Auction_Price"] - READY_COST
    )
    profit = profit_if_bought.where(bought, 0)

    return {
        "decision": decisions,
        "bought": int(bought.sum()),
        "losers": int((profit < 0).sum()),
        "total_profit": float(profit.sum()),
        "profit": profit.to_numpy(),
    }


def evaluate_auction(train, lots, model):
    """Baseline uses the training average. v1 uses the model's prediction."""
    baseline_prediction = np.full(len(lots), float(train["Sale_Price"].mean()))
    model_prediction = np.asarray(model.predict(lots))

    baseline = score_rule(lots, baseline_prediction)
    v1 = score_rule(lots, model_prediction)
    return baseline, v1, model_prediction


# ---------------------------------------------------------------------------
# Part 5. Charts for the slides
# ---------------------------------------------------------------------------

def save_fit_chart(scores):
    """Predicted vs actual sale price on the test cars. The diagonal is a perfect call."""
    actual = scores["actual"]
    predicted = scores["predicted"]

    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())
    pad = (high - low) * 0.05
    low -= pad
    high += pad

    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    ax.scatter(predicted, actual, s=36, color="#1f4e79", alpha=0.85, zorder=3)
    ax.plot([low, high], [low, high], color="#555555", linewidth=1, linestyle="--", zorder=2)
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.xaxis.set_major_formatter(FuncFormatter(axis_dollars))
    ax.yaxis.set_major_formatter(FuncFormatter(axis_dollars))
    ax.set_xlabel("Predicted sale price", fontsize=13)
    ax.set_ylabel("Actual sale price", fontsize=13)
    ax.set_title("Test cars: predicted vs actual sale price", fontsize=15, pad=12)
    ax.tick_params(labelsize=11)
    ax.grid(True, color="#e6e6e6", zorder=0)
    ax.set_axisbelow(True)

    note = (
        f"v1:  R² {scores['v1_r2']:.3f},  typical error {money(scores['v1_rmse'])}\n"
        f"Average:  R² {scores['baseline_r2']:.3f},  typical error {money(scores['baseline_rmse'])}"
    )
    ax.text(
        0.04,
        0.96,
        note,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=11,
        color="#1a1a1a",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#cccccc"},
    )

    fig.tight_layout()
    path = FIG_DIR / "test_predicted_vs_actual.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def save_auction_chart(baseline, v1):
    """How many cars each rule buys, how many of those lose money, and total profit."""
    fig, axes = plt.subplots(
        1, 2, figsize=(11.2, 5.0), gridspec_kw={"width_ratios": [1.2, 1]}
    )

    labels = ["Cars bought", "Money-losing buys"]
    x = np.arange(len(labels))
    width = 0.36
    base_counts = [baseline["bought"], baseline["losers"]]
    v1_counts = [v1["bought"], v1["losers"]]

    bars_base = axes[0].bar(
        x - width / 2, base_counts, width, label="Average-price rule", color="#8a8a8a"
    )
    bars_v1 = axes[0].bar(
        x + width / 2, v1_counts, width, label="v1", color="#1f4e79"
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=12)
    axes[0].set_ylim(0, max(base_counts + v1_counts) + 6)
    axes[0].tick_params(labelsize=11)
    axes[0].legend(frameon=False, fontsize=11)
    axes[0].set_title("Out of 40 auction cars", fontsize=14)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    for bars in (bars_base, bars_v1):
        for bar in bars:
            height = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.35,
                f"{int(height)}",
                ha="center",
                va="bottom",
                fontsize=12,
            )

    profits = [baseline["total_profit"], v1["total_profit"]]
    profit_bars = axes[1].bar(
        ["Average-price rule", "v1"],
        profits,
        color=["#8a8a8a", "#1f4e79"],
        width=0.62,
    )
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].yaxis.set_major_formatter(FuncFormatter(axis_dollars))
    axes[1].set_title("Total profit", fontsize=14)
    axes[1].tick_params(labelsize=11)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    span = max(abs(min(profits)), abs(max(profits)))
    axes[1].set_ylim(-span * 1.45, span * 1.45)
    for bar, value in zip(profit_bars, profits):
        offset = span * 0.08
        y = value + offset if value >= 0 else value - offset
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            y,
            money(value),
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=12,
        )

    fig.tight_layout()
    path = FIG_DIR / "auction_comparison.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def coefficient_lines(model):
    """Plain-language reading of each coefficient. The intercept is not a real car."""
    names = {
        "Intercept": "Starting point (not a real car: 0 miles, 0 years, 0 hp)",
        "Mileage_K": "Each extra 1,000 miles, other features held the same",
        "Age_Years": "Each extra year of age, other features held the same",
        "Horsepower": "Each extra horsepower, other features held the same",
        "Accident_Yes": "Accident on the history report, other features held the same",
        "Num_Owners": "Each extra previous owner, other features held the same",
    }
    lines = []
    for name in model.params.index:
        lines.append(
            f"  {names.get(name, name)}: {money(model.params[name])} "
            f"(p = {model.pvalues[name]:.3f})"
        )
    return lines


def write_results(train, test, full, v1, scores, baseline, model_rule, fit_chart, auction_chart):
    """One text file with every number the slides use, so the deck can be checked against the code."""
    gap = model_rule["total_profit"] - baseline["total_profit"]
    lines = [
        "PART 1  Split",
        f"Sold cars: {len(train) + len(test)}",
        f"Training cars (fit the model): {len(train)}",
        f"Test cars (score the model, not used in the fit): {len(test)}",
        f"Split: {int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)}, random_state={RANDOM_SEED}",
        f"Training average sale price (the baseline guess): {money(scores['baseline_prediction'])}",
        "",
        "PART 2  Fit",
        "Full model features: Mileage_K, Age_Years, Horsepower, Accident_Yes, Num_Owners",
        f"Full model adjusted R²: {full.rsquared_adj:.3f}",
        f"Num_Owners coefficient: {money(full.params['Num_Owners'])}",
        f"Num_Owners p-value: {full.pvalues['Num_Owners']:.3f}",
        "v1 drops Num_Owners. Mileage and age stay because each is still significant.",
        f"v1 adjusted R² (training): {v1.rsquared_adj:.3f}",
        f"v1 R² (training, not adjusted): {v1.rsquared:.3f}",
        "v1 coefficients:",
        *coefficient_lines(v1),
        "",
        "PART 3  Test cars the model never saw",
        f"Baseline R²: {scores['baseline_r2']:.3f}",
        f"Baseline typical error (RMSE): {money(scores['baseline_rmse'])}",
        f"v1 R²: {scores['v1_r2']:.3f}",
        f"v1 typical error (RMSE): {money(scores['v1_rmse'])}",
        "",
        "PART 4  Auction, 40 cars, $1,500 ready cost",
        "Profit on a buy = later sale price - auction price - 1,500. A pass makes 0.",
        f"Baseline buys: {baseline['bought']}",
        f"Baseline money-losing buys: {baseline['losers']}",
        f"Baseline total profit: {money(baseline['total_profit'])}",
        f"v1 buys: {model_rule['bought']}",
        f"v1 money-losing buys: {model_rule['losers']}",
        f"v1 total profit: {money(model_rule['total_profit'])}",
        f"v1 minus baseline: {money(gap)}",
        "",
        f"Fit chart: {fit_chart.name}",
        f"Auction chart: {auction_chart.name}",
    ]
    text = "\n".join(lines) + "\n"
    path = OUT_DIR / "results.txt"
    path.write_text(text)
    print(text)
    return path


def save_lot_decisions(lots, model_prediction, baseline, model_rule):
    """Car-by-car record of what each rule did. Not needed on the slides."""
    table = lots.copy()
    table["Predicted_Sale_Price"] = model_prediction.round(0)
    table["Baseline_Decision"] = baseline["decision"]
    table["Model_Decision"] = model_rule["decision"]
    table["Profit_If_Bought"] = lots["Later_Sale_Price"] - lots["Auction_Price"] - READY_COST
    table["Baseline_Profit"] = baseline["profit"]
    table["Model_Profit"] = model_rule["profit"]
    path = OUT_DIR / "auction_decisions.csv"
    table.to_csv(path, index=False)
    return path


def main():
    FIG_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)

    # Part 1
    sales = load_sales()
    train, test = split_sales(sales)
    print(f"Part 1. {len(train)} training cars, {len(test)} test cars.")

    # Part 2
    full, v1 = choose_model(train)
    print(f"Part 2. Full adjusted R² {full.rsquared_adj:.3f}. v1 adjusted R² {v1.rsquared_adj:.3f}.")
    (OUT_DIR / "model_summary.txt").write_text(v1.summary().as_text() + "\n")

    # Part 3
    scores = evaluate_on_test(train, test, v1)
    print(
        f"Part 3. Test RMSE baseline {money(scores['baseline_rmse'])}, "
        f"v1 {money(scores['v1_rmse'])}."
    )

    # Part 4
    lots = load_auction_lots()
    baseline, model_rule, model_prediction = evaluate_auction(train, lots, v1)
    print(
        f"Part 4. Auction profit baseline {money(baseline['total_profit'])}, "
        f"v1 {money(model_rule['total_profit'])}."
    )
    save_lot_decisions(lots, model_prediction, baseline, model_rule)

    # Part 5
    fit_chart = save_fit_chart(scores)
    auction_chart = save_auction_chart(baseline, model_rule)
    write_results(train, test, full, v1, scores, baseline, model_rule, fit_chart, auction_chart)


if __name__ == "__main__":
    main()

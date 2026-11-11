"""Plain-language explanations of the concepts used in the study.

These are the "textbook" part of what RonGPT knows. Each entry is
    term: (other words people use for it, explanation)
and becomes one knowledge card (see mlstudy/knowledge.py). The explanations
describe how THIS study uses the concept, not only the general idea.
"""

GLOSSARY: dict[str, tuple[list[str], str]] = {
    "baseline": (["baselines", "reference", "no learning", "dummy"],
        "A baseline is a rule that involves no learning, used as the bar a model must clear. This study uses three: "
        "always predict the majority class (or the mean, for numbers; 'always up' for markets), predict the same as "
        "yesterday, and a random guess. A model that cannot beat them has not learned anything useful."),
    "majority baseline": (["majority", "most common class", "always up", "mean baseline"],
        "The majority baseline always predicts the most common class in the training data. For regression it "
        "predicts the training mean, and on market data it is 'always up', which is the same as buying and holding."),
    "same-as-yesterday baseline": (["same as yesterday", "persistence", "naive forecast", "yesterday"],
        "The same-as-yesterday baseline predicts that the next value equals the previous one. It only makes sense "
        "when rows are in time order, so it is reported as n/a for tables of patients, emails or game positions."),
    "random baseline": (["random guess", "coin flip", "chance"],
        "The random baseline guesses: a fair coin or die over the classes, or a randomly chosen training value for "
        "regression. It shows what pure chance scores on each metric."),
    "train/test split": (["train test split", "holdout", "test set", "training set", "unseen data"],
        "The data is divided into a training part the model learns from and a test part it never sees until the "
        "end. The score that counts is measured on the test part, because a model can score well on rows it has "
        "already seen simply by memorising them."),
    "cross-validation": (["cv", "k-fold", "folds", "inner cv", "validation"],
        "Cross-validation splits the TRAINING part into several folds. A candidate setting is fitted on all folds "
        "but one and checked on the remaining one, in turn, and the scores are averaged. The study uses it to "
        "choose hyperparameters without touching the test part."),
    "hyperparameter": (["hyperparameters", "settings", "tuning", "grid", "random search", "tune"],
        "A hyperparameter is a setting chosen before training, such as the number of neighbours in KNN or the "
        "depth of a tree. Each model has a grid of allowed values, and a random search tries a fixed number of "
        "combinations, scored by cross-validation."),
    "tuning budget": (["budget", "same budget", "n_candidates", "candidates", "fairness"],
        "The tuning budget is how many hyperparameter settings each model may try. It is the same for every model, "
        "so no method wins just because it was tuned harder. Every model's grid has at least that many settings."),
    "seed": (["seeds", "random seed", "repeat", "repeats", "reproducible", "reproducibility"],
        "A seed fixes the random numbers a run uses, which makes it repeatable. Each experiment is repeated with "
        "several seeds, and results are reported as the mean plus or minus the standard deviation over seeds."),
    "standard deviation": (["std", "error bar", "error bars", "whisker", "plus or minus", "spread"],
        "The standard deviation measures how much a score varies between repeated runs. The error bars and the "
        "'+/-' values in this study are one standard deviation over seeds."),
    "walk-forward": (["walk forward", "time series split", "expanding window", "no shuffling", "time-ordered"],
        "Walk-forward splitting is used for time-ordered data. The model trains on the past and is tested on the "
        "next block of time, then the window moves forward. Rows are never shuffled, so the future cannot leak "
        "into the past. A gap of one prediction horizon is left between training and test rows."),
    "data leakage": (["leakage", "leak", "look-ahead", "lookahead", "future information", "peeking"],
        "Data leakage is information from the future, or from the test part, reaching the model during training. "
        "It makes results look better than they really are, and it is the commonest reason a market model looks "
        "brilliant on paper. The study checks for it mechanically with `python run.py leakage`."),
    "overfitting": (["overfit", "memorising", "memorizing", "too flexible", "generalisation", "generalization"],
        "Overfitting means a model has learned the noise of its training rows instead of the general pattern, so "
        "it scores well on training data and worse on new data. The method pictures show it: train accuracy 1.00 "
        "next to a lower test accuracy."),
    "scaling": (["standardisation", "standardization", "normalisation", "normalization", "scaler", "standard scaler"],
        "Scaling rescales every feature to mean 0 and standard deviation 1. It is applied for KNN, SVM, logistic "
        "and linear regression, which depend on distances or penalties, and not for tree models. The scaler is "
        "fitted on training rows only, inside the pipeline."),
    "pipeline": (["imputer", "imputation", "missing values", "preprocessing"],
        "Each model runs inside a pipeline: fill missing values with the column median, scale if the model needs "
        "it, then the model. Because these steps are inside the pipeline they are learned from training rows only."),
    "accuracy": (["correct", "percent correct"],
        "Accuracy is the share of predictions that are correct. It is the main metric for the games and the market "
        "direction tasks. It can mislead when one class is much more common than the other."),
    "recall": (["sensitivity", "true positive rate", "missed cases"],
        "Recall is the share of actual positive cases the model finds. In the medical domain it answers: of the "
        "patients who are sick, how many did the model catch? It can be inflated by calling everyone sick, which "
        "is why ROC-AUC is used to rank the medical models."),
    "roc-auc": (["roc auc", "auc", "roc_auc", "area under the curve", "ranking quality"],
        "ROC-AUC measures how well a model ranks positive cases above negative ones, from 0.5 (no better than "
        "chance) to 1.0 (perfect). It does not depend on where the yes/no threshold is put."),
    "f1": (["f1 score", "f-score", "precision and recall"],
        "F1 combines recall and precision into one number between 0 and 1. It is the metric for spam detection, "
        "and the medical models are tuned on it."),
    "rmse": (["root mean squared error", "prediction error", "error"],
        "RMSE (root mean squared error) is the typical size of a regression model's error, in the units of the "
        "target: dollars for house prices, bikes per day for bike demand. Lower is better."),
    "net return": (["net_return", "after costs", "trading costs", "return", "profit", "cost_bps"],
        "Net return is the yearly return, after trading costs, of a paper strategy that holds the asset when the "
        "model predicts 'up' and holds cash otherwise. A cost is charged on every change of position. It is "
        "arithmetic on historical prices only: no orders are placed and no real money is involved."),
    "friedman test": (["friedman", "do the methods differ", "overall test"],
        "The Friedman test asks whether the methods differ at all. On each dataset the methods are ranked (1 is "
        "best), and the test checks whether their average ranks differ by more than chance would produce. Using "
        "ranks lets errors in dollars and accuracies be combined."),
    "nemenyi test": (["nemenyi", "post-hoc", "post hoc", "pairwise", "which methods differ"],
        "The Nemenyi test is the post-hoc test run after the Friedman test. It compares every pair of methods "
        "while accounting for the number of pairs. It is only interpreted if the Friedman test was significant."),
    "critical difference": (["cd", "ruler", "rank gap"],
        "The critical difference is how far apart two methods' average ranks must be to count as significantly "
        "different. On the rank chart it is the black bar: dots closer together than the bar are not "
        "significantly different."),
    "average rank": (["rank", "ranking", "ranks", "leaderboard position"],
        "A method's average rank is its rank on each dataset (1 for the best score) averaged over all datasets. "
        "Linear and logistic regression share one slot, because each only plays on its own kind of task."),
    "statistical significance": (["significant", "significance", "p-value", "p value", "alpha", "chance"],
        "A difference is called statistically significant when a test finds it unlikely to be produced by chance "
        "alone: its p-value is below the alpha level. The study only calls a difference real after such a test."),
    "corrected t-test": (["t-test", "nadeau", "bengio", "resampled t-test", "model vs baseline test"],
        "On each dataset the best model is tested against the best baseline. For shuffled splits the Nadeau-Bengio "
        "corrected t-test is used, because the seeds reuse the same data and an ordinary t-test would be "
        "over-confident. For walk-forward data a paired t-test over the separate test blocks is used."),
    "holm correction": (["holm", "multiple testing", "multiple comparisons", "corrected p"],
        "When many tests are run, some look significant by luck. The Holm correction raises the bar: the smallest "
        "p-value must clear the strictest threshold. It is applied across the per-dataset model-versus-baseline tests."),
    "non-overlapping windows": (["non overlapping", "overlap", "horizon", "long term labels"],
        "For the 3 to 12 month market tasks a sample is taken once per horizon, so the periods that two labels "
        "describe never overlap. Overlapping windows would count nearly the same outcome many times and make "
        "results look more certain than they are."),
    "pre-registration": (["plan", "frozen rules", "readme", "written before", "preregistration"],
        "The plan and its rules were written in the README before any code or results existed and were committed "
        "to git first. Judgment calls the plan left open, and any change made after seeing a result, are recorded "
        "in DECISIONS.md."),
}

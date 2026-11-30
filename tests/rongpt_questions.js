/* Question-answering check for RonGPT, run by tests/test_knowledge.py with Node.

   Each line is [question, the card (or cards) that must answer it]. "none"
   means RonGPT must say it does not know. The script prints one JSON line per
   question so the Python test can report exactly which ones failed.

   Usage: node tests/rongpt_questions.js <path to knowledge.js>
*/
"use strict";
const path = require("path");
const K = require(path.resolve(process.argv[2]));
const { createEngine } = require(path.resolve(__dirname, "../docs/rongpt.js"));
const engine = createEngine(K);

const CASES = [
  // everyday wording, texting and typos
  ["How was the experiment conducted?", ["setup-protocol"]],
  ["How were the models compared?", ["setup-comparison"]],
  ["how did u test the algorithms", ["setup-protocol"]],
  ["whats the best algorithm", ["overall-friedman", "overall-ranking"]],
  ["which technique won", ["overall-friedman", "overall-ranking"]],
  ["random forrest accuracy on heart disease", ["score-heart_disease-random_forest", "result-heart_disease"]],
  ["how does k nearest nieghbours work", ["method-knn"]],
  ["is boosting better than a tree", ["pair-gradient_boosting-decision_tree", "pair-decision_tree-gradient_boosting"]],
  ["how was the forest fire", ["none"]],
  // results
  ["Which method was best overall?", ["overall-friedman", "overall-ranking"]],
  ["which model won on bike share?", ["result-bike_share"]],
  ["best model for house prices", ["result-house_prices"]],
  ["how did knn do on spam", ["score-spam-knn"]],
  ["score of logistic regression on pingpong strategy", ["score-pingpong_strategy-logistic_regression"]],
  ["What was the SVM's accuracy on tic-tac-toe?", ["score-tic_tac_toe-svm"]],
  ["compare knn and svm on tic tac toe", ["score-tic_tac_toe-knn+score-tic_tac_toe-svm"]],
  // comparisons between methods
  ["svm vs random forest", ["pair-svm-random_forest", "pair-random_forest-svm"]],
  ["Is gradient boosting better than a decision tree?", ["pair-gradient_boosting-decision_tree", "pair-decision_tree-gradient_boosting"]],
  ["how good is the random forest overall", ["overall-random_forest"]],
  // methods and concepts
  ["how does XGBoost work", ["method-gradient_boosting"]],
  ["what does the random forest tune", ["method-random_forest-tuning"]],
  ["what are the weaknesses of a decision tree", ["method-decision_tree-pros"]],
  ["what is walk-forward", ["concept-walk-forward"]],
  ["what is rmse", ["concept-rmse"]],
  ["what is overfitting", ["concept-overfitting"]],
  ["explain the Friedman test", ["concept-friedman-test"]],
  // setup
  ["how many seeds", ["setup-seeds"]],
  ["whats the trading cost", ["setup-markets", "concept-net-return"]],
  ["which baselines are used", ["setup-baselines", "concept-baseline"]],
  ["what is the tuning budget", ["setup-budget", "concept-tuning-budget"]],
  // decisions, rules, leakage
  ["how did you check for leakage", ["leakage", "concept-data-leakage"]],
  ["why was the tuning metric changed", ["change"]],
  ["why 4000 rows for house prices", ["decision-5"]],
  ["what are the rules", ["rules", "concept-pre-registration"]],
  // how to use the project
  ["how do I run the whole study", ["howto-run"]],
  ["how can I change the stocks", ["howto-tickers"]],
  // details of the runs
  ["what settings were chosen for random forest on spam", ["params-spam-random_forest"]],
  ["how long did the svm take on house prices", ["time-house_prices"]],
  ["how many rows does tic tac toe have", ["size-tic_tac_toe"]],
  // about itself
  ["who are you", ["rongpt-who"]],
  ["what can't you do", ["rongpt-limits"]],
  // things it must NOT answer
  ["what is the capital of France", ["none"]],
  ["should I buy bitcoin", ["none"]],
  ["write me a poem about cats", ["none"]],
];

for (const [question, accepted] of CASES) {
  const result = engine.ask(question);
  const got = result.known ? result.cards.map((c) => c.id).join("+") : "none";
  // "change" accepts any card whose id starts with it (those ids are numbered).
  const ok = accepted.some((a) => got === a || (a === "change" && got.startsWith("change-")));
  console.log(JSON.stringify({ question, got, accepted, ok }));
}

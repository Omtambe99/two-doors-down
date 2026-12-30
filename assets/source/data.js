// Every number drawn in a figure lives here, with the place it comes from.
//   W = our worklog (docs/worklog.md is the public copy)
//   D = the methodology document we submitted
//   H = Harsh's hand-off notes (summarised in solution/src/teammate_harsh_markam/README.md)
//   C = our report on the cheap filter (its table is in docs/experiments.md)
window.DATA = {
  // public leaderboard after each idea (W). Early scores were only ever noted to three decimals.
  journey: [
    { label: "First baseline", score: "0.951" },
    { label: "Better search, two-stage model", score: "0.975" },
    { label: "France left blank, on purpose", score: "0.842", fr: true },
    { label: "A model trained on synthetic France", score: "0.978", fr: true },
    { label: "MiniLM reads every pair", score: "0.984121" },
    { label: "xlm-roberta-large reads them too", score: "0.986294" },
    { label: "The same reader, on France", score: "0.988816", fr: true },
    { label: "Ask who else claims the record", score: "0.989509" },
    { label: "Wider candidates, two rescue passes", score: "0.990875" },
    { label: "Fewer candidates, France self-training", score: "0.990913", last: true },
  ],
  // predicted before upload vs what the leaderboard said (W; first row's prediction from H). Units: 1e-5 of F0.5.
  forecast: [
    { label: "Recover pairs the pruner dropped", p: 32, lo: 15, hi: 45, a: 28, approx: true },
    { label: "Keep a wider candidate set", p: 18, lo: 4, hi: 30, a: 17.4 },
    { label: "Recover pairs the search never found", p: 63, lo: 40, hi: 72, a: 66.9 },
    { label: "The same for France, plus a filter", p: 15, a: -12.5, miss: true },
    { label: "A gentler filter", p: 1, lo: -1.9, hi: 5.2, a: -1.2 },
    { label: "Self-training on France", p: 3, lo: -6, hi: 5, a: 5.0 },
  ],
  // cheap-filter trade-off: [candidates per test S1, validation F0.5 change x 1e-5] (C, coarse table plus the fine grid around the chosen points)
  frontier: {
    US: [[5.774, 0], [5.592, 0], [5.287, 0.1], [5.036, 0.2], [4.793, 0.2], [4.660, -0.2], [4.501, -0.4], [4.381, -0.8], [4.363, -0.92], [4.299, -1.7], [4.176, -3.1], [4.080, -4.4], [3.945, -6.9], [3.813, -10.1], [3.741, -14.1], [3.700, -19.0]],
    IN: [[6.355, 0], [6.201, 0], [5.955, 0], [5.744, -0.1], [5.516, -0.1], [5.373, -1.0], [5.169, -0.8], [5.078, -0.98], [4.946, -2.0], [4.749, -3.5], [4.498, -6.5], [4.359, -9.4], [4.135, -15.1], [3.910, -28.7], [3.808, -43.9], [3.752, -56.9]],
  },
};

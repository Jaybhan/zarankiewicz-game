// Reads {"boards": ["0110/1001/...", ...]} on stdin and prints what game/zlogic.js
// computes for each board, so tests can compare it with the Python implementation.
const fs = require("fs");
const Z = require(process.argv[2]);
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const results = input.boards.map((text) => {
  const board = Z.stringToBoard(text);
  const v = Z.findViolations(board);
  return {
    count: v.count,
    cells: v.cells.map((row) => row.map((x) => (x ? 1 : 0)).join("")).join("/"),
    score: Z.score(board),
    ones: Z.countOnes(board),
    roundtrip: Z.boardToString(board),
  };
});
process.stdout.write(JSON.stringify({
  results,
  optima: Z.OPTIMA,
  optimum_4_4: Z.optimum(4, 4),
  optimum_6_4: Z.optimum(6, 4),
  optimum_2_9: Z.optimum(2, 9),
  optimum_9_9: Z.optimum(9, 9),
  applied: Z.boardToString(Z.applyMoves(3, 3, [[0, 0], [1, 1], [0, 0], [2, 2]])),
}));

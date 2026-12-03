// проверка: движок приложения считает то же самое, что и модель при обучении
const fs = require("fs"), path = require("path");
const M = new Function(fs.readFileSync(path.join(__dirname, "../web/model.js"), "utf8") + ";return MODEL")();
const bot = require("../web/engine.js")(M), ref = require("./ref.json");
const out = bot.check(ref.ids);
const err = Math.max(...ref.logits.map((v, i) => Math.abs(v - out[i])));
console.log("расхождение:", err);
if (!(err < 0.05)) process.exit(1);
(async () => {
  for (const q of ["привет", "что такое солнце"]) { const t = Date.now(); console.log(q, "->", await bot(q), `(${Date.now() - t} мс)`); }
})();

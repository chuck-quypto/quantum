// Builds report/index.html (published page) and docs/field-map.md from report/data.js.
// Usage: node report/build.js
const fs = require("fs");
const path = require("path");
const D = require("./data.js");

const here = __dirname;
const dataSrc = fs.readFileSync(path.join(here, "data.js"), "utf8").replace(/\nif \(typeof module[\s\S]*$/, "\n");
const tpl = fs.readFileSync(path.join(here, "template.html"), "utf8");
fs.writeFileSync(path.join(here, "index.html"), tpl.replace("/*__DATA__*/", () => dataSrc));

const EV = { hw: "real hardware", sim: "simulation", formal: "machine-checked proof", theory: "theory", vendor: "vendor claim" };
const OPEN = { open: "open", partial: "partly open", closed: "nothing released" };
const REACH = { laptop: "laptop", colab: "Colab", none: "out of reach" };

let md = [];
const p = (s = "") => md.push(s);
p("# AI × Quantum Field Map");
p();
p(`As of ${D.asOf}. Generated from \`report/data.js\`; edit that file and run \`node report/build.js\`.`);
p();
p("## Four findings");
p();
D.summary.forEach((s) => { p(`**${s.h}.** ${s.p}`); p(); });
p("## Five threads worth pulling");
p();
D.threads.forEach((t) => { p(`- **${t.n}. ${t.h}.** ${t.p} Experiments: ${t.ex}.`); });
p();
p("## The research, in plain language");
D.groups.forEach((g) => {
  p();
  p(`### ${g.name}`);
  p();
  p(`_${g.dir === "ai4q" ? "AI for quantum" : "Quantum for AI"}._ ${g.note}`);
  p();
  D.research.filter((r) => r.g === g.id).forEach((r) => {
    p(`**[${r.t}](${r.url})**  `);
    p(`${r.who}, ${r.when}. Evidence: ${EV[r.ev]}. Code: ${OPEN[r.open]}. Rerun: ${REACH[r.reach]}.${r.sec ? " Read secondhand." : ""}  `);
    p(`${r.syn}  `);
    p(`*The catch.* ${r.catch}${r.more ? "  " : ""}`);
    if (r.more) p(r.more.map((m) => `[${m[0]}](${m[1]})`).join(" · "));
    p();
  });
});
const S = D.stack;
p("## One workbench");
p();
p(S.verdict);
p();
p("### Architecture, top to bottom");
p();
S.layers.forEach((L) => p(`- **${L.name}:** ${L.items.join("; ")}`));
p();
const kv = (title, rows) => { p(`### ${title}`); p(); rows.forEach((r) => p(`- **${r[0]}.** ${r[1]}`)); p(); };
kv("Core environment", S.core);
kv("GPU environment", S.gpu);
kv("Agents and tools", S.agents);
p("### Kept out of the core"); p(); S.avoid.forEach((x) => p(`- ${x}`)); p();
p("### House rules"); p(); S.rules.forEach((x) => p(`- ${x}`)); p();
p("### What each machine is for"); p();
p("| Where | Good for | Cost |"); p("|---|---|---|");
S.compute.forEach((r) => p(`| ${r[0]} | ${r[1]} | ${r[2]} |`));
p(); p(S.ultraNote); p();
p("### Repository layout"); p(); p("```"); S.tree.forEach((x) => p(x)); p("```"); p();
p("## Starter experiments");
p();
p(D.order);
p();
D.experiments.forEach((x) => {
  p(`### ${x.id}. ${x.t}`);
  p();
  p(`Thread ${x.thread}${x.first ? " · start here" : ""}${x.stretch ? " · stretch" : ""}`);
  p();
  p(`- **Goal.** ${x.goal}`);
  p(`- **Stack.** ${x.stack}`);
  p(`- **Compute.** ${x.compute}`);
  p(`- **Publishes.** ${x.pub}`);
  p();
});
p("## Articles to write");
p();
D.articles.forEach((a) => p(`${a.n}. **${a.t}.** ${a.p} Draws on: ${a.from}.`));
p();
p("## Caveats on this map");
p();
D.caveats.forEach((c) => p(`- ${c}`));
p();

fs.mkdirSync(path.join(here, "..", "docs"), { recursive: true });
fs.writeFileSync(path.join(here, "..", "docs", "field-map.md"), md.join("\n"));
console.log(`research entries: ${D.research.length}, experiments: ${D.experiments.length}, articles: ${D.articles.length}`);

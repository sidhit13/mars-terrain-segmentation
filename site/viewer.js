const $ = (id) => document.getElementById(id);
const names = { unet: "U-Net", deeplab: "DeepLabV3+", safety: "The safety rule", labels: "Human labels" };
const percent = (x) => (x > 0 && x < 0.01 ? "under 1%" : x < 1 && x >= 0.995 ? "over 99%" : `${Math.round(x * 100)}%`);
let examples = [];
let current = 0;

function show() {
  const example = examples[current];
  const model = document.querySelector("input[name=model]:checked").value;
  const isLabels = model === "labels";
  $("missed").disabled = isLabels;
  const onlyMissed = $("missed").checked && !isLabels;

  $("photo").src = `examples/${example.slug}.webp`;
  $("photo").alt = `Curiosity navigation camera photo: ${example.caption}`;
  $("layer").src = `examples/${example.slug}-${model}${onlyMissed ? "-missed" : ""}.webp`;

  let text;
  if (isLabels) {
    text = "Human labels, made by volunteers. Uncolored ground is where they disagreed or left it blank.";
  } else {
    const { match, missed } = example.scores[model];
    text = onlyMissed
      ? `Red marks sand or big rock that ${names[model].replace("The", "the")} called soil or bedrock: ${percent(missed)} of the hazard area in this photo.`
      : `${names[model]} agrees with ${percent(match)} of the labeled ground in this photo, and calls ${percent(missed)} of the hazard area safe.`;
  }
  $("readout").textContent = text;
  document.querySelectorAll("#thumbs button").forEach((b, i) => b.setAttribute("aria-pressed", i === current));
}

$("wipe").addEventListener("input", (e) => $("stage").style.setProperty("--wipe", `${e.target.value}%`));
$("controls").addEventListener("change", show);
$("controls").addEventListener("submit", (e) => e.preventDefault());

fetch("examples/examples.json")
  .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
  .then((data) => {
    examples = data;
    data.forEach((example, i) => {
      const button = document.createElement("button");
      button.type = "button";
      const img = new Image(192, 192);
      img.src = `examples/${example.slug}-thumb.webp`;
      img.alt = "";
      button.append(img, example.caption);
      button.addEventListener("click", () => { current = i; show(); });
      $("thumbs").append(button);
    });
    show();
  })
  .catch(() => { $("readout").textContent = "The other photos couldn't be loaded. Reload the page to try again."; });

const results = [{"model":"text","condition":"clean","accuracy":0.6705394190871369,"macroF1":0.6698927554844213},{"model":"text","condition":"no_text","accuracy":0.5172890733056709,"macroF1":0.34092980856882404},{"model":"text","condition":"no_image","accuracy":0.6705394190871369,"macroF1":0.6698927554844213},{"model":"text","condition":"shuffled_text","accuracy":0.49405255878284926,"macroF1":0.4930594876414832},{"model":"image","condition":"clean","accuracy":0.8110650069156293,"macroF1":0.8109316717677428},{"model":"image","condition":"no_text","accuracy":0.8110650069156293,"macroF1":0.8109316717677428},{"model":"image","condition":"no_image","accuracy":0.5172890733056709,"macroF1":0.34092980856882404},{"model":"image","condition":"shuffled_text","accuracy":0.8110650069156293,"macroF1":0.8109316717677428},{"model":"late_fusion","condition":"clean","accuracy":0.8210235131396957,"macroF1":0.8208752594025355},{"model":"late_fusion","condition":"no_text","accuracy":0.8110650069156293,"macroF1":0.8109316717677428},{"model":"late_fusion","condition":"no_image","accuracy":0.6705394190871369,"macroF1":0.6698927554844213},{"model":"late_fusion","condition":"shuffled_text","accuracy":0.7656984785615492,"macroF1":0.7655836760942671}];
const conditions = document.querySelector('#condition');
const table = document.querySelector('#condition-results');
const names = {late_fusion: 'Late fusion', image: 'Image only', text: 'Caption only'};
function render() {
  table.replaceChildren();
  for (const model of Object.keys(names)) {
    const result = results.find(item => item.model === model && item.condition === conditions.value);
    if (!result) continue;
    const row = table.insertRow();
    const title = document.createElement('th');
    title.scope = 'row';
    title.textContent = names[model];
    row.append(title);
    row.insertCell().textContent = result.macroF1.toFixed(4);
    row.insertCell().textContent = result.accuracy.toFixed(4);
  }
}
conditions.addEventListener('change', render);
render();

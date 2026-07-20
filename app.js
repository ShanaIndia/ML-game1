/**
 * AI vs. Code: The Diagnostic Lab
 * Game controllers, clinical logic, and browser-based neural network.
 */

// Global App State
const state = {
  currentScreen: 'intro', // intro, level1, level2, level3
  level1Mode: 'clean', // clean, trial
  
  // Patient datasets
  level1CleanData: [],
  level1TrialData: [],
  level2TrainingData: [], // User labeled patients
  level2TestData: [], // Noisy test patients to diagnose
  sandboxData: [],
  
  // Traditional rule builder conditions
  // Rule format: { field: 'x'|'y', op: '>'|'<', val: number }
  rules: [],
  ruleIdCounter: 0,
  
  // ML diagnostic states
  mlModel: null,
  labelingIndex: 0,
  labelingList: [], // Labeled patients array
  isTraining: false,
  mlAccuracy: 0,

  // Sandbox states
  sbModelType: 'complex', // linear, complex
  sbModel: null,
  sbPaintColor: 'yellow', // yellow (high-risk), blue (healthy)
  sbIsTraining: false,
  
  // Color configuration
  colors: {
    bg: '#080b12',
    highRisk: '#f43f5e',
    healthy: '#10b981',
    unlabeled: '#475569',
    gridLine: 'rgba(255, 255, 255, 0.02)',
    boundaryHighRisk: 'rgba(244, 63, 94, 0.12)',
    boundaryHealthy: 'rgba(16, 185, 129, 0.06)',
    text: '#94a3b8'
  }
};

// --- CLIENT-SIDE ML MODELS ---

// Normalize functions
// BP: [90, 180] -> [0, 1]
// Cholesterol: [120, 300] -> [0, 1]
const normBP = (bp) => (bp - 90) / 90;
const normChol = (chol) => (chol - 120) / 180;

// Linear Classifier (Logistic Regression)
class LogisticRegression {
  constructor() {
    this.w1 = Math.random() * 0.4 - 0.2;
    this.w2 = Math.random() * 0.4 - 0.2;
    this.bias = Math.random() * 0.4 - 0.2;
    this.lr = 0.25;
  }

  sigmoid(z) {
    return 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
  }

  predict(x1, x2) {
    const z = this.w1 * x1 + this.w2 * x2 + this.bias;
    return this.sigmoid(z);
  }

  trainStep(data) {
    let totalLoss = 0;
    let dw1 = 0, dw2 = 0, db = 0;
    
    data.forEach(p => {
      const x1 = normBP(p.x);
      const x2 = normChol(p.y);
      const y = p.label; // 1 = high risk, 0 = healthy
      
      const pred = this.predict(x1, x2);
      const err = pred - y;
      
      totalLoss += - (y * Math.log(pred + 1e-15) + (1 - y) * Math.log(1 - pred + 1e-15));
      
      dw1 += err * x1;
      dw2 += err * x2;
      db += err;
    });
    
    const m = data.length;
    this.w1 -= this.lr * (dw1 / m);
    this.w2 -= this.lr * (dw2 / m);
    this.bias -= this.lr * (db / m);
    
    return totalLoss / m;
  }
}

// Deep Neural Network (2 inputs -> 4 hidden -> 4 hidden -> 1 output)
class NeuralNetwork {
  constructor() {
    this.lr = 0.2;
    
    // Weight matrices initialized randomly
    this.W1 = Array.from({ length: 4 }, () => Array.from({ length: 2 }, () => Math.random() * 1.5 - 0.75));
    this.b1 = Array.from({ length: 4 }, () => 0);
    
    this.W2 = Array.from({ length: 4 }, () => Array.from({ length: 4 }, () => Math.random() * 1.5 - 0.75));
    this.b2 = Array.from({ length: 4 }, () => 0);
    
    this.W3 = Array.from({ length: 1 }, () => Array.from({ length: 4 }, () => Math.random() * 1.5 - 0.75));
    this.b3 = Array.from({ length: 1 }, () => 0);
  }

  sigmoid(x) {
    return 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, x))));
  }

  tanh(x) {
    return Math.tanh(x);
  }

  predict(x1, x2) {
    const x = [x1, x2];
    
    // Layer 1
    const h1 = [];
    for (let i = 0; i < 4; i++) {
      let sum = this.b1[i];
      for (let j = 0; j < 2; j++) sum += this.W1[i][j] * x[j];
      h1.push(this.tanh(sum));
    }
    
    // Layer 2
    const h2 = [];
    for (let i = 0; i < 4; i++) {
      let sum = this.b2[i];
      for (let j = 0; j < 4; j++) sum += this.W2[i][j] * h1[j];
      h2.push(this.tanh(sum));
    }
    
    // Layer 3 (Output)
    let z3 = this.b3[0];
    for (let j = 0; j < 4; j++) z3 += this.W3[0][j] * h2[j];
    
    return this.sigmoid(z3);
  }

  trainStep(data) {
    let totalLoss = 0;
    
    let gW3 = [[0, 0, 0, 0]];
    let gb3 = [0];
    let gW2 = Array.from({ length: 4 }, () => Array.from({ length: 4 }, () => 0));
    let gb2 = [0, 0, 0, 0];
    let gW1 = Array.from({ length: 4 }, () => Array.from({ length: 2 }, () => 0));
    let gb1 = [0, 0, 0, 0];

    data.forEach(p => {
      const x = [normBP(p.x), normChol(p.y)];
      const y = p.label;
      
      // Forward propagation
      const z1 = [];
      const a1 = [];
      for (let i = 0; i < 4; i++) {
        let sum = this.b1[i];
        for (let j = 0; j < 2; j++) sum += this.W1[i][j] * x[j];
        z1.push(sum);
        a1.push(this.tanh(sum));
      }
      
      const z2 = [];
      const a2 = [];
      for (let i = 0; i < 4; i++) {
        let sum = this.b2[i];
        for (let j = 0; j < 4; j++) sum += this.W2[i][j] * a1[j];
        z2.push(sum);
        a2.push(this.tanh(sum));
      }
      
      let z3 = this.b3[0];
      for (let j = 0; j < 4; j++) z3 += this.W3[0][j] * a2[j];
      const a3 = this.sigmoid(z3);
      
      totalLoss += - (y * Math.log(a3 + 1e-15) + (1 - y) * Math.log(1 - a3 + 1e-15));

      // Backpropagation
      const d3 = a3 - y;
      for (let j = 0; j < 4; j++) gW3[0][j] += d3 * a2[j];
      gb3[0] += d3;
      
      const d2 = [];
      for (let i = 0; i < 4; i++) {
        const back = this.W3[0][i] * d3;
        d2.push(back * (1 - a2[i] * a2[i]));
      }
      for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) gW2[i][j] += d2[i] * a1[j];
        gb2[i] += d2[i];
      }
      
      const d1 = [];
      for (let i = 0; i < 4; i++) {
        let back = 0;
        for (let j = 0; j < 4; j++) back += this.W2[j][i] * d2[j];
        d1.push(back * (1 - a1[i] * a1[i]));
      }
      for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 2; j++) gW1[i][j] += d1[i] * x[j];
        gb1[i] += d1[i];
      }
    });

    const m = data.length;
    
    // Updates weights
    for (let j = 0; j < 4; j++) this.W3[0][j] -= this.lr * (gW3[0][j] / m);
    this.b3[0] -= this.lr * (gb3[0] / m);
    
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) this.W2[i][j] -= this.lr * (gW2[i][j] / m);
      this.b2[i] -= this.lr * (gb2[i] / m);
    }
    
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 2; j++) this.W1[i][j] -= this.lr * (gW1[i][j] / m);
      this.b1[i] -= this.lr * (gb1[i] / m);
    }
    
    return totalLoss / m;
  }
}

// --- PATIENT CONSTRUCTORS ---

function generateCleanRegistry() {
  const data = [];
  // 5 Healthy patients: low BP (95-115), low cholesterol (130-180)
  for (let i = 0; i < 5; i++) {
    data.push({
      x: Math.floor(Math.random() * 20) + 95,
      y: Math.floor(Math.random() * 50) + 130,
      label: 0, // Healthy
      classified: null
    });
  }
  // 5 High Risk patients: high BP (145-175), high cholesterol (230-290)
  for (let i = 0; i < 5; i++) {
    data.push({
      x: Math.floor(Math.random() * 30) + 145,
      y: Math.floor(Math.random() * 60) + 230,
      label: 1, // High Risk
      classified: null
    });
  }
  return data;
}

function generateTrialRegistry() {
  const data = [];
  // Noisy diagonal risk distribution: norm_BP + norm_Chol > 1.0 -> High Risk
  while (data.length < 50) {
    const bp = Math.floor(Math.random() * 85) + 90; // 90 to 175
    const chol = Math.floor(Math.random() * 170) + 120; // 120 to 290
    
    const x1 = normBP(bp);
    const x2 = normChol(chol);
    const score = x1 + x2;
    
    // Exclude borderline points to create a slightly cleaner diagonal corridor
    if (Math.abs(score - 1.0) < 0.08) continue;
    
    const label = score > 1.0 ? 1 : 0;
    
    data.push({
      x: bp,
      y: chol,
      label: label,
      classified: null
    });
  }
  return data;
}

// --- APP ROUTING & VIEWS ---

function switchScreen(screenId) {
  document.querySelectorAll('.screen').forEach(s => s.classList.remove('active'));
  const target = document.getElementById(`screen-${screenId}`);
  if (target) target.classList.add('active');
  
  state.currentScreen = screenId;
  
  // Progress indicators
  document.querySelectorAll('.progress-step').forEach(step => step.classList.remove('active'));
  const stepInd = document.getElementById(`step-indicator-${screenId}`);
  if (stepInd) {
    stepInd.classList.add('active');
    
    if (screenId === 'level2') {
      document.getElementById('step-indicator-level1').classList.add('completed');
    } else if (screenId === 'level3') {
      document.getElementById('step-indicator-level1').classList.add('completed');
      document.getElementById('step-indicator-level2').classList.add('completed');
    }
  }
  
  if (screenId === 'level1') {
    initLevel1();
  } else if (screenId === 'level2') {
    initLevel2();
  } else if (screenId === 'level3') {
    initLevel3();
  }
}

// --- LEVEL 1: TRADITIONAL LOGIC ---

function initLevel1() {
  state.level1Mode = 'clean';
  state.level1CleanData = generateCleanRegistry();
  state.level1TrialData = generateTrialRegistry();
  state.rules = [];
  state.ruleIdCounter = 0;
  
  const batchLabel = document.getElementById('crystal-batch-label');
  batchLabel.className = 'batch-pill-clean';
  batchLabel.innerText = 'Clean Registry';
  
  document.getElementById('traditional-accuracy').innerText = '0%';
  document.getElementById('traditional-sorted').innerText = '0/10';
  document.getElementById('level1-task-desc').innerHTML = 'Analyze the patients. Build static logic rules to diagnose them and get 100% accuracy.';
  
  document.getElementById('btn-next-level1-storm').classList.add('hidden');
  document.getElementById('btn-go-to-level2').classList.add('hidden');
  document.getElementById('btn-run-traditional').classList.remove('hidden');

  const ruleContainer = document.getElementById('rules-list');
  ruleContainer.innerHTML = '';
  addRuleRow();
  
  drawPlot('canvas-traditional', state.level1CleanData, null, null);
}

function addRuleRow() {
  const container = document.getElementById('rules-list');
  const id = state.ruleIdCounter++;
  
  const row = document.createElement('div');
  row.className = 'rule-row';
  row.id = `rule-row-${id}`;
  
  // Custom dropdown boundaries for medical metrics
  row.innerHTML = `
    <span class="rule-operator">${container.children.length === 0 ? 'IF' : 'OR IF'}</span>
    <select class="dropdown rule-field" onchange="updateSliderRanges(this); evaluateLevel1RulesVisuals()">
      <option value="x">Blood Pressure</option>
      <option value="y">Cholesterol</option>
    </select>
    <select class="dropdown rule-op" onchange="evaluateLevel1RulesVisuals()">
      <option value=">">&gt;</option>
      <option value="<">&lt;</option>
    </select>
    <div class="slider-container">
      <input type="range" class="rule-slider" min="90" max="180" value="130" oninput="updateSliderLabel(this); evaluateLevel1RulesVisuals()">
      <span class="slider-val">130</span>
    </div>
    <button class="btn-remove-rule" onclick="removeRuleRow(${id})" ${container.children.length === 0 ? 'style="visibility: hidden;"' : ''}>
      <svg viewBox="0 0 24 24" width="18" height="18" stroke="currentColor" stroke-width="2" fill="none"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
    </button>
  `;
  
  container.appendChild(row);
  evaluateLevel1RulesVisuals();
}

function removeRuleRow(id) {
  const row = document.getElementById(`rule-row-${id}`);
  if (row) {
    row.remove();
    const container = document.getElementById('rules-list');
    if (container.children.length > 0) {
      container.children[0].querySelector('.rule-operator').innerText = 'IF';
    }
    evaluateLevel1RulesVisuals();
  }
}

function updateSliderRanges(select) {
  const row = select.closest('.rule-row');
  const slider = row.querySelector('.rule-slider');
  
  if (select.value === 'x') {
    slider.min = 90;
    slider.max = 180;
    slider.value = 130;
  } else {
    slider.min = 120;
    slider.max = 300;
    slider.value = 210;
  }
  updateSliderLabel(slider);
}

function updateSliderLabel(slider) {
  slider.nextElementSibling.innerText = slider.value;
}

function getRulesFromDOM() {
  const rules = [];
  document.querySelectorAll('.rule-row').forEach(row => {
    const field = row.querySelector('.rule-field').value;
    const op = row.querySelector('.rule-op').value;
    const val = parseInt(row.querySelector('.rule-slider').value);
    rules.push({ field, op, val });
  });
  return rules;
}

function checkRuleMatch(patient, rules) {
  if (rules.length === 0) return false;
  // OR logic between rule criteria
  for (let rule of rules) {
    const val = patient[rule.field];
    if (rule.op === '>') {
      if (val > rule.val) return true;
    } else {
      if (val < rule.val) return true;
    }
  }
  return false;
}

function evaluateLevel1RulesVisuals() {
  const rules = getRulesFromDOM();
  const dataset = state.level1Mode === 'clean' ? state.level1CleanData : state.level1TrialData;
  drawPlot('canvas-traditional', dataset, null, rules);
}

function runTraditionalProgram() {
  const rules = getRulesFromDOM();
  const dataset = state.level1Mode === 'clean' ? state.level1CleanData : state.level1TrialData;
  let correct = 0;
  
  dataset.forEach(p => {
    const match = checkRuleMatch(p, rules);
    p.classified = match ? 1 : 0;
    if (p.classified === p.label) correct++;
  });
  
  const accuracy = Math.round((correct / dataset.length) * 100);
  document.getElementById('traditional-accuracy').innerText = `${accuracy}%`;
  document.getElementById('traditional-sorted').innerText = `${dataset.length}/${dataset.length}`;
  
  drawPlot('canvas-traditional', dataset, null, rules, true);
  
  if (state.level1Mode === 'clean') {
    if (accuracy === 100) {
      document.getElementById('btn-run-traditional').classList.add('hidden');
      document.getElementById('btn-next-level1-storm').classList.remove('hidden');
      document.getElementById('level1-task-desc').innerHTML = '<strong>Registry Analyzed: 100% Accuracy!</strong> You successfully found a diagnostic criteria that identifies high-risk patients. Now, load the real clinical trial database to test its limits.';
    } else {
      alert(`Accuracy is only ${accuracy}%. Adjust the slider values. Tip: Heart risk patients have Blood Pressure > 130 or Cholesterol > 210.`);
    }
  } else {
    // Clinical trial evaluation
    if (accuracy >= 90) {
      document.getElementById('level1-task-desc').innerHTML = `<strong>Registry Analyzed: Accuracy ${accuracy}%!</strong> You fitted the trial data. Let's see how much faster AI handles this in Level 2.`;
      document.getElementById('btn-run-traditional').classList.add('hidden');
      document.getElementById('btn-go-to-level2').classList.remove('hidden');
    } else {
      document.getElementById('level1-task-desc').innerHTML = `<strong>Trial Diagnostic Accuracy: ${accuracy}%</strong>. Notice how your straight horizontal or vertical lines cut off diagonal data awkwardly! Real patient indicators interact together. Proceed to Level 2 and let AI learn the combined boundary automatically.`;
      document.getElementById('btn-go-to-level2').classList.remove('hidden');
    }
  }
}

function enterStormMode() {
  state.level1Mode = 'trial';
  const label = document.getElementById('crystal-batch-label');
  label.className = 'batch-pill-storm';
  label.innerText = 'Clinical Trial Registry';
  
  document.getElementById('traditional-accuracy').innerText = '0%';
  document.getElementById('traditional-sorted').innerText = '0/50';
  document.getElementById('level1-task-desc').innerHTML = '<strong>Clinical Trial Active:</strong> The patients now have mixed, overlapping BP and Cholesterol indicators. Can you build an axis-aligned staircase of rules to fit this diagonal boundary? Try it, or skip to AI mode.';
  
  document.getElementById('btn-next-level1-storm').classList.add('hidden');
  document.getElementById('btn-run-traditional').classList.remove('hidden');
  
  evaluateLevel1RulesVisuals();
}

// --- LEVEL 2: MACHINE LEARNING LOGIC ---

function initLevel2() {
  state.level2TestData = generateTrialRegistry();
  state.level2TrainingData = [];
  state.labelingIndex = 0;
  state.isTraining = false;
  state.mlModel = new LogisticRegression();
  
  // Pick 10 representative patients from test set to act as labeled training examples
  state.labelingList = [];
  const healthy = state.level2TestData.filter(d => d.label === 0);
  const highRisk = state.level2TestData.filter(d => d.label === 1);
  
  for (let i = 0; i < 5; i++) {
    state.labelingList.push(healthy[i]);
    state.labelingList.push(highRisk[i]);
  }
  state.labelingList.sort(() => Math.random() - 0.5);
  
  // UI configs
  document.getElementById('ml-labeling-box').classList.remove('hidden');
  document.getElementById('active-crystal-container').classList.remove('hidden');
  document.getElementById('labeling-done-message').classList.add('hidden');
  
  const trainBtn = document.getElementById('btn-train-ml');
  trainBtn.classList.add('disabled');
  trainBtn.disabled = true;
  trainBtn.innerText = 'Train AI Classifier';
  
  document.getElementById('btn-run-ml-test').classList.add('hidden');
  document.getElementById('btn-go-to-level3').classList.add('hidden');
  
  document.getElementById('ml-accuracy').innerText = '0%';
  document.getElementById('ml-sorted').innerText = '0/50';
  document.getElementById('ml-epoch').innerText = '0 / 200';
  document.getElementById('ml-loss').innerText = '--';
  document.getElementById('training-progress-fill').style.width = '0%';
  
  showNextLabelingPatient();
  drawPlot('canvas-ml', state.level2TestData, state.level2TrainingData, null);
}

function showNextLabelingPatient() {
  if (state.labelingIndex < state.labelingList.length) {
    const p = state.labelingList[state.labelingIndex];
    document.getElementById('label-count').innerText = `${state.labelingIndex} / 10`;
    document.getElementById('detail-lum').innerText = p.x;
    document.getElementById('detail-vib').innerText = p.y;
    
    drawPlot('canvas-ml', state.level2TestData, state.level2TrainingData, null, false, p);
  } else {
    document.getElementById('label-count').innerText = '10 / 10';
    document.getElementById('active-crystal-container').classList.add('hidden');
    document.getElementById('labeling-done-message').classList.remove('hidden');
    
    const trainBtn = document.getElementById('btn-train-ml');
    trainBtn.classList.remove('disabled');
    trainBtn.disabled = false;
    
    drawPlot('canvas-ml', state.level2TestData, state.level2TrainingData, null);
  }
}

function labelActivePatient(label) {
  const patient = state.labelingList[state.labelingIndex];
  
  state.level2TrainingData.push({
    x: patient.x,
    y: patient.y,
    label: label
  });
  
  // Remove from test set so it's not plotted twice
  const idx = state.level2TestData.indexOf(patient);
  if (idx > -1) state.level2TestData.splice(idx, 1);
  
  state.labelingIndex++;
  showNextLabelingPatient();
}

function trainMLModel() {
  if (state.isTraining) return;
  state.isTraining = true;
  
  const trainBtn = document.getElementById('btn-train-ml');
  trainBtn.classList.add('disabled');
  trainBtn.disabled = true;
  trainBtn.innerText = 'Adjusting Synaptic Weights...';
  
  let epoch = 0;
  const maxEpochs = 200;
  
  function trainLoop() {
    if (epoch >= maxEpochs) {
      state.isTraining = false;
      trainBtn.innerText = 'AI Diagnostic Model Trained!';
      document.getElementById('btn-run-ml-test').classList.remove('hidden');
      return;
    }
    
    let loss = 0;
    for (let i = 0; i < 5; i++) {
      loss = state.mlModel.trainStep(state.level2TrainingData);
      epoch++;
    }
    
    document.getElementById('ml-epoch').innerText = `${epoch} / ${maxEpochs}`;
    document.getElementById('ml-loss').innerText = loss.toFixed(4);
    document.getElementById('training-progress-fill').style.width = `${(epoch / maxEpochs) * 100}%`;
    
    drawPlot('canvas-ml', state.level2TestData, state.level2TrainingData, null, false, null, state.mlModel);
    
    requestAnimationFrame(trainLoop);
  }
  
  trainLoop();
}

function runMLSortingEvaluation() {
  let correct = 0;
  
  state.level2TestData.forEach(p => {
    const x1 = normBP(p.x);
    const x2 = normChol(p.y);
    const pred = state.mlModel.predict(x1, x2);
    p.classified = pred >= 0.5 ? 1 : 0;
    
    if (p.classified === p.label) correct++;
  });
  
  const accuracy = Math.round((correct / state.level2TestData.length) * 100);
  state.mlAccuracy = accuracy;
  
  document.getElementById('ml-accuracy').innerText = `${accuracy}%`;
  document.getElementById('ml-sorted').innerText = `${state.level2TestData.length}/${state.level2TestData.length}`;
  
  drawPlot('canvas-ml', state.level2TestData, state.level2TrainingData, null, true, null, state.mlModel);
  
  document.getElementById('btn-run-ml-test').classList.add('hidden');
  document.getElementById('btn-go-to-level3').classList.remove('hidden');
  
  document.getElementById('ml-instructions').innerHTML = `
    <strong>AI Diagnosis Complete: Accuracy ${accuracy}%</strong><br>
    The model successfully identified high-risk patients across the entire trial, automatically accounting for clinical noise. Let's head to the Sandbox for free play.
  `;
}

// --- LEVEL 3: SANDBOX LOGIC ---

function initLevel3() {
  state.sandboxData = [];
  state.sbIsTraining = false;
  
  // Set default patient groupings (a diagonal cluster)
  state.sandboxData = [
    { x: 105, y: 150, label: 0 },
    { x: 110, y: 160, label: 0 },
    { x: 100, y: 170, label: 0 },
    { x: 165, y: 260, label: 1 },
    { x: 170, y: 250, label: 1 },
    { x: 160, y: 270, label: 1 },
    
    { x: 105, y: 260, label: 0 },
    { x: 110, y: 270, label: 0 },
    { x: 100, y: 250, label: 0 },
    { x: 165, y: 150, label: 1 },
    { x: 170, y: 160, label: 1 },
    { x: 160, y: 140, label: 1 }
  ];
  
  instantiateSandboxModel();
  drawSandbox();
}

function instantiateSandboxModel() {
  const type = document.getElementById('select-sb-model').value;
  state.sbModelType = type;
  
  if (type === 'linear') {
    state.sbModel = new LogisticRegression();
    document.getElementById('linear-help').classList.remove('hidden');
    document.getElementById('complex-help').classList.add('hidden');
  } else {
    state.sbModel = new NeuralNetwork();
    document.getElementById('linear-help').classList.add('hidden');
    document.getElementById('complex-help').classList.remove('hidden');
  }
  
  document.getElementById('sb-accuracy').innerText = '--';
  document.getElementById('sb-epochs').innerText = '0';
}

function trainSandboxModel() {
  if (state.sbIsTraining || state.sandboxData.length === 0) return;
  state.sbIsTraining = true;
  
  const btn = document.getElementById('btn-sb-train');
  btn.classList.add('disabled');
  btn.disabled = true;
  btn.innerText = 'AI Learning...';
  
  let epoch = 0;
  const maxEpochs = state.sbModelType === 'linear' ? 300 : 800;
  
  function loop() {
    if (epoch >= maxEpochs || !state.sbIsTraining) {
      state.sbIsTraining = false;
      btn.classList.remove('disabled');
      btn.disabled = false;
      btn.innerText = 'Train Model';
      return;
    }
    
    const steps = state.sbModelType === 'linear' ? 5 : 15;
    for (let i = 0; i < steps; i++) {
      state.sbModel.trainStep(state.sandboxData);
      epoch++;
    }
    
    let correct = 0;
    state.sandboxData.forEach(p => {
      const pred = state.sbModel.predict(normBP(p.x), normChol(p.y));
      const cls = pred >= 0.5 ? 1 : 0;
      if (cls === p.label) correct++;
    });
    const acc = Math.round((correct / state.sandboxData.length) * 100);
    
    document.getElementById('sb-accuracy').innerText = `${acc}%`;
    document.getElementById('sb-epochs').innerText = epoch;
    
    drawSandbox();
    requestAnimationFrame(loop);
  }
  
  loop();
}

function drawSandbox() {
  const canvas = document.getElementById('canvas-sandbox');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;
  
  ctx.fillStyle = state.colors.bg;
  ctx.fillRect(0, 0, w, h);
  
  // 1. Plot Background Grid boundary landscape
  if (state.sbModel) {
    const res = 8;
    for (let gx = 0; gx < w; gx += res) {
      for (let gy = 0; gy < h; gy += res) {
        // Map canvas pixels back to BP [90, 180] and Chol [120, 300] values
        const bp = 90 + ((gx + res/2) / w) * 90;
        const chol = 120 + (1 - (gy + res/2) / h) * 180;
        
        const score = state.sbModel.predict(normBP(bp), normChol(chol));
        
        if (score >= 0.5) {
          ctx.fillStyle = `rgba(244, 63, 94, ${0.12 * (score - 0.5) * 2})`;
        } else {
          ctx.fillStyle = `rgba(16, 185, 129, ${0.08 * (0.5 - score) * 2})`;
        }
        ctx.fillRect(gx, gy, res, res);
      }
    }
  }
  
  // 2. Draw grid
  ctx.strokeStyle = state.colors.gridLine;
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    ctx.beginPath();
    ctx.moveTo((w / 4) * i, 0);
    ctx.lineTo((w / 4) * i, h);
    ctx.stroke();
    
    ctx.beginPath();
    ctx.moveTo(0, (h / 4) * i);
    ctx.lineTo(w, (h / 4) * i);
    ctx.stroke();
  }
  
  // 3. Draw patients
  state.sandboxData.forEach(p => {
    // Convert BP [90, 180] -> X pixel
    const cx = ((p.x - 90) / 90) * w;
    // Convert Chol [120, 300] -> Y pixel
    const cy = h - (((p.y - 120) / 180) * h);
    
    ctx.beginPath();
    ctx.arc(cx, cy, 7, 0, 2 * Math.PI);
    if (p.label === 1) {
      ctx.fillStyle = state.colors.highRisk;
      ctx.shadowColor = state.colors.highRisk;
      ctx.shadowBlur = 6;
    } else {
      ctx.fillStyle = state.colors.healthy;
      ctx.shadowColor = state.colors.healthy;
      ctx.shadowBlur = 6;
    }
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  });
}

function handleSandboxClick(e) {
  const canvas = document.getElementById('canvas-sandbox');
  const rect = canvas.getBoundingClientRect();
  
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  
  const cx = (e.clientX - rect.left) * scaleX;
  const cy = (e.clientY - rect.top) * scaleY;
  
  // Translate pixels to medical scale
  const bp = Math.round(90 + (cx / canvas.width) * 90);
  const chol = Math.round(120 + (1 - (cy / canvas.height)) * 180);
  
  const label = state.sbPaintColor === 'yellow' ? 1 : 0;
  
  state.sandboxData.push({ x: bp, y: chol, label: label });
  
  if (!state.sbIsTraining) {
    for (let i = 0; i < 20; i++) {
      state.sbModel.trainStep(state.sandboxData);
    }
    let correct = 0;
    state.sandboxData.forEach(p => {
      const pred = state.sbModel.predict(normBP(p.x), normChol(p.y));
      const cls = pred >= 0.5 ? 1 : 0;
      if (cls === p.label) correct++;
    });
    const acc = Math.round((correct / state.sandboxData.length) * 100);
    document.getElementById('sb-accuracy').innerText = `${acc}%`;
  }
  
  drawSandbox();
}

function clearSandbox() {
  state.sandboxData = [];
  state.sbIsTraining = false;
  instantiateSandboxModel();
  drawSandbox();
}

// --- GENERAL CANVAS DISPATCHER ---

function drawPlot(canvasId, mainData, labeledData, rules, animateEvaluation = false, activeLabelingItem = null, mlModel = null) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;
  
  ctx.fillStyle = state.colors.bg;
  ctx.fillRect(0, 0, w, h);
  
  // 1. Shading from rule matching (Traditional)
  if (rules && rules.length > 0) {
    const res = 8;
    for (let gx = 0; gx < w; gx += res) {
      for (let gy = 0; gy < h; gy += res) {
        const bp = 90 + (gx + res/2) / w * 90;
        const chol = 120 + (1 - (gy + res/2) / h) * 180;
        
        const isHighRisk = checkRuleMatch({ x: bp, y: chol }, rules);
        ctx.fillStyle = isHighRisk ? state.colors.boundaryHighRisk : state.colors.boundaryHealthy;
        ctx.fillRect(gx, gy, res, res);
      }
    }
  }
  
  // 2. Shading from ML Model output (AI Level)
  if (mlModel) {
    const res = 8;
    for (let gx = 0; gx < w; gx += res) {
      for (let gy = 0; gy < h; gy += res) {
        const bp = 90 + (gx + res/2) / w * 90;
        const chol = 120 + (1 - (gy + res/2) / h) * 180;
        
        const score = mlModel.predict(normBP(bp), normChol(chol));
        if (score >= 0.5) {
          ctx.fillStyle = `rgba(244, 63, 94, ${0.12 * (score - 0.5) * 2})`;
        } else {
          ctx.fillStyle = `rgba(16, 185, 129, ${0.08 * (0.5 - score) * 2})`;
        }
        ctx.fillRect(gx, gy, res, res);
      }
    }
  }
  
  // 3. Grid Lines
  ctx.strokeStyle = state.colors.gridLine;
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    ctx.beginPath();
    ctx.moveTo((w / 4) * i, 0);
    ctx.lineTo((w / 4) * i, h);
    ctx.stroke();
    
    ctx.beginPath();
    ctx.moveTo(0, (h / 4) * i);
    ctx.lineTo(w, (h / 4) * i);
    ctx.stroke();
  }
  
  // 4. Labeled Patients Plot
  if (labeledData) {
    labeledData.forEach(p => {
      const cx = ((p.x - 90) / 90) * w;
      const cy = h - (((p.y - 120) / 180) * h);
      
      ctx.beginPath();
      ctx.arc(cx, cy, 6, 0, 2 * Math.PI);
      ctx.fillStyle = p.label === 1 ? state.colors.highRisk : state.colors.healthy;
      ctx.fill();
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    });
  }
  
  // 5. Patient Registry Dots
  mainData.forEach(p => {
    const cx = ((p.x - 90) / 90) * w;
    const cy = h - (((p.y - 120) / 180) * h);
    
    let fill = state.colors.unlabeled;
    let stroke = 'rgba(255, 255, 255, 0.25)';
    let radius = 5;
    
    if (animateEvaluation && p.classified !== null) {
      fill = p.classified === 1 ? state.colors.highRisk : state.colors.healthy;
      radius = 6;
      stroke = p.classified === p.label ? '#10b981' : '#f43f5e';
    } else {
      if (canvasId === 'canvas-traditional') {
        fill = p.label === 1 ? state.colors.highRisk : state.colors.healthy;
      }
    }
    
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, 2 * Math.PI);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = animateEvaluation ? 2 : 1;
    ctx.stroke();
  });
  
  // 6. Pulse/Focus active labeling patient
  if (activeLabelingItem) {
    const cx = ((activeLabelingItem.x - 90) / 90) * w;
    const cy = h - (((activeLabelingItem.y - 120) / 180) * h);
    
    ctx.beginPath();
    ctx.arc(cx, cy, 9, 0, 2 * Math.PI);
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 2;
    ctx.stroke();
    
    ctx.beginPath();
    ctx.arc(cx, cy, 13, 0, 2 * Math.PI);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.3)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

// --- BOOTSTRAP EVENT LISTENERS ---

window.addEventListener('DOMContentLoaded', () => {
  document.getElementById('btn-start-game').addEventListener('click', () => switchScreen('level1'));
  
  // Level 1 (Rules)
  document.getElementById('btn-add-rule').addEventListener('click', addRuleRow);
  document.getElementById('btn-run-traditional').addEventListener('click', runTraditionalProgram);
  document.getElementById('btn-next-level1-storm').addEventListener('click', enterStormMode);
  document.getElementById('btn-go-to-level2').addEventListener('click', () => switchScreen('level2'));
  
  // Level 2 (ML)
  document.getElementById('btn-label-stable').addEventListener('click', () => labelActivePatient(0));
  document.getElementById('btn-label-energized').addEventListener('click', () => labelActivePatient(1));
  document.getElementById('btn-train-ml').addEventListener('click', trainMLModel);
  document.getElementById('btn-run-ml-test').addEventListener('click', runMLSortingEvaluation);
  document.getElementById('btn-go-to-level3').addEventListener('click', () => switchScreen('level3'));
  
  // Sandbox
  document.getElementById('select-sb-model').addEventListener('change', () => {
    instantiateSandboxModel();
    drawSandbox();
  });
  
  document.getElementById('btn-sb-yellow').addEventListener('click', () => {
    state.sbPaintColor = 'yellow';
    document.getElementById('btn-sb-yellow').classList.add('active');
    document.getElementById('btn-sb-blue').classList.remove('active');
  });
  
  document.getElementById('btn-sb-blue').addEventListener('click', () => {
    state.sbPaintColor = 'blue';
    document.getElementById('btn-sb-blue').classList.add('active');
    document.getElementById('btn-sb-yellow').classList.remove('active');
  });
  
  document.getElementById('btn-sb-train').addEventListener('click', trainSandboxModel);
  document.getElementById('btn-sb-clear').addEventListener('click', clearSandbox);
  
  const sbCanvas = document.getElementById('canvas-sandbox');
  sbCanvas.addEventListener('mousedown', handleSandboxClick);
});

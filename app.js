// ----------------------------
// MÓDULO 1: ANALIZADOR DE HERIDAS (Teachable Machine TF.js)
// ----------------------------
const MODEL_FOLDER = "model_wounds";
const MODEL_URL = `${MODEL_FOLDER}/model.json`;
const METADATA_URL = `${MODEL_FOLDER}/metadata.json`;

const imageInput = document.getElementById("fileInput");
const imagePreview = document.getElementById("preview");
const analyzeBtn = document.getElementById("analyzeBtn");
const woundResult = document.getElementById("woundResults");

const woundTypeEl = document.getElementById("woundType");
const woundSeverityEl = document.getElementById("woundSeverity");
const woundRecEl = document.getElementById("woundRec");
const woundConfEl = document.getElementById("woundConf");

let tmModel = null;
let maxPredictions = 0;

analyzeBtn.disabled = true;
woundResult.innerHTML = `<p>Cargando modelo de heridas...</p>`;

async function loadTMModel() {
  try {
    tmModel = await tmImage.load(MODEL_URL, METADATA_URL);
    maxPredictions = tmModel.getTotalClasses();
    analyzeBtn.disabled = false;
    woundResult.innerHTML = `<p>Modelo de heridas listo. Sube una imagen para analizar.</p>`;
    console.log("Modelo Teachable Machine cargado ✅");
  } catch (err) {
    console.error("Error cargando modelo TM:", err);
    woundResult.innerHTML = `<p>No se pudo cargar el modelo de heridas.</p>`;
  }
}

loadTMModel();

imageInput.addEventListener("change", () => {
  const file = imageInput.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (e) => {
    imagePreview.src = e.target.result;
    imagePreview.style.display = "block";
    woundTypeEl.textContent = "—";
    woundSeverityEl.textContent = "—";
    woundRecEl.textContent = "—";
    woundConfEl.textContent = "—";
    woundResult.innerHTML = "";
  };
  reader.readAsDataURL(file);
});

analyzeBtn.addEventListener("click", async () => {
  if (!imagePreview.src) {
    woundResult.innerHTML = `<p>Sube primero una imagen.</p>`;
    return;
  }
  woundResult.innerHTML = `<p>Analizando imagen con el modelo...</p>`;

  if (!tmModel) {
    woundResult.innerHTML = `<p>Modelo no disponible.</p>`;
    return;
  }

  try {
    const predictions = await tmModel.predict(imagePreview);
    predictions.sort((a, b) => b.probability - a.probability);
    const top = predictions[0];

    const label = top.className || top.class || top.label;
    const conf = (top.probability * 100).toFixed(1) + "%";

    const severityMap = {
      "cortadura leve": "Leve",
      "raspadura": "Leve",
      "quemadura": "Moderada",
      "quemadura leve": "Leve",
      "cortadura profunda": "Alta",
      "piel sana": "Ninguna"
    };

    const adviceMap = {
      "cortadura leve": "Limpia con agua y jabón. Aplica desinfectante y cubre con vendaje.",
      "raspadura": "Lava la zona y deja secar. Aplica ungüento si es necesario.",
      "quemadura": "Enfría con agua fría y busca atención si es extensa.",
      "quemadura leve": "Enfría con agua fría y evita pomadas irritantes.",
      "cortadura profunda": "Acude a urgencias; podría requerir sutura.",
      "piel sana": "No se detectó lesión visible."
    };

    const normalizedLabel = label.toLowerCase();
    const mappedSeverity = severityMap[normalizedLabel] || "Desconocida";
    const mappedAdvice = adviceMap[normalizedLabel] || "Monitorea la herida y busca atención si empeora.";

    woundTypeEl.textContent = label;
    woundConfEl.textContent = conf;
    woundSeverityEl.textContent = mappedSeverity;
    woundRecEl.textContent = mappedAdvice;

    woundResult.innerHTML = `
      <h3>Resultado del Análisis</h3>
      <p><strong>Clase:</strong> ${label} — <small>${conf}</small></p>
      <p><strong>Severidad estimada:</strong> ${mappedSeverity}</p>
      <p><strong>Recomendación:</strong> ${mappedAdvice}</p>
    `;
  } catch (err) {
    console.error("Error al predecir con el modelo:", err);
    woundResult.innerHTML = `<p>Error al analizar la imagen.</p>`;
  }
});



// ----------------------------
// MÓDULO 2: Predict-Med real con TensorFlow.js (mejorado)
// ----------------------------
const ageInput = document.getElementById("age");
const tempInput = document.getElementById("temp");
const daysInput = document.getElementById("days");
const symptomsContainer = document.getElementById("symptomsContainer"); // solo para UI
const predictBtn2 = document.getElementById("predictBtn");
const resetBtn2 = document.getElementById("resetBtn");

const predictResultBox = document.getElementById("predictResult");
const diagSummary = document.getElementById("diagSummary");
const urgency = document.getElementById("urgency");
const advice = document.getElementById("advice");

let medicalData = [];
let medicalModel = null;

// --- Map para tus diagnósticos ---
const diagnosisMap = {
  "Infección respiratoria leve": "Gripe / infección",
  "Gripe / Influenza": "Gripe / infección",
  "Deshidratación": "Deshidratación",
  "Malestar gastrointestinal": "Malestar gastrointestinal",
  "Dolor inespecífico": "Dolor inespecífico"
};

let symptomVocab = [];  // se llenará automáticamente desde el JSON
const diagnosisVocab = [
  "Gripe / infección", "Deshidratación", "Malestar gastrointestinal", "Dolor inespecífico",
  "Asma exacerbada", "Infección urinaria severa", "Migraña crónica", "Alergia aguda",
  "Fiebre tifoidea", "Anemia severa", "Bronquitis crónica", "Conjuntivitis severa"
];

// --- Convertir síntomas a vector --- 
function symptomsToVector(symptoms) {
  return symptomVocab.map(s => symptoms.includes(s) ? 1 : 0);
}

// --- Convertir diagnóstico a vector ---
function diagnosisToVector(diagnosis) {
  return diagnosisVocab.map(d => d === diagnosis ? 1 : 0);
}

// --- Preparar dataset para entrenamiento ---
function prepareDataset() {
  // Generar symptomVocab automáticamente desde todos los datos
  const allSymptoms = new Set();
  medicalData.forEach(sample => sample.symptoms.forEach(s => allSymptoms.add(s.toLowerCase())));
  symptomVocab = Array.from(allSymptoms);

  const xs = [];
  const ys = [];

  medicalData.forEach(sample => {
    const numFeatures = [
      sample.age / 100,
      sample.temperature / 42,
      sample.days / 30
    ];
    const symptomFeatures = symptomsToVector(sample.symptoms.map(s => s.toLowerCase()));
    xs.push([...numFeatures, ...symptomFeatures]);

    const mappedDiagnosis = diagnosisMap[sample.diagnosis] || "Dolor inespecífico";
    ys.push(diagnosisToVector(mappedDiagnosis));
  });

  return { xs: tf.tensor2d(xs), ys: tf.tensor2d(ys) };
}

// --- Crear modelo ---
function createModel(inputSize, outputSize) {
  const model = tf.sequential();
  model.add(tf.layers.dense({ units: 64, activation: 'relu', inputShape: [inputSize] }));
  model.add(tf.layers.dense({ units: 32, activation: 'relu' }));
  model.add(tf.layers.dense({ units: outputSize, activation: 'softmax' }));
  model.compile({
    optimizer: tf.train.adam(0.01),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy']
  });
  return model;
}

// --- Entrenar modelo ---
async function trainMedicalModel() {
  const { xs, ys } = prepareDataset();
  medicalModel = createModel(xs.shape[1], ys.shape[1]);
  diagSummary.textContent = "Entrenando IA médica en navegador...";
  await medicalModel.fit(xs, ys, {
    epochs: 50,
    batchSize: 16,
    shuffle: true,
    validationSplit: 0.1,
    callbacks: {
      onEpochEnd: (epoch, logs) => console.log(`Epoch ${epoch+1}: loss=${logs.loss.toFixed(3)}, acc=${logs.acc.toFixed(3)}`)
    }
  });
  console.log("Modelo médico entrenado ✅");
  diagSummary.textContent = "IA médica lista. Ingresa datos para predecir.";
}

// --- Predicción ---
function predictMedical(inputSample) {
  const numFeatures = [
    inputSample.age / 100,
    inputSample.temperature / 42,
    inputSample.days / 30
  ];
  const symptomFeatures = symptomsToVector(inputSample.symptoms.map(s => s.toLowerCase()));
  const inputTensor = tf.tensor2d([ [...numFeatures, ...symptomFeatures] ]);

  const prediction = medicalModel.predict(inputTensor);
  const predArray = prediction.arraySync()[0];
  const maxIndex = predArray.indexOf(Math.max(...predArray));

  return {
    diagnosis: diagnosisVocab[maxIndex],
    confidence: (predArray[maxIndex] * 100).toFixed(1) + "%"
  };
}

// --- Event listeners ---
predictBtn2.addEventListener("click", () => {
  const age = parseInt(ageInput.value);
  const temp = parseFloat(tempInput.value);
  const days = parseInt(daysInput.value);

  // Leer síntomas seleccionados
  const selectedSymptoms = Array.from(symptomsContainer.querySelectorAll("input[type=checkbox]:checked")).map(cb => cb.value);

  if (!age || !temp || !days || selectedSymptoms.length === 0) {
    alert("Por favor completa todos los campos.");
    return;
  }

  predictResultBox.style.display = "block";
  diagSummary.textContent = "Analizando datos con IA médica...";
  urgency.textContent = "—";
  advice.textContent = "—";

  setTimeout(() => {
    const result = predictMedical({ age, temperature: temp, days, symptoms: selectedSymptoms });
    diagSummary.textContent = result.diagnosis;
    urgency.textContent = "Confianza: " + result.confidence;
    advice.textContent = "Resultado generado por IA médica entrenada en navegador.";
  }, 500);
});

resetBtn2.addEventListener("click", () => {
  ageInput.value = "";
  tempInput.value = "";
  daysInput.value = "";

  symptomsContainer.querySelectorAll("input[type=checkbox]").forEach(cb => cb.checked = false);

  diagSummary.textContent = "—";
  urgency.textContent = "—";
  advice.textContent = "—";

  predictResultBox.style.display = "none";
});

// --- Inicializar dataset y modelo ---
async function initMedicalModule() {
  try {
    predictResultBox.style.display = "block";
    diagSummary.textContent = "Cargando IA médica...";
    const res = await fetch('medical_dataset.json');
    medicalData = await res.json();
    console.log("Dataset cargado ✅");
    await trainMedicalModel();
    predictResultBox.style.display = "none";
  } catch(err) {
    console.error("Error cargando dataset médico:", err);
    diagSummary.textContent = "Error cargando IA médica.";
  }
}

initMedicalModule();

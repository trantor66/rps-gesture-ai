const CLASSES = ["rock", "paper", "scissors", "none"];
const LABELS_ZH = {
  rock: "✊ 石头 (rock)",
  paper: "✋ 布 (paper)",
  scissors: "✌️ 剪刀 (scissors)",
  none: "🚫 无手势 (none)",
};
const MOVES = ["rock", "paper", "scissors"];
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const videoEl = document.getElementById("webcam");
const overlayEl = document.getElementById("overlay");
const overlayCtx = overlayEl.getContext("2d");
const captureCanvas = document.getElementById("capture-canvas");
const captureCtx = captureCanvas.getContext("2d");
const stageEl = document.querySelector(".video-stage");

const apiStatusEl = document.getElementById("api-status");
const modelSelectEl = document.getElementById("model-select");
const modelAccBadgeEl = document.getElementById("model-acc-badge");
const latModelEl = document.getElementById("lat-model");
const latTotalEl = document.getElementById("lat-total");
const predBadgeEl = document.getElementById("pred-badge");
const probListEl = document.getElementById("prob-list");

const btnStartCam = document.getElementById("btn-start-cam");
const camPlaceholder = document.getElementById("camera-placeholder");
const btnPlayRound = document.getElementById("btn-play-round");
const countdownEl = document.getElementById("countdown-overlay");
const toggleLandmarks = document.getElementById("toggle-landmarks");
const toggleMirror = document.getElementById("toggle-mirror");
const toggleSmartAi = document.getElementById("toggle-smart-ai");

const roundResultEl = document.getElementById("round-result");
const resPlayerEl = document.getElementById("res-player");
const resAiEl = document.getElementById("res-ai");
const resVerdictEl = document.getElementById("res-verdict");

const scoreWinEl = document.getElementById("score-win");
const scoreDrawEl = document.getElementById("score-draw");
const scoreLossEl = document.getElementById("score-loss");
const scoreStreakEl = document.getElementById("score-streak");
const btnResetScore = document.getElementById("btn-reset-score");

let modelMetrics = {};
let isStreaming = false;
let isPredicting = false;
let predTimer = null;
const voteWindow = [];
const WINDOW_SIZE = 5;

const score = { win: 0, draw: 0, loss: 0, streak: 0 };
const playerHistory = { rock: 0, paper: 0, scissors: 0 };
let roundActive = false;

function initProbBars() {
  probListEl.innerHTML = "";
  for (const cls of CLASSES) {
    const item = document.createElement("div");
    item.className = "prob-item";
    item.innerHTML = `
      <div class="prob-head">
        <span>${LABELS_ZH[cls]}</span>
        <span id="prob-val-${cls}">0.0%</span>
      </div>
      <div class="prob-track">
        <div class="prob-fill" id="prob-bar-${cls}"></div>
      </div>
    `;
    probListEl.appendChild(item);
  }
}

function majorityVote(label) {
  voteWindow.push(label);
  if (voteWindow.length > WINDOW_SIZE) {
    voteWindow.shift();
  }
  const counts = {};
  for (const item of voteWindow) {
    counts[item] = (counts[item] || 0) + 1;
  }
  let best = label;
  let bestCount = -1;
  for (const [k, v] of Object.entries(counts)) {
    if (v > bestCount) {
      best = k;
      bestCount = v;
    }
  }
  return best;
}

function updateModelBadge() {
  const m = modelSelectEl.value;
  const info = modelMetrics[m];
  if (info) {
    modelAccBadgeEl.textContent = `Test Acc: ${(info.accuracy * 100).toFixed(2)}%`;
  } else {
    modelAccBadgeEl.textContent = "Test Acc: --";
  }
}

async function loadModels() {
  try {
    const res = await fetch("/models");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    modelMetrics = data.metrics || {};

    modelSelectEl.innerHTML = "";
    for (const m of data.models) {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      if (m === data.default) opt.selected = true;
      modelSelectEl.appendChild(opt);
    }
    updateModelBadge();
    apiStatusEl.textContent = `后端已连接 (${data.device})`;
    apiStatusEl.classList.add("ok");
  } catch (err) {
    apiStatusEl.textContent = "后端未连接";
    apiStatusEl.classList.remove("ok");
  }
}

function drawLandmarks(landmarks) {
  overlayCtx.clearRect(0, 0, overlayEl.width, overlayEl.height);
  if (!toggleLandmarks.checked || !landmarks || landmarks.length !== 21) return;

  const w = overlayEl.width;
  const h = overlayEl.height;

  overlayCtx.strokeStyle = "#38bdf8";
  overlayCtx.lineWidth = 2;
  for (const [i, j] of HAND_CONNECTIONS) {
    const p1 = landmarks[i];
    const p2 = landmarks[j];
    overlayCtx.beginPath();
    overlayCtx.moveTo(p1[0] * w, p1[1] * h);
    overlayCtx.lineTo(p2[0] * w, p2[1] * h);
    overlayCtx.stroke();
  }

  overlayCtx.fillStyle = "#10b981";
  for (const [x, y] of landmarks) {
    overlayCtx.beginPath();
    overlayCtx.arc(x * w, y * h, 4, 0, Math.PI * 2);
    overlayCtx.fill();
  }
}

async function sendFrame() {
  if (!isStreaming || isPredicting || videoEl.readyState < 2) return;
  isPredicting = true;
  try {
    const vw = videoEl.videoWidth || 640;
    const vh = videoEl.videoHeight || 480;
    if (overlayEl.width !== vw || overlayEl.height !== vh) {
      overlayEl.width = vw;
      overlayEl.height = vh;
    }
    captureCanvas.width = 320;
    captureCanvas.height = Math.round((320 * vh) / vw);
    captureCtx.drawImage(videoEl, 0, 0, captureCanvas.width, captureCanvas.height);
    const dataUrl = captureCanvas.toDataURL("image/jpeg", 0.75);

    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: modelSelectEl.value || "mlp",
        image: dataUrl,
      }),
    });
    if (!res.ok) return;
    const data = await res.json();

    const smoothed = majorityVote(data.label);
    predBadgeEl.textContent = LABELS_ZH[smoothed] || smoothed;
    latModelEl.textContent = `${data.inference_ms.toFixed(2)} ms`;
    latTotalEl.textContent = `${data.total_ms.toFixed(1)} ms`;

    for (const cls of CLASSES) {
      const p = (data.probabilities && data.probabilities[cls]) || 0;
      const pct = (p * 100).toFixed(1);
      document.getElementById(`prob-val-${cls}`).textContent = `${pct}%`;
      const bar = document.getElementById(`prob-bar-${cls}`);
      bar.style.width = `${pct}%`;
      bar.classList.toggle("active", cls === smoothed);
    }

    drawLandmarks(data.landmarks);
  } finally {
    isPredicting = false;
  }
}

async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: "user" },
      audio: false,
    });
    videoEl.srcObject = stream;
    isStreaming = true;
    camPlaceholder.classList.add("hidden");
    btnPlayRound.disabled = false;
    stageEl.classList.toggle("mirrored", toggleMirror.checked);
    if (predTimer) clearInterval(predTimer);
    predTimer = setInterval(sendFrame, 90);
  } catch (err) {
    alert(`无法打开摄像头：${err.message}`);
  }
}

function chooseAiMove() {
  if (!toggleSmartAi.checked) {
    return MOVES[Math.floor(Math.random() * MOVES.length)];
  }
  const total = playerHistory.rock + playerHistory.paper + playerHistory.scissors;
  if (total < 3) {
    return MOVES[Math.floor(Math.random() * MOVES.length)];
  }
  // Counter the player's most frequent move
  const counter = { rock: "paper", paper: "scissors", scissors: "rock" };
  let topMove = "rock";
  let topCount = -1;
  for (const m of MOVES) {
    if (playerHistory[m] > topCount) {
      topMove = m;
      topCount = playerHistory[m];
    }
  }
  return Math.random() < 0.7 ? counter[topMove] : MOVES[Math.floor(Math.random() * MOVES.length)];
}

function judgeRound(player, ai) {
  if (!MOVES.includes(player)) return "invalid";
  if (player === ai) return "draw";
  if (
    (player === "rock" && ai === "scissors") ||
    (player === "paper" && ai === "rock") ||
    (player === "scissors" && ai === "paper")
  ) {
    return "win";
  }
  return "loss";
}

function updateScoreUI() {
  scoreWinEl.textContent = score.win;
  scoreDrawEl.textContent = score.draw;
  scoreLossEl.textContent = score.loss;
  scoreStreakEl.textContent = score.streak;
}

async function playRound() {
  if (roundActive || !isStreaming) return;
  roundActive = true;
  btnPlayRound.disabled = true;
  countdownEl.classList.remove("hidden");

  for (const step of ["3", "2", "1", "出拳!"]) {
    countdownEl.textContent = step;
    await new Promise((r) => setTimeout(r, step === "出拳!" ? 350 : 850));
  }
  countdownEl.classList.add("hidden");

  const playerMove = voteWindow.length > 0 ? majorityVote(voteWindow[voteWindow.length - 1]) : "none";
  const aiMove = chooseAiMove();
  const outcome = judgeRound(playerMove, aiMove);

  roundResultEl.classList.remove("hidden");
  resPlayerEl.textContent = LABELS_ZH[playerMove] || playerMove;
  resAiEl.textContent = LABELS_ZH[aiMove] || aiMove;
  resVerdictEl.className = "verdict";

  if (outcome === "invalid") {
    resVerdictEl.textContent = "未检测到有效手势（rock/paper/scissors），请重试";
  } else {
    playerHistory[playerMove] += 1;
    if (outcome === "win") {
      score.win += 1;
      score.streak += 1;
      resVerdictEl.textContent = "你赢了！🎉";
      resVerdictEl.classList.add("win");
    } else if (outcome === "draw") {
      score.draw += 1;
      resVerdictEl.textContent = "平局 🤝";
      resVerdictEl.classList.add("draw");
    } else {
      score.loss += 1;
      score.streak = 0;
      resVerdictEl.textContent = "AI 获胜 🤖";
      resVerdictEl.classList.add("loss");
    }
    updateScoreUI();
  }

  roundActive = false;
  btnPlayRound.disabled = false;
}

toggleMirror.addEventListener("change", () => {
  stageEl.classList.toggle("mirrored", toggleMirror.checked);
});
modelSelectEl.addEventListener("change", updateModelBadge);
btnStartCam.addEventListener("click", startCamera);
btnPlayRound.addEventListener("click", playRound);
btnResetScore.addEventListener("click", () => {
  score.win = 0;
  score.draw = 0;
  score.loss = 0;
  score.streak = 0;
  updateScoreUI();
});

initProbBars();
loadModels();

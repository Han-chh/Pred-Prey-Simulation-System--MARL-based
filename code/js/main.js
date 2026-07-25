import { World } from './world.js';
import { ModelInference } from './inference.js';
import { 
    WORLD_WIDTH, WORLD_HEIGHT, MAX_ENERGY, REPRODUCTION_THRESHOLD,
    VALID_TIME_SCALING, scaleDuration, random, setSeed
} from './constants.js';

// Set fixed seed for deterministic behavior
setSeed(12345);

const canvas = document.getElementById("gameCanvas");
const ctx = canvas.getContext("2d");
const canvasContainer = document.getElementById("canvasContainer");

canvas.width = canvasContainer.clientWidth;
canvas.height = canvasContainer.clientHeight;

// Camera
let cameraX = 0;
let cameraY = 0;
let ZOOM_LEVEL = Math.min(canvas.width / WORLD_WIDTH, canvas.height / WORLD_HEIGHT);

// Game state
let world = null;
let gameRunning = false;
let paused = false;
let accumulator = 0;
const FIXED_DELTA_TIME = 1 / 60; // 60 updates per game second for stability

const preyModel = new ModelInference();
const predatorModel = new ModelInference();

// Energy Chart Data
let energyHistory = []; // Stores { time: relativeSeconds, prey: val, predator: val }
let lastChartUpdate = 0;
const CHART_UPDATE_INTERVAL = 0.5; // Update chart every 0.5 seconds
let lastStatsUpdate = 0;
const STATS_UPDATE_INTERVAL = 1.0; // Update stats every 1 second

// UI elements
const pauseBtn = document.getElementById("pauseBtn");
const resetBtn = document.getElementById("resetBtn");
const testLungePreyBtn = document.getElementById("testLungePreyBtn");
const testLungePredatorBtn = document.getElementById("testLungePredatorBtn");

const preyCountEl = document.getElementById("preyCount");
const predatorCountEl = document.getElementById("predatorCount");
const timeEl = document.getElementById("time");
const energyChartCanvas = document.getElementById("energyChart");
const energyChartCtx = energyChartCanvas.getContext("2d");
const preyTotalEnergyValEl = document.getElementById("preyTotalEnergyVal");
const predatorTotalEnergyValEl = document.getElementById("predatorTotalEnergyVal");
const preyEnergyVarianceEl = document.getElementById("preyEnergyVariance");
const predatorEnergyVarianceEl = document.getElementById("predatorEnergyVariance");
const preyAgentListEl = document.getElementById("preyAgentList");
const predatorAgentListEl = document.getElementById("predatorAgentList");

// Brain Toggles
const preyBrainToggle = document.getElementById("preyBrainToggle");
const predatorBrainToggle = document.getElementById("predatorBrainToggle");
const preyWeightInput = document.getElementById("preyWeightInput");
const predatorWeightInput = document.getElementById("predatorWeightInput");
const preyBrainStatus = document.getElementById("preyBrainStatus");
const predatorBrainStatus = document.getElementById("predatorBrainStatus");
const useDefaultWeightsCheckbox = document.getElementById("useDefaultWeights");

// Test Logic Variables
let testPreyLungeActive = false;
let testPredatorLungeActive = false;
let currentTestPrey = null;
let currentTestPredator = null;
let testPreyLungeBlocked = false;
let testPredatorLungeBlocked = false;
let lastTestPreyLungeTimer = 0;
let lastTestPredatorLungeTimer = 0;

// Agent registry for selection panel
const agentRegistry = { prey: new Map(), predator: new Map() };
let preyIndexCounter = 0;
let predatorIndexCounter = 0;
const selectedAgentIds = new Set();

// Handle Window Resize
window.addEventListener('resize', () => {
    if (canvasContainer) {
        canvas.width = canvasContainer.clientWidth;
        canvas.height = canvasContainer.clientHeight;
        // Re-calculate zoom to fit world
        ZOOM_LEVEL = Math.min(canvas.width / WORLD_WIDTH, canvas.height / WORLD_HEIGHT);
    }
    if (energyChartCanvas) {
        // Set chart resolution to match display size for crispness
        energyChartCanvas.width = energyChartCanvas.clientWidth;
        energyChartCanvas.height = energyChartCanvas.clientHeight;
    }
});

// Auto start game
function startGame() {
    world = new World(preyModel, predatorModel);
    world.collectStats = true;
    world.statsHistoryLimit = 3000; // ~50s at 60fps
    gameRunning = true;
    paused = false;
    accumulator = 0;
    
    // UI Transitions
    document.getElementById('sidebar').style.display = 'flex';
    document.getElementById('gameScreen').style.display = 'block';

    // Sync brains with UI state
    syncBrainsWithUI();

    resetAgentRegistry();
    syncAgentRegistry();
    renderAgentListUI();

    // Resize canvas after layout change
    setTimeout(() => {
        if (canvasContainer) {
            canvas.width = canvasContainer.clientWidth;
            canvas.height = canvasContainer.clientHeight;
            ZOOM_LEVEL = Math.min(canvas.width / WORLD_WIDTH, canvas.height / WORLD_HEIGHT);
        }
        if (energyChartCanvas) {
            energyChartCanvas.width = energyChartCanvas.clientWidth;
            energyChartCanvas.height = energyChartCanvas.clientHeight;
        }
    }, scaleDuration(50)); // Scaled delay
}
startGame();

// Pause/Resume
pauseBtn.addEventListener("click", () => {
    paused = !paused;
    if (paused) {
        pauseBtn.textContent = "Resume";
    } else {
        pauseBtn.textContent = "Pause";
        // When resuming, ensure brains are synced if they were toggled while paused
        syncBrainsWithUI();
    }
});

// Reset
resetBtn.addEventListener("click", () => {
    world = new World(preyModel, predatorModel);
    world.collectStats = true;
    world.statsHistoryLimit = 3000;
    accumulator = 0;
    energyHistory = [];
    lastChartUpdate = 0;
    lastStatsUpdate = 0;
    paused = false;
    pauseBtn.textContent = "Pause";
    
    // Auto-enable brains if toggles are on
    syncBrainsWithUI();
    resetAgentRegistry();
    syncAgentRegistry();
    renderAgentListUI();
});

function resetAgentRegistry() {
    agentRegistry.prey.clear();
    agentRegistry.predator.clear();
    preyIndexCounter = 0;
    predatorIndexCounter = 0;
    selectedAgentIds.clear();
    renderAgentListUI();
}

function syncAgentRegistry() {
    if (!world) return;
    const seenPrey = new Set();
    const seenPred = new Set();

    for (const p of world.preys) {
        let entry = agentRegistry.prey.get(p.id);
        if (!entry) {
            preyIndexCounter += 1;
            entry = { id: p.id, index: preyIndexCounter, label: `prey-${preyIndexCounter}`, alive: true };
            agentRegistry.prey.set(p.id, entry);
        }
        entry.alive = true;
        entry.ref = p;
        seenPrey.add(p.id);
    }

    for (const p of world.predators) {
        let entry = agentRegistry.predator.get(p.id);
        if (!entry) {
            predatorIndexCounter += 1;
            entry = { id: p.id, index: predatorIndexCounter, label: `predator-${predatorIndexCounter}`, alive: true };
            agentRegistry.predator.set(p.id, entry);
        }
        entry.alive = true;
        entry.ref = p;
        seenPred.add(p.id);
    }

    for (const [id, entry] of agentRegistry.prey) {
        if (!seenPrey.has(id)) {
            entry.alive = false;
            entry.ref = null;
            selectedAgentIds.delete(id);
        }
    }
    for (const [id, entry] of agentRegistry.predator) {
        if (!seenPred.has(id)) {
            entry.alive = false;
            entry.ref = null;
            selectedAgentIds.delete(id);
        }
    }
}

function renderAgentListUI() {
    if (!preyAgentListEl || !predatorAgentListEl) return;

    const renderList = (el, entries, accentColor) => {
        el.innerHTML = '';
        const sorted = Array.from(entries.values()).sort((a, b) => a.index - b.index);
        for (const entry of sorted) {
            const row = document.createElement('label');
            row.className = `agent-item${entry.alive ? '' : ' dead'}`;
            const checkbox = document.createElement('input');
            checkbox.type = 'checkbox';
            checkbox.checked = selectedAgentIds.has(entry.id);
            checkbox.disabled = !entry.alive;
            checkbox.addEventListener('change', () => {
                if (checkbox.checked) {
                    selectedAgentIds.add(entry.id);
                } else {
                    selectedAgentIds.delete(entry.id);
                }
            });
            const text = document.createElement('span');
            text.textContent = entry.label;
            text.style.color = accentColor;
            row.appendChild(checkbox);
            row.appendChild(text);
            el.appendChild(row);
        }
    };

    renderList(preyAgentListEl, agentRegistry.prey, 'var(--prey-color)');
    renderList(predatorAgentListEl, agentRegistry.predator, 'var(--predator-color)');
}

/**
 * Synchronizes the world brain states with the UI toggles.
 * If a toggle is on but the model isn't loaded, it tries to load defaults if enabled.
 */
async function syncBrainsWithUI() {
    if (!world) return;

    // Predator Brain Sync
    if (predatorBrainToggle.checked) {
        if (predatorModel.isLoaded) {
            world.predatorBrainOn = true;
            // Update UI status to reflect the already loaded file
            const fileName = predatorModel.metadata.source || "predator_weights.json";
            predatorBrainStatus.innerHTML = `MODE: ON<br><span style="color:var(--accent-secondary); font-size: 0.55rem;">FILE: ${fileName}</span>`;
        } else if (useDefaultWeightsCheckbox && useDefaultWeightsCheckbox.checked) {
            predatorBrainStatus.textContent = "MODE: AUTO-LOADING...";
            try {
                await predatorModel.loadWeights('./js/weights/predator_weights.json');
                world.predatorBrainOn = true;
                predatorBrainStatus.innerHTML = `MODE: ON<br><span style="color:var(--accent-secondary); font-size: 0.55rem;">FILE: predator_weights.json</span>`;
            } catch (error) {
                console.error("Auto-load predator weights failed:", error);
                predatorBrainStatus.textContent = "MODE: LOAD ERROR";
                predatorBrainToggle.checked = false;
            }
        } else {
            // Toggle is on but no model loaded and no auto-load, so we must turn it off
            // or wait for user to pick a file. For auto-sync, we turn off to be safe.
            world.predatorBrainOn = false;
            predatorBrainStatus.textContent = "MODE: EXPLORATION (PICK FILE)";
            predatorBrainToggle.checked = false;
        }
    } else {
        world.predatorBrainOn = false;
        predatorBrainStatus.textContent = "MODE: EXPLORATION";
    }

    // Prey Brain Sync
    if (preyBrainToggle.checked) {
        if (preyModel.isLoaded) {
            world.preyBrainOn = true;
            const fileName = preyModel.metadata.source || "prey_weights.json";
            preyBrainStatus.innerHTML = `MODE: ON<br><span style="color:var(--accent-primary); font-size: 0.55rem;">FILE: ${fileName}</span>`;
        } else if (useDefaultWeightsCheckbox && useDefaultWeightsCheckbox.checked) {
            preyBrainStatus.textContent = "MODE: AUTO-LOADING...";
            try {
                await preyModel.loadWeights('./js/weights/prey_weights.json');
                world.preyBrainOn = true;
                preyBrainStatus.innerHTML = `MODE: ON<br><span style="color:var(--accent-primary); font-size: 0.55rem;">FILE: prey_weights.json</span>`;
            } catch (error) {
                console.error("Auto-load prey weights failed:", error);
                preyBrainStatus.textContent = "MODE: LOAD ERROR";
                preyBrainToggle.checked = false;
            }
        } else {
            world.preyBrainOn = false;
            preyBrainStatus.textContent = "MODE: EXPLORATION (PICK FILE)";
            preyBrainToggle.checked = false;
        }
    } else {
        world.preyBrainOn = false;
        preyBrainStatus.textContent = "MODE: EXPLORATION";
    }

    updateTestLungeButtons();
}

function updateTestLungeButtons() {
    const disable = !!(world && (world.preyBrainOn || world.predatorBrainOn));
    testLungePreyBtn.disabled = disable;
    testLungePredatorBtn.disabled = disable;
    if (disable) {
        testPreyLungeActive = false;
        testPredatorLungeActive = false;
        currentTestPrey = null;
        currentTestPredator = null;
        testPreyLungeBlocked = false;
        testPredatorLungeBlocked = false;
        lastTestPreyLungeTimer = 0;
        lastTestPredatorLungeTimer = 0;
    }
}

// Brain Toggle Listeners
preyBrainToggle.addEventListener("change", async () => {
    if (!world) return;
    if (preyBrainToggle.checked) {
        if (useDefaultWeightsCheckbox && useDefaultWeightsCheckbox.checked) {
            preyBrainStatus.textContent = "MODE: LOADING DEFAULT...";
            try {
                await world.preyModel.loadWeights('./js/weights/prey_weights.json');
                world.preyBrainOn = true;
                preyBrainStatus.innerHTML = `MODE: ON<br><span style="color:var(--accent-primary); font-size: 0.55rem;">FILE: prey_weights.json</span>`;
            } catch (error) {
                console.error(error);
                preyBrainStatus.textContent = "MODE: ERROR LOADING DEFAULT";
                preyBrainToggle.checked = false;
            }
        } else {
            // Trigger file selection
            preyWeightInput.click();
            
            const onCancel = () => {
                if (!preyWeightInput.files.length) {
                    preyBrainToggle.checked = false;
                    preyBrainStatus.textContent = "MODE: EXPLORATION";
                }
                preyWeightInput.removeEventListener('cancel', onCancel);
                window.removeEventListener('focus', onFocus);
            };
            const onFocus = () => {
                setTimeout(() => {
                    if (!preyWeightInput.files.length) {
                        preyBrainToggle.checked = false;
                        preyBrainStatus.textContent = "MODE: EXPLORATION";
                    }
                    window.removeEventListener('focus', onFocus);
                    preyWeightInput.removeEventListener('cancel', onCancel);
                }, 300);
            };
            preyWeightInput.addEventListener('cancel', onCancel);
            window.addEventListener('focus', onFocus);
        }
    } else {
        world.preyBrainOn = false;
        preyBrainStatus.textContent = "MODE: EXPLORATION";
        preyWeightInput.value = ""; 
    }
    updateTestLungeButtons();
});

preyWeightInput.addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) {
        preyBrainToggle.checked = false;
        preyBrainStatus.textContent = "MODE: EXPLORATION";
        return;
    }

    preyBrainStatus.textContent = "MODE: LOADING MODEL...";
    try {
        await world.preyModel.loadWeightsFromFile(file);
        world.preyBrainOn = true;
        // Web browsers hide full path for security, showing filename only
        preyBrainStatus.innerHTML = `MODE: ON<br><span style="color:var(--accent-primary); font-size: 0.55rem;">FILE: ${file.name}</span>`;
        updateTestLungeButtons();
    } catch (error) {
        alert(error.message);
        preyBrainStatus.textContent = "MODE: ERROR";
        preyBrainToggle.checked = false;
        preyWeightInput.value = "";
        updateTestLungeButtons();
    }
});

predatorBrainToggle.addEventListener("change", async () => {
    if (!world) return;
    if (predatorBrainToggle.checked) {
        if (useDefaultWeightsCheckbox && useDefaultWeightsCheckbox.checked) {
            predatorBrainStatus.textContent = "MODE: LOADING DEFAULT...";
            try {
                await world.predatorModel.loadWeights('./js/weights/predator_weights.json');
                world.predatorBrainOn = true;
                predatorBrainStatus.innerHTML = `MODE: ON<br><span style="color:var(--accent-secondary); font-size: 0.55rem;">FILE: predator_weights.json</span>`;
            } catch (error) {
                console.error(error);
                predatorBrainStatus.textContent = "MODE: ERROR LOADING DEFAULT";
                predatorBrainToggle.checked = false;
            }
        } else {
            // Trigger file selection
            predatorWeightInput.click();

            const onCancel = () => {
                if (!predatorWeightInput.files.length) {
                    predatorBrainToggle.checked = false;
                    predatorBrainStatus.textContent = "MODE: EXPLORATION";
                }
                predatorWeightInput.removeEventListener('cancel', onCancel);
                window.removeEventListener('focus', onFocus);
            };
            const onFocus = () => {
                setTimeout(() => {
                    if (!predatorWeightInput.files.length) {
                        predatorBrainToggle.checked = false;
                        predatorBrainStatus.textContent = "MODE: EXPLORATION";
                    }
                    window.removeEventListener('focus', onFocus);
                    predatorWeightInput.removeEventListener('cancel', onCancel);
                }, 300);
            };
            predatorWeightInput.addEventListener('cancel', onCancel);
            window.addEventListener('focus', onFocus);
        }
    } else {
        world.predatorBrainOn = false;
        predatorBrainStatus.textContent = "MODE: EXPLORATION";
        predatorWeightInput.value = ""; 
    }
    updateTestLungeButtons();
});

predatorWeightInput.addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) {
        predatorBrainToggle.checked = false;
        predatorBrainStatus.textContent = "MODE: EXPLORATION";
        return;
    }

    predatorBrainStatus.textContent = "MODE: LOADING MODEL...";
    try {
        await world.predatorModel.loadWeightsFromFile(file);
        world.predatorBrainOn = true;
        predatorBrainStatus.innerHTML = `MODE: ON<br><span style="color:var(--accent-secondary); font-size: 0.55rem;">FILE: ${file.name}</span>`;
        updateTestLungeButtons();
    } catch (error) {
        alert(error.message);
        predatorBrainStatus.textContent = "MODE: ERROR";
        predatorBrainToggle.checked = false;
        predatorWeightInput.value = "";
        updateTestLungeButtons();
    }
});

// Test Lunge Logic
// Helper to pick random entity
function getRandomEntity(list) {
    if (!list || list.length === 0) return null;
    return list[Math.floor(random() * list.length)];
}

// Prey Lunge Button
testLungePreyBtn.addEventListener("mousedown", () => {
    testPreyLungeActive = true;
    if (world && world.preys.length > 0) {
        currentTestPrey = getRandomEntity(world.preys);
        testPreyLungeBlocked = false;
        lastTestPreyLungeTimer = 0;
    }
});
testLungePreyBtn.addEventListener("mouseup", () => {
    testPreyLungeActive = false;
    currentTestPrey = null;
    testPreyLungeBlocked = false;
    lastTestPreyLungeTimer = 0;
});
testLungePreyBtn.addEventListener("mouseleave", () => {
    testPreyLungeActive = false;
    currentTestPrey = null;
    testPreyLungeBlocked = false;
    lastTestPreyLungeTimer = 0;
});

// Predator Lunge Button
testLungePredatorBtn.addEventListener("mousedown", () => {
    testPredatorLungeActive = true;
    if (world && world.predators.length > 0) {
        currentTestPredator = getRandomEntity(world.predators);
        testPredatorLungeBlocked = false;
        lastTestPredatorLungeTimer = 0;
    }
});
testLungePredatorBtn.addEventListener("mouseup", () => {
    testPredatorLungeActive = false;
    currentTestPredator = null;
    testPredatorLungeBlocked = false;
    lastTestPredatorLungeTimer = 0;
});
testLungePredatorBtn.addEventListener("mouseleave", () => {
    testPredatorLungeActive = false;
    currentTestPredator = null;
    testPredatorLungeBlocked = false;
    lastTestPredatorLungeTimer = 0;
});

// Removed getBiases (interactive UI)

function gameLoop() {
    const now = performance.now();
    if (!gameLoop.lastTime) gameLoop.lastTime = now;
    const realDeltaTime = (now - gameLoop.lastTime) / 1000;
    gameLoop.lastTime = now;

    updateTestLungeButtons();

    // Total game time to simulate in this frame
    let gameDeltaTime = realDeltaTime * VALID_TIME_SCALING;
    
    // Add to accumulator if not paused
    if (gameRunning && !paused) {
        accumulator += gameDeltaTime;
    }

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (gameRunning && world) {
        // Fixed time stepping for simulation stability and convergence
        // Limit number of steps to avoid "spiral of death" if simulation is too slow
        let steps = 0;
        const MAX_STEPS = 240; // Max 4 seconds worth of simulation per frame at 60fps
        
        while (accumulator >= FIXED_DELTA_TIME && steps < MAX_STEPS && !paused) {
            // Apply Test Logic inside the simulation step for consistency
            if (testPreyLungeActive && currentTestPrey && currentTestPrey.alive) {
                lastTestPreyLungeTimer = currentTestPrey.lungeTimer;
            }
            if (testPredatorLungeActive && currentTestPredator && currentTestPredator.alive) {
                lastTestPredatorLungeTimer = currentTestPredator.lungeTimer;
            }

            if (testPreyLungeActive && currentTestPrey && currentTestPrey.alive && !testPreyLungeBlocked) {
                currentTestPrey.lunge(world);
            }
            if (testPredatorLungeActive && currentTestPredator && currentTestPredator.alive && !testPredatorLungeBlocked) {
                currentTestPredator.lunge(world);
            }

            world.update(FIXED_DELTA_TIME);

            if (testPreyLungeActive && currentTestPrey && currentTestPrey.alive && !testPreyLungeBlocked) {
                if (lastTestPreyLungeTimer > 0 && currentTestPrey.lungeTimer === 0 && !currentTestPrey.isLunging) {
                    testPreyLungeBlocked = true;
                }
            }
            if (testPredatorLungeActive && currentTestPredator && currentTestPredator.alive && !testPredatorLungeBlocked) {
                if (lastTestPredatorLungeTimer > 0 && currentTestPredator.lungeTimer === 0 && !currentTestPredator.isLunging) {
                    testPredatorLungeBlocked = true;
                }
            }
            accumulator -= FIXED_DELTA_TIME;
            steps++;

            // Check for extinction and pause if necessary
            if (world.preys.length === 0 || world.predators.length === 0) {
                paused = true;
                pauseBtn.textContent = "Resume";
                break;
            }
        }
        
        // Update UI
        preyCountEl.textContent = world.preys.length;
        predatorCountEl.textContent = world.predators.length;
        
        // Use the internal world gameTime for the UI to ensure consistency across scales
        const gameTimeSeconds = world.gameTime;
        timeEl.textContent = Math.floor(gameTimeSeconds);

        // Update Energy Bars (Total Energy Comparison) & Calculate Variance
        let totalPreyEnergy = 0;
        let totalPreyEnergySq = 0;
        for (const p of world.preys) {
            totalPreyEnergy += p.energy;
            totalPreyEnergySq += p.energy * p.energy;
        }

        let totalPredatorEnergy = 0;
        let totalPredatorEnergySq = 0;
        for (const p of world.predators) {
            totalPredatorEnergy += p.energy;
            totalPredatorEnergySq += p.energy * p.energy;
        }
        
        // Calculate Averages
        const avgPreyEnergy = world.preys.length > 0 ? totalPreyEnergy / world.preys.length : 0;
        const avgPredatorEnergy = world.predators.length > 0 ? totalPredatorEnergy / world.predators.length : 0;

        // Calculate Variance: E[X^2] - (E[X])^2
        const avgPreyEnergySq = world.preys.length > 0 ? totalPreyEnergySq / world.preys.length : 0;
        const preyVariance = Math.max(0, avgPreyEnergySq - (avgPreyEnergy * avgPreyEnergy));

        const avgPredatorEnergySq = world.predators.length > 0 ? totalPredatorEnergySq / world.predators.length : 0;
        const predatorVariance = Math.max(0, avgPredatorEnergySq - (avgPredatorEnergy * avgPredatorEnergy));

        // 1. Average Energy Bars (Percentage of MAX_ENERGY)
        const preyAvgBar = document.getElementById('preyAvgEnergyBarFill');
        const predatorAvgBar = document.getElementById('predatorAvgEnergyBarFill');
        const preyAvgValEl = document.getElementById('preyAvgEnergyVal');
        const predatorAvgValEl = document.getElementById('predatorAvgEnergyVal');
        const preyRepThresholdLine = document.getElementById('preyReproductionThreshold');
        const predatorRepThresholdLine = document.getElementById('predatorReproductionThreshold');

        if (preyAvgBar) preyAvgBar.style.width = `${Math.min(100, avgPreyEnergy / MAX_ENERGY * 100)}%`;
        if (predatorAvgBar) predatorAvgBar.style.width = `${Math.min(100, avgPredatorEnergy / MAX_ENERGY * 100)}%`;
        
        if (preyAvgValEl) preyAvgValEl.textContent = `${Math.floor(avgPreyEnergy / MAX_ENERGY * 100)}%`;
        if (predatorAvgValEl) predatorAvgValEl.textContent = `${Math.floor(avgPredatorEnergy / MAX_ENERGY * 100)}%`;
        
        if (preyEnergyVarianceEl) preyEnergyVarianceEl.textContent = preyVariance.toFixed(2);
        if (predatorEnergyVarianceEl) predatorEnergyVarianceEl.textContent = predatorVariance.toFixed(2);

        // Position Threshold Lines
        const thresholdPercent = Math.min(100, (REPRODUCTION_THRESHOLD / MAX_ENERGY) * 100);
        if (preyRepThresholdLine) preyRepThresholdLine.style.left = `${thresholdPercent}%`;
        if (predatorRepThresholdLine) predatorRepThresholdLine.style.left = `${thresholdPercent}%`;

        // 2. Total Energy Chart Update
        const currentTime = gameTimeSeconds;
        
        // Update numerical values
        if (preyTotalEnergyValEl) preyTotalEnergyValEl.textContent = Math.floor(totalPreyEnergy);
        if (predatorTotalEnergyValEl) predatorTotalEnergyValEl.textContent = Math.floor(totalPredatorEnergy);
        
        // Record history at intervals
        if (currentTime - lastChartUpdate >= CHART_UPDATE_INTERVAL) {
            energyHistory.push({
                time: currentTime,
                prey: totalPreyEnergy,
                predator: totalPredatorEnergy
            });
            lastChartUpdate = currentTime;
        }

        // Update Stability Metrics
        if (currentTime - lastStatsUpdate >= STATS_UPDATE_INTERVAL) {
            lastStatsUpdate = currentTime;
            syncAgentRegistry();
            renderAgentListUI();
        }

        // Draw Chart
        drawEnergyChart(energyChartCtx, energyHistory, energyChartCanvas.width, energyChartCanvas.height);
    } else if (!world && !gameRunning) {
         // Clear when not running
         energyChartCtx.clearRect(0, 0, energyChartCanvas.width, energyChartCanvas.height);
    }
    
    if (paused) {
         // Still draw chart if paused to keep it visible
         drawEnergyChart(energyChartCtx, energyHistory, energyChartCanvas.width, energyChartCanvas.height);
    }

    // Draw world with zoom
    ctx.save();
    ctx.scale(ZOOM_LEVEL, ZOOM_LEVEL);
    ctx.translate(-cameraX, -cameraY);

    if (world) {
        world.draw(ctx, selectedAgentIds);
    }

    ctx.restore();

    requestAnimationFrame(gameLoop);
}

// Helper: Draw Energy Chart
function drawEnergyChart(ctx, history, width, height) {
    ctx.clearRect(0, 0, width, height);
    
    if (history.length < 2) return;

    // Find scales
    let maxEnergy = 1000; // Minimum scale
    let maxTime = history[history.length - 1].time;
    let minTime = history[0].time;

    for (let point of history) {
        maxEnergy = Math.max(maxEnergy, point.prey, point.predator);
    }

    // Add some padding to max energy (10%)
    maxEnergy *= 1.1;

    // Helper to map values
    const mapX = (t) => {
        if (maxTime === minTime) return 0;
        return ((t - minTime) / (maxTime - minTime)) * width;
    };
    const mapY = (e) => {
        return height - (e / maxEnergy) * height; // Invert Y
    };

    // Draw Prey Line (Blue: #00f0ff)
    ctx.beginPath();
    ctx.strokeStyle = "#00f0ff";
    ctx.lineWidth = 2;
    ctx.moveTo(mapX(history[0].time), mapY(history[0].prey));
    for (let i = 1; i < history.length; i++) {
        ctx.lineTo(mapX(history[i].time), mapY(history[i].prey));
    }
    ctx.stroke();

    // Draw Predator Line (Red: #ff0000)
    ctx.beginPath();
    ctx.strokeStyle = "#ff0000";
    ctx.lineWidth = 2;
    ctx.moveTo(mapX(history[0].time), mapY(history[0].predator));
    for (let i = 1; i < history.length; i++) {
        ctx.lineTo(mapX(history[i].time), mapY(history[i].predator));
    }
    ctx.stroke();
}

gameLoop();

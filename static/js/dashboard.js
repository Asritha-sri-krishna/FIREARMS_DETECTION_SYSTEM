/**
 * SENTINEL DASHBOARD CONTROLLER
 * Handles file uploads (Image/Video), communicates with the Flask Backend,
 * and updates the Cyberpunk UI in real-time.
 */

// --- CONFIGURATION ---
const API_ENDPOINT = '/detect';
const MAX_LOG_ENTRIES = 50;

// --- DOM ELEMENTS ---
const videoUpload = document.getElementById('videoUpload');
const surveillanceFeed = document.getElementById('surveillance-feed');
const fpsCounter = document.getElementById('fps-counter');
const threatFill = document.getElementById('threat-fill');
const threatText = document.getElementById('threat-text');
const logTerminal = document.getElementById('log-terminal');
const sysStatus = document.getElementById('sys-status');

// --- STATE VARIABLES ---
let isProcessing = false;
let frameCount = 0;
let lastTime = Date.now();
let threatLevel = 0; // 0 to 100

// --- INITIALIZATION ---
window.onload = () => {
    addLog("system", "SENTINEL OS v2.0 Loaded.");
    addLog("system", "Initializing Neural Networks...");
    addLog("system", "Connecting to WBF Ensemble Module...");
    setTimeout(() => {
        addLog("system", "System Ready. Awaiting Input.");
        sysStatus.innerText = "STANDBY";
        sysStatus.style.color = "orange";
    }, 1500);
};

// --- EVENT LISTENERS ---
videoUpload.addEventListener('change', handleFileUpload);

function handleFileUpload(event) {
    const file = event.target.files[0];
    if (!file) return;

    // Reset State
    isProcessing = false; 
    addLog("system", `Input Detected: ${file.name}`);
    sysStatus.innerText = "PROCESSING";
    sysStatus.style.color = "#0f0"; // Green

    const fileType = file.type;

    if (fileType.startsWith('image/')) {
        // --- IMAGE LOGIC ---
        addLog("system", "Analyzing Static Image...");
        
        const img = new Image();
        img.src = URL.createObjectURL(file);
        
        img.onload = () => {
            // Update the display immediately so user sees what they uploaded
            surveillanceFeed.src = img.src;
            // Send to backend for analysis
            sendFrameToBackend(img, false); 
        };

    } else if (fileType.startsWith('video/')) {
        // --- VIDEO LOGIC ---
        addLog("system", "Buffering Video Feed...");
        
        // Create a hidden video element to play the file
        const video = document.createElement('video');
        video.src = URL.createObjectURL(file);
        video.muted = true;
        video.loop = true;
        
        video.onloadeddata = () => {
            video.play();
            isProcessing = true;
            addLog("system", "Video Stream Active. Engaging Sentinel.");
            // Start the processing loop
            processVideoLoop(video);
        };

    } else {
        addLog("threat", "Error: Unsupported File Format");
        sysStatus.innerText = "ERROR";
        sysStatus.style.color = "red";
    }
}

// --- CORE PROCESSING LOGIC ---

function processVideoLoop(videoElement) {
    if (!isProcessing) return;
    
    // Process current frame
    sendFrameToBackend(videoElement, true);
    
    // Note: The loop continuation is handled inside sendFrameToBackend
    // to ensure we don't overload the backend with requests.
}

function sendFrameToBackend(sourceElement, isVideoLoop) {
    // 1. Capture Frame to Canvas
    const canvas = document.createElement('canvas');
    
    if (isVideoLoop) {
        // Resize videos for performance (50% scale is usually good for real-time)
        canvas.width = sourceElement.videoWidth / 2;
        canvas.height = sourceElement.videoHeight / 2;
    } else {
        // Keep images at original resolution (or cap at 1080p if needed)
        canvas.width = sourceElement.width;
        canvas.height = sourceElement.height;
    }

    const ctx = canvas.getContext('2d');
    ctx.drawImage(sourceElement, 0, 0, canvas.width, canvas.height);

    // 2. Convert to Blob and Send
    canvas.toBlob((blob) => {
        const formData = new FormData();
        formData.append('image', blob, 'frame.jpg');

        fetch(API_ENDPOINT, {
            method: 'POST',
            body: formData
        })
        .then(response => response.json())
        .then(data => {
            // 3. Update UI with results
            if (data.status === 'success') {
                updateDashboard(data);
            }
            
            // 4. If this is a video loop, trigger the next frame
            if (isVideoLoop && isProcessing) {
                requestAnimationFrame(() => processVideoLoop(sourceElement));
            }
        })
        .catch(err => {
            console.error(err);
            addLog("threat", "Connection Interrupted.");
            isProcessing = false;
        });

    }, 'image/jpeg', 0.8); // 80% JPEG Quality
}

// --- UI UPDATES ---

function updateDashboard(data) {
    // Update Feed Image with the Bounding Boxes from Backend
    surveillanceFeed.src = 'data:image/jpeg;base64,' + data.image;

    // Calculate FPS
    const now = Date.now();
    frameCount++;
    if (now - lastTime >= 1000) {
        fpsCounter.innerText = frameCount;
        frameCount = 0;
        lastTime = now;
    }

    // Update Threat Level Logic
    const threats = data.threat_count;
    
    if (threats > 0) {
        // Increase threat level rapidly if threats are detected
        threatLevel = Math.min(threatLevel + 20, 100); 
        threatText.innerText = "CRITICAL";
        threatText.style.color = "var(--neon-red)";
        threatFill.style.backgroundColor = "var(--neon-red)";
        
        // Only log sporadically to avoid spamming
        if (Math.random() > 0.7) {
            addLog("threat", `ALERT: ${threats} TARGET(S) IDENTIFIED`);
        }
    } else {
        // Decay threat level slowly if clear
        threatLevel = Math.max(threatLevel - 5, 0);
        
        if (threatLevel > 0) {
            threatText.innerText = "CAUTION";
            threatText.style.color = "orange";
            threatFill.style.backgroundColor = "orange";
        } else {
            threatText.innerText = "LOW";
            threatText.style.color = "var(--neon-blue)";
            threatFill.style.backgroundColor = "var(--neon-blue)";
        }
    }
    
    threatFill.style.width = threatLevel + "%";
}

// --- UTILS ---

function addLog(type, message) {
    const entry = document.createElement('div');
    entry.className = `log-entry ${type}`;
    
    // Get timestamp
    const now = new Date();
    const timeString = now.toLocaleTimeString('en-US', { hour12: false });
    
    entry.innerText = `[${timeString}] ${message}`;
    
    logTerminal.appendChild(entry);
    logTerminal.scrollTop = logTerminal.scrollHeight;

    // Limit log size to prevent memory issues
    if (logTerminal.children.length > MAX_LOG_ENTRIES) {
        logTerminal.removeChild(logTerminal.firstChild);
    }
}
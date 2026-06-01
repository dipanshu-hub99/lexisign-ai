/**
 * LEXISIGN AI - Core Controller
 * Orchestrates webcam stream, MediaPipe SDK, procedural simulator, and dashboard state.
 */

import { GestureRecognizer } from './gesture-recognizer.js';
import { PipelineVisualizer } from './pipeline-visualizer.js';
import { DatasetBuilder } from './dataset-builder.js';

class App {
  constructor() {
    this.recognizer = new GestureRecognizer();
    this.visualizer = null;
    this.datasetBuilder = null;

    // App state
    this.isCameraActive = false;
    this.isLiveTracking = false; // true = camera tracking hand, false = simulator active
    this.simFrameIndex = 0;
    this.simGestureList = ['HELLO', 'YES', 'NO', 'THANK_YOU', 'LOVE', 'FAMILY', 'A', 'B', 'L', 'V', 'Y', 'R', 'U', 'M', 'N', 'S', 'T', 'G', 'H'];
    this.activeSimGesture = 'HELLO';
    this.lastFrameTime = performance.now();
    this.fps = 0;

    // Translation buffers
    this.recognizedWords = [];
    this.lastRecognizedWord = "";
    this.wordDebounceTime = 0; // cooldown timestamp
    
    // Core MediaPipe references
    this.mediaPipeHands = null;
    this.cameraHelper = null;

    this.initDOMElements();
    this.initModules();
    this.initEventListeners();
    
    // Run the animation loop
    this.animate();

    // Auto-select a random simulator gesture on interval to show dynamic changes
    this.startAutoSimRotation();
  }

  initDOMElements() {
    this.dom = {
      // Badges
      cameraStatus: document.getElementById('camera-status'),
      trackingMode: document.getElementById('tracking-mode'),
      fpsCounter: document.getElementById('fps-counter'),
      
      // Control Buttons
      toggleCameraBtn: document.getElementById('toggle-camera-btn'),
      toggleModeBtn: document.getElementById('toggle-mode-btn'),
      dismissOverlayBtn: document.getElementById('dismiss-overlay-btn'),
      clearSentenceBtn: document.getElementById('clear-sentence-btn'),
      
      // Canvas and Overlay
      video: document.getElementById('webcam-video'),
      trackingCanvas: document.getElementById('tracking-canvas'),
      simulationOverlay: document.getElementById('simulation-overlay'),
      
      // Output Fields
      currentGesture: document.getElementById('current-gesture'),
      gestureConfidence: document.getElementById('gesture-confidence'),
      confidencePercentage: document.getElementById('confidence-percentage'),
      currentChar: document.getElementById('current-char'),
      sentenceOutput: document.getElementById('sentence-output'),
      
      // Tab Navigation
      tabButtons: document.querySelectorAll('.tab-btn'),
      tabPanes: document.querySelectorAll('.tab-pane'),
      
      // Pipeline Steps Visual Highlights
      stepInput: document.getElementById('step-input'),
      stepKeypoints: document.getElementById('step-keypoints'),
      stepClassifier: document.getElementById('step-classifier'),
      stepLM: document.getElementById('step-lm'),
      
      // Landmark Table
      landmarkTableBody: document.getElementById('landmark-table-body'),
      anglesTableBody: document.getElementById('angles-table-body'),
      
      // Dataset Recorder
      labelInput: document.getElementById('gesture-name-input'),
      startRecordBtn: document.getElementById('start-record-btn'),
      countdownTimer: document.getElementById('countdown-timer'),
      progressWrapper: document.getElementById('record-progress-wrapper'),
      progressFill: document.getElementById('record-progress-fill'),
      frameCountText: document.getElementById('record-frame-count'),
      samplesList: document.getElementById('recorded-samples-list'),
      sampleCount: document.getElementById('sample-count'),
      exportBtn: document.getElementById('export-dataset-btn'),
      
      // Canvases for charts and models
      nnCanvas: document.getElementById('neural-net-canvas'),
      chartCanvas: document.getElementById('coordinate-chart-canvas')
    };
  }

  initModules() {
    this.visualizer = new PipelineVisualizer(this.dom.trackingCanvas, this.dom.nnCanvas, this.dom.chartCanvas);
    this.datasetBuilder = new DatasetBuilder(this.dom);
    this.renderLandmarkTablePlaceholder();
    this.renderAnglesTablePlaceholder();
  }

  initEventListeners() {
    // Tab switching
    this.dom.tabButtons.forEach(btn => {
      btn.addEventListener('click', (e) => {
        const tabId = e.target.getAttribute('data-tab');
        
        // Remove active class
        this.dom.tabButtons.forEach(b => b.classList.remove('active'));
        this.dom.tabPanes.forEach(p => p.classList.remove('active'));
        
        // Add active class to selected
        e.target.classList.add('active');
        document.getElementById(tabId).classList.add('active');

        // Recalculate canvas size on tab toggle
        setTimeout(() => {
          this.visualizer.resizeCanvases();
        }, 100);
      });
    });

    // Camera toggle
    this.dom.toggleCameraBtn.addEventListener('click', () => this.toggleCamera());

    // Tracking Mode Toggle (Live Camera vs Simulator)
    this.dom.toggleModeBtn.addEventListener('click', () => this.toggleTrackingMode());

    // Dismiss overlay button
    this.dom.dismissOverlayBtn.addEventListener('click', () => {
      this.dom.simulationOverlay.classList.remove('show');
    });

    // Clear sentence
    this.dom.clearSentenceBtn.addEventListener('click', () => {
      this.recognizedWords = [];
      this.lastRecognizedWord = "";
      this.dom.sentenceOutput.innerText = "Waiting for gestures...";
    });

    // Shortcut: S to force toggle mode
    window.addEventListener('keydown', (e) => {
      if (e.key.toLowerCase() === 's' && document.activeElement !== this.dom.labelInput) {
        this.toggleTrackingMode();
      }
    });
  }

  // Auto rotate simulated gestures if user goes idle/simulator mode is active
  startAutoSimRotation() {
    setInterval(() => {
      if (!this.isLiveTracking && !this.datasetBuilder.isRecording && !this.datasetBuilder.isCountingDown) {
        const currentIdx = this.simGestureList.indexOf(this.activeSimGesture);
        const nextIdx = (currentIdx + 1) % this.simGestureList.length;
        this.activeSimGesture = this.simGestureList[nextIdx];
        
        // If recording custom label in dataset builder, don't overwrite label
        if (document.activeElement !== this.dom.labelInput) {
          this.dom.labelInput.value = this.activeSimGesture;
        }
      }
    }, 6000);
  }

  // Toggle Webcam Hardware
  async toggleCamera() {
    if (this.isCameraActive) {
      this.stopCamera();
    } else {
      await this.startCamera();
    }
  }

  async startCamera() {
    this.dom.toggleCameraBtn.disabled = true;
    this.dom.toggleCameraBtn.innerText = "Initializing...";

    try {
      // 1. Setup MediaPipe Hands SDK
      if (!this.mediaPipeHands) {
        this.mediaPipeHands = new Hands({
          locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
        });

        this.mediaPipeHands.setOptions({
          maxNumHands: 1,
          modelComplexity: 1,
          minDetectionConfidence: 0.55,
          minTrackingConfidence: 0.55
        });

        this.mediaPipeHands.onResults((results) => this.onTrackingResults(results));
      }

      // 2. Start Camera Feed
      const constraints = {
        video: { width: 640, height: 480, facingMode: "user" },
        audio: false
      };

      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      this.dom.video.srcObject = stream;
      this.dom.video.style.display = 'block';
      this.isCameraActive = true;
      this.dom.toggleCameraBtn.innerText = "Disable Camera";
      this.dom.toggleCameraBtn.disabled = false;
      this.dom.cameraStatus.innerHTML = `<span class="status-dot green"></span> Webcam: Active`;
      
      // Start pipeline visual details
      document.getElementById('input-resolution').innerText = "Res: 640 x 480";

      // 3. Start Camera loop via Helper
      if (!this.cameraHelper) {
        this.cameraHelper = new Camera(this.dom.video, {
          onFrame: async () => {
            if (this.isCameraActive && this.isLiveTracking) {
              await this.mediaPipeHands.send({ image: this.dom.video });
            }
          },
          width: 640,
          height: 480
        });
      }
      this.cameraHelper.start();

      // Automatically switch to Live tracking mode if camera succeeds
      this.setTrackingMode(true);

    } catch (err) {
      console.error("Camera access failed or MediaPipe script block:", err);
      this.dom.toggleCameraBtn.innerText = "Camera Failed";
      this.dom.toggleCameraBtn.disabled = false;
      this.dom.cameraStatus.innerHTML = `<span class="status-dot red"></span> Webcam: Failed`;
      this.setTrackingMode(false); // fallback to simulator
      alert("Camera access denied or failed to load libraries. Running in Simulator Mode.");
    }
  }

  stopCamera() {
    if (this.cameraHelper) {
      this.cameraHelper.stop();
    }
    if (this.dom.video.srcObject) {
      this.dom.video.srcObject.getTracks().forEach(track => track.stop());
      this.dom.video.srcObject = null;
    }
    this.dom.video.style.display = 'none';
    this.isCameraActive = false;
    this.dom.toggleCameraBtn.innerText = "Enable Camera";
    this.dom.cameraStatus.innerHTML = `<span class="status-dot red"></span> Webcam: Offline`;
    
    // Force back to simulator mode
    this.setTrackingMode(false);
  }

  // Toggle Live camera track vs Procedural simulator
  toggleTrackingMode() {
    if (!this.isCameraActive && !this.isLiveTracking) {
      // Need camera first
      this.startCamera();
    } else {
      this.setTrackingMode(!this.isLiveTracking);
    }
  }

  setTrackingMode(live) {
    this.isLiveTracking = live;
    if (live) {
      this.dom.trackingMode.innerHTML = `<span class="status-dot cyan"></span> Mode: Live Tracker`;
      this.dom.toggleModeBtn.innerText = "Switch to Simulator";
      this.dom.toggleModeBtn.className = "control-btn active-tracking";
      this.dom.simulationOverlay.classList.remove('show');
      this.visualizer.clearChart();
    } else {
      this.dom.trackingMode.innerHTML = `<span class="status-dot purple"></span> Mode: Simulator`;
      this.dom.toggleModeBtn.innerText = "Start Live Tracking";
      this.dom.toggleModeBtn.className = "control-btn";
      
      if (!this.isCameraActive) {
        this.dom.simulationOverlay.classList.add('show');
      }
    }
  }

  // MediaPipe callback
  onTrackingResults(results) {
    if (!this.isLiveTracking) return;

    let landmarks = null;
    if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
      landmarks = results.multiHandLandmarks[0];
    }

    this.processFrameLandmarks(landmarks);
  }

  // Main processing pipeline for a frame of coordinates (whether real or simulated)
  processFrameLandmarks(landmarks) {
    // 1. Highlight input node in active state
    this.setStepActive('step-input');

    if (!landmarks) {
      this.visualizer.drawHand(null);
      this.dom.currentChar.innerText = "-";
      return;
    }

    this.setStepActive('step-keypoints');
    document.getElementById('extracted-nodes').innerText = "Nodes: 21 tracked";

    // 2. Draw Hand skeleton
    // If it's live camera mode, it's mirrored by default. Simulator is drawn unmirrored/mirrored as fits.
    this.visualizer.drawHand(landmarks, this.isLiveTracking);
    this.visualizer.pushChartData(landmarks);
    
    // 3. Render Landmark Table
    this.renderLandmarkTable(landmarks);
    this.renderAnglesTable(landmarks);

    // 4. Run dataset capture
    this.datasetBuilder.captureFrame(landmarks);

    // 5. Run static classifiers
    const staticRes = this.recognizer.classifyStaticFrame(landmarks);
    this.dom.currentChar.innerText = staticRes.char;

    // 6. Run dynamic sequence classifiers
    this.setStepActive('step-classifier');
    const seqRes = this.recognizer.addFrameToBuffer(landmarks);

    // Feed neural net activation canvas with normalized inputs based on finger curls
    const inputActivations = [
      this.recognizer.getThumbCurl(landmarks),
      this.recognizer.getFingerCurl(landmarks, 8, 6, 5),
      this.recognizer.getFingerCurl(landmarks, 12, 10, 9),
      this.recognizer.getFingerCurl(landmarks, 16, 14, 13),
      this.recognizer.getFingerCurl(landmarks, 20, 18, 17),
      landmarks[0].x,
      landmarks[0].y,
      landmarks[0].z
    ];
    this.visualizer.drawNeuralNet(inputActivations);

    // 7. Handle Translation Output
    if (seqRes) {
      this.handleOutputGesture(seqRes.word, seqRes.confidence);
    } else if (staticRes.char !== '-' && staticRes.char !== 'C' && staticRes.char !== 'F' && staticRes.char !== 'uncertain') {
      // Fallback: If static gesture is held for long, write it
      this.handleOutputGesture(staticRes.char, staticRes.confidence, true);
    }
  }

  handleOutputGesture(label, confidence, isChar = false) {
    this.setStepActive('step-lm');

    // Set UI outputs
    this.dom.currentGesture.innerText = label;
    const confPercentage = Math.round(confidence * 100);
    this.dom.gestureConfidence.style.width = `${confPercentage}%`;
    this.dom.confidencePercentage.innerText = `Confidence: ${confPercentage}%`;

    const now = performance.now();
    // Prevent double triggers within 2 seconds
    if (label !== this.lastRecognizedWord && now > this.wordDebounceTime) {
      this.recognizedWords.push(label);
      this.lastRecognizedWord = label;
      this.wordDebounceTime = now + 2000;

      // Translate sequence
      this.translateSequence();
      
      // Flash Toast
      this.datasetBuilder.showToastNotification(`Gesture: ${label}`);
    }
  }

  // Smooth noisy translation strings using rules (Gloss-to-English grammar)
  translateSequence() {
    if (this.recognizedWords.length === 0) {
      this.dom.sentenceOutput.innerText = "Waiting for gestures...";
      return;
    }

    const words = this.recognizedWords;

    // Mini NLP Translator dictionary
    // Maps list of gloss tokens into clean English sentences
    const glossaryRules = [
      { keys: ['HELLO'], text: 'Hello!' },
      { keys: ['YES'], text: 'Yes.' },
      { keys: ['NO'], text: 'No.' },
      { keys: ['THANK_YOU'], text: 'Thank you!' },
      { keys: ['LOVE'], text: 'I love you.' },
      { keys: ['HELLO', 'LOVE', 'FAMILY'], text: 'Hello, I love my family.' },
      { keys: ['LOVE', 'FAMILY'], text: 'I love my family.' },
      { keys: ['YES', 'THANK_YOU'], text: 'Yes, thank you.' },
      { keys: ['NO', 'THANK_YOU'], text: 'No, thank you.' },
      { keys: ['HELLO', 'Y'], text: 'Hello, I love you.' },
      { keys: ['HELLO', 'A'], text: 'Hello.' },
      { keys: ['HELLO', 'B'], text: 'Hello.' }
    ];

    // Check matches
    let translated = "";
    
    // Find matching combination
    const match = glossaryRules.find(rule => {
      if (rule.keys.length !== words.length) return false;
      return rule.keys.every((key, i) => key === words[i]);
    });

    if (match) {
      translated = match.text;
    } else {
      // Default fallback: concatenate tokens cleanly
      translated = words.map(w => {
        if (w === 'THANK_YOU') return 'thank you';
        return w.toLowerCase();
      }).join(' ');
      
      // Capitalize first letter and add period
      translated = translated.charAt(0).toUpperCase() + translated.slice(1) + '.';
    }

    this.dom.sentenceOutput.innerText = translated;
  }

  // Activate CSS steps
  setStepActive(stepId) {
    const steps = ['step-input', 'step-keypoints', 'step-classifier', 'step-lm'];
    steps.forEach(id => {
      const el = document.getElementById(id);
      if (id === stepId) {
        el.classList.add('active');
      } else {
        el.classList.remove('active');
      }
    });
  }

  // Procedural 3D hand coordinates generator for Simulator Mode
  getSimulatedHand(gesture, frameIdx) {
    // Generate template open hand shape (B shape)
    const baseHand = [
      { x: 0.50, y: 0.78, z: 0.00 }, // 0: Wrist
      // Thumb
      { x: 0.40, y: 0.73, z: -0.02 }, // 1
      { x: 0.33, y: 0.67, z: -0.04 }, // 2
      { x: 0.28, y: 0.62, z: -0.05 }, // 3
      { x: 0.23, y: 0.57, z: -0.06 }, // 4: Tip
      // Index
      { x: 0.44, y: 0.58, z: -0.02 }, // 5
      { x: 0.42, y: 0.47, z: -0.04 }, // 6
      { x: 0.40, y: 0.39, z: -0.05 }, // 7
      { x: 0.38, y: 0.31, z: -0.06 }, // 8: Tip
      // Middle
      { x: 0.50, y: 0.56, z: -0.02 }, // 9
      { x: 0.50, y: 0.44, z: -0.04 }, // 10
      { x: 0.50, y: 0.35, z: -0.05 }, // 11
      { x: 0.50, y: 0.26, z: -0.06 }, // 12: Tip
      // Ring
      { x: 0.56, y: 0.58, z: -0.02 }, // 13
      { x: 0.57, y: 0.47, z: -0.04 }, // 14
      { x: 0.59, y: 0.39, z: -0.05 }, // 15
      { x: 0.60, y: 0.31, z: -0.06 }, // 16: Tip
      // Pinky
      { x: 0.62, y: 0.61, z: -0.02 }, // 17
      { x: 0.64, y: 0.52, z: -0.04 }, // 18
      { x: 0.66, y: 0.45, z: -0.05 }, // 19
      { x: 0.68, y: 0.38, z: -0.06 }  // 20: Tip
    ];

    // Helper to curl/compress specific finger nodes towards knuckle MCP joint
    const curlFinger = (hand, startIdx) => {
      const mcp = hand[startIdx];
      // Move pip, dip, tip coordinates closer to MCP coordinate
      for (let i = 1; i <= 3; i++) {
        const node = hand[startIdx + i];
        node.x = mcp.x + (node.x - mcp.x) * 0.25;
        node.y = mcp.y + (node.y - mcp.y) * 0.25;
        node.z = mcp.z + 0.05; // push depth further back
      }
    };

    // Helper to curl thumb
    const curlThumb = (hand) => {
      // Fold thumb tip (4) across palm towards middle MCP (9)
      const target = hand[9];
      const mcp = hand[1];
      hand[2].x = mcp.x + (target.x - mcp.x) * 0.3;
      hand[2].y = mcp.y + (target.y - mcp.y) * 0.3;
      hand[3].x = mcp.x + (target.x - mcp.x) * 0.6;
      hand[3].y = mcp.y + (target.y - mcp.y) * 0.6;
      hand[4].x = target.x;
      hand[4].y = target.y;
      hand[4].z = -0.02;
    };

    // Modify skeleton shape depending on active test gesture
    switch (gesture) {
      case 'A': // Fist
        curlFinger(baseHand, 5); // Index
        curlFinger(baseHand, 9); // Middle
        curlFinger(baseHand, 13); // Ring
        curlFinger(baseHand, 17); // Pinky
        // Thumb rests along side
        baseHand[4].x = baseHand[5].x - 0.05;
        baseHand[4].y = baseHand[5].y + 0.02;
        break;

      case 'B': // Flat hand shape
        // Matches baseHand configuration
        break;

      case 'L': // L Shape
        curlFinger(baseHand, 9); // Middle
        curlFinger(baseHand, 13); // Ring
        curlFinger(baseHand, 17); // Pinky
        // Thumb and Index are open
        break;

      case 'V': // V Shape
        curlFinger(baseHand, 13); // Ring
        curlFinger(baseHand, 17); // Pinky
        curlThumb(baseHand);
        // Spread index & middle slightly
        baseHand[8].x -= 0.04;
        baseHand[12].x += 0.04;
        break;

      case 'W': // W Shape
        curlFinger(baseHand, 17); // Pinky
        curlThumb(baseHand);
        // Spread index, middle, ring
        baseHand[8].x -= 0.03;
        baseHand[16].x += 0.03;
        break;

      case 'Y': // Horn
        curlFinger(baseHand, 5); // Index
        curlFinger(baseHand, 9); // Middle
        curlFinger(baseHand, 13); // Ring
        break;

      case 'YES': // Fist nodding
        curlFinger(baseHand, 5);
        curlFinger(baseHand, 9);
        curlFinger(baseHand, 13);
        curlFinger(baseHand, 17);
        baseHand[4].x = baseHand[5].x - 0.05;
        baseHand[4].y = baseHand[5].y + 0.02;
        
        // Nodding motion: oscillate hand Y position
        const nodY = Math.sin(frameIdx * 0.15) * 0.04;
        baseHand.forEach(p => p.y += nodY);
        break;

      case 'HELLO': // Open waving
        // Wave motion: oscillate hand X position
        const waveX = Math.sin(frameIdx * 0.18) * 0.06;
        baseHand.forEach(p => p.x += waveX);
        break;

      case 'THANK_YOU': // Hand moves forward and down (sweep)
        // Sweep animation: looping progress factor (0 to 1 over 40 frames)
        const sweepProgress = (frameIdx % 45) / 45;
        // Start near face (higher Y, closer Z) -> sweep down/forward (lower Y, further Z)
        const sweepY = 0.1 - (sweepProgress * 0.22);
        const sweepZ = -0.05 + (sweepProgress * 0.08);
        baseHand.forEach(p => {
          p.y += sweepY;
          p.z += sweepZ;
        });
        break;

      case 'NO': // Snap index and middle down to meet thumb
        const snapProgress = (frameIdx % 30) / 30;
        curlFinger(baseHand, 13); // Ring always curled
        curlFinger(baseHand, 17); // Pinky always curled
        
        if (snapProgress < 0.4) {
          // Open V shape
          baseHand[8].x -= 0.03;
          baseHand[12].x += 0.03;
        } else {
          // Close down to touch thumb tip (4)
          const target = baseHand[4];
          // Linear interpolation based on remaining snap progress
          const t = (snapProgress - 0.4) / 0.6;
          
          baseHand[8].x = baseHand[8].x + (target.x - baseHand[8].x) * t;
          baseHand[8].y = baseHand[8].y + (target.y - baseHand[8].y) * t;
          
          baseHand[12].x = baseHand[12].x + (target.x - baseHand[12].x) * t;
          baseHand[12].y = baseHand[12].y + (target.y - baseHand[12].y) * t;
        }
        break;

      case 'LOVE': // ILY Shape
        curlFinger(baseHand, 9); // Middle
        curlFinger(baseHand, 13); // Ring
        break;

      case 'FAMILY': // Circle moving F-shape
        // Touch Index (8) and Thumb (4) tips
        baseHand[8].x = baseHand[4].x;
        baseHand[8].y = baseHand[4].y;
        
        // Circular motion path
        const circX = Math.cos(frameIdx * 0.1) * 0.05;
        const circY = Math.sin(frameIdx * 0.1) * 0.05;
        baseHand.forEach(p => {
          p.x += circX;
          p.y += circY;
        });
        break;

      case 'R': // Index/Middle crossed
        curlFinger(baseHand, 13);
        curlFinger(baseHand, 17);
        curlThumb(baseHand);
        baseHand[8] = { x: 0.52, y: 0.31, z: -0.05 }; // Crossed
        baseHand[12] = { x: 0.48, y: 0.31, z: -0.06 };
        break;

      case 'U': // Index/Middle straight and touching
        curlFinger(baseHand, 13);
        curlFinger(baseHand, 17);
        curlThumb(baseHand);
        baseHand[8] = { x: 0.48, y: 0.31, z: -0.06 }; // Touching
        baseHand[12] = { x: 0.52, y: 0.31, z: -0.06 };
        break;

      case 'M': // Fist, thumb under Ring
        curlFinger(baseHand, 5);
        curlFinger(baseHand, 9);
        curlFinger(baseHand, 13);
        curlFinger(baseHand, 17);
        baseHand[4] = { x: baseHand[13].x, y: baseHand[13].y + 0.05, z: -0.01 };
        break;

      case 'N': // Fist, thumb under Middle
        curlFinger(baseHand, 5);
        curlFinger(baseHand, 9);
        curlFinger(baseHand, 13);
        curlFinger(baseHand, 17);
        baseHand[4] = { x: baseHand[9].x, y: baseHand[9].y + 0.05, z: -0.01 };
        break;

      case 'S': // Fist, thumb folded over front
        curlFinger(baseHand, 5);
        curlFinger(baseHand, 9);
        curlFinger(baseHand, 13);
        curlFinger(baseHand, 17);
        baseHand[4] = { x: (baseHand[5].x + baseHand[9].x) / 2, y: baseHand[5].y - 0.01, z: -0.04 };
        break;

      case 'T': // Fist, thumb tucked under Index
        curlFinger(baseHand, 5);
        curlFinger(baseHand, 9);
        curlFinger(baseHand, 13);
        curlFinger(baseHand, 17);
        baseHand[4] = { x: baseHand[5].x, y: baseHand[5].y + 0.05, z: -0.01 };
        break;

      case 'G': // Index extended sideways, thumb extended, others curled
        curlFinger(baseHand, 9);
        curlFinger(baseHand, 13);
        curlFinger(baseHand, 17);
        baseHand[5] = { x: 0.50, y: 0.60, z: -0.02 };
        baseHand[6] = { x: 0.58, y: 0.60, z: -0.03 };
        baseHand[7] = { x: 0.65, y: 0.60, z: -0.04 };
        baseHand[8] = { x: 0.72, y: 0.60, z: -0.05 };
        baseHand[4] = { x: 0.44, y: 0.45, z: -0.04 };
        break;

      case 'H': // Index & Middle extended sideways, others curled
        curlFinger(baseHand, 13);
        curlFinger(baseHand, 17);
        curlThumb(baseHand);
        baseHand[5] = { x: 0.50, y: 0.58, z: -0.02 };
        baseHand[6] = { x: 0.58, y: 0.58, z: -0.03 };
        baseHand[7] = { x: 0.65, y: 0.58, z: -0.04 };
        baseHand[8] = { x: 0.72, y: 0.58, z: -0.05 };
        baseHand[9] = { x: 0.50, y: 0.64, z: -0.02 };
        baseHand[10] = { x: 0.58, y: 0.64, z: -0.03 };
        baseHand[11] = { x: 0.65, y: 0.64, z: -0.04 };
        baseHand[12] = { x: 0.72, y: 0.64, z: -0.05 };
        break;
    }

    return baseHand;
  }

  // Animation ticks at 60fps
  animate() {
    requestAnimationFrame(() => this.animate());

    const now = performance.now();
    const delta = now - this.lastFrameTime;
    this.lastFrameTime = now;
    this.fps = Math.round(1000 / delta);
    this.dom.fpsCounter.innerText = `FPS: ${this.fps}`;

    // If running in simulator mode, generate coordinates procedurally
    if (!this.isLiveTracking) {
      this.simFrameIndex++;
      const simulatedLms = this.getSimulatedHand(this.activeSimGesture, this.simFrameIndex);
      this.processFrameLandmarks(simulatedLms);
      
      document.getElementById('input-resolution').innerText = "Res: Simulated";
    }

    // Render continuous animations
    this.visualizer.drawCoordinateChart();
  }

  // Render normalized coordinates list in sidebar
  renderLandmarkTable(landmarks) {
    const tbody = this.dom.landmarkTableBody;
    tbody.innerHTML = "";
    
    // Choose 5 major keypoints to print in table to save layout space (Wrist, Thumb tip, Index tip, Middle tip, Pinky tip)
    const selectJoints = [
      { id: 0, name: "Wrist Base" },
      { id: 4, name: "Thumb Tip" },
      { id: 8, name: "Index Tip" },
      { id: 12, name: "Middle Tip" },
      { id: 16, name: "Ring Tip" },
      { id: 20, name: "Pinky Tip" }
    ];

    selectJoints.forEach(j => {
      const p = landmarks[j.id];
      if (p) {
        const tr = document.createElement('tr');
        tr.innerHTML = `
          <td><strong>${j.name}</strong></td>
          <td class="coord">${p.x.toFixed(3)}</td>
          <td class="coord">${p.y.toFixed(3)}</td>
          <td class="coord">${p.z.toFixed(3)}</td>
        `;
        tbody.appendChild(tr);
      }
    });
  }

  renderLandmarkTablePlaceholder() {
    const tbody = this.dom.landmarkTableBody;
    tbody.innerHTML = `
      <tr><td colspan="4" class="empty-list-msg">Waiting for hand coordinate feed...</td></tr>
    `;
  }

  renderAnglesTable(landmarks) {
    const tbody = this.dom.anglesTableBody;
    if (!tbody) return;
    tbody.innerHTML = "";

    const analysis = this.recognizer.getKnuckleAnalysis(landmarks);
    if (!analysis) return;

    const rowData = [
      { name: "Thumb", mcp: analysis.thumb.mcp, pip: analysis.thumb.ip, dir: analysis.thumb.dir },
      { name: "Index", mcp: analysis.index.mcp, pip: analysis.index.pip, dir: analysis.index.dir },
      { name: "Middle", mcp: analysis.middle.mcp, pip: analysis.middle.pip, dir: analysis.middle.dir },
      { name: "Ring", mcp: analysis.ring.mcp, pip: analysis.ring.pip, dir: analysis.ring.dir },
      { name: "Pinky", mcp: analysis.pinky.mcp, pip: analysis.pinky.pip, dir: analysis.pinky.dir }
    ];

    rowData.forEach(r => {
      const tr = document.createElement('tr');
      const mcpText = `${r.mcp.toFixed(1)}°`;
      const pipText = `${r.pip.toFixed(1)}°`;
      
      tr.innerHTML = `
        <td><strong>${r.name}</strong></td>
        <td class="coord">${mcpText}</td>
        <td class="coord">${pipText}</td>
        <td><span class="nlp-badge" style="background:rgba(6, 182, 212, 0.1); color:var(--color-cyan); border:1px solid hsla(188, 86%, 53%, 0.15); font-size:0.7rem;">${r.dir}</span></td>
      `;
      tbody.appendChild(tr);
    });
  }

  renderAnglesTablePlaceholder() {
    const tbody = this.dom.anglesTableBody;
    if (!tbody) return;
    tbody.innerHTML = `
      <tr><td colspan="4" class="empty-list-msg">Waiting for hand angle feed...</td></tr>
    `;
  }
}

// Initialise Application on load
window.addEventListener('DOMContentLoaded', () => {
  new App();
});

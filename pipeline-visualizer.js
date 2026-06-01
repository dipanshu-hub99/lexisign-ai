/**
 * LEXISIGN AI - Pipeline Visualizer
 * Core rendering engine for 3D skeletons, neural net animations, and coordinate charts.
 */

export class PipelineVisualizer {
  constructor(skeletonCanvas, nnCanvas, chartCanvas) {
    this.canvas = skeletonCanvas;
    this.nnCanvas = nnCanvas;
    this.chartCanvas = chartCanvas;

    this.ctx = this.canvas.getContext('2d');
    this.nnCtx = this.nnCanvas.getContext('2d');
    this.chartCtx = this.chartCanvas.getContext('2d');

    // Chart buffer
    this.chartData = {
      thumb: [],
      index: [],
      middle: []
    };
    this.maxChartPoints = 80;

    // Resizing setup
    this.resizeCanvases();
    window.addEventListener('resize', () => this.resizeCanvases());

    // Connection paths for drawing hand skeleton
    this.handConnections = [
      [0, 1], [1, 2], [2, 3], [3, 4], // Thumb
      [0, 5], [5, 6], [6, 7], [7, 8], // Index
      [9, 10], [10, 11], [11, 12],     // Middle (joint to wrist 9-0 drawn via palm)
      [13, 14], [14, 15], [15, 16],    // Ring
      [0, 17], [17, 18], [18, 19], [19, 20], // Pinky
      // Palm connections
      [5, 9], [9, 13], [13, 17]
    ];

    // Neural Net nodes configuration
    this.nnNodes = {
      input: 8,   // Visual representative inputs
      hidden: 6,
      output: 4
    };
    this.pulses = [];
    this.initPulses();
  }

  resizeCanvases() {
    const fitToParent = (canvas) => {
      const rect = canvas.parentElement.getBoundingClientRect();
      canvas.width = rect.width * window.devicePixelRatio;
      canvas.height = rect.height * window.devicePixelRatio;
      const ctx = canvas.getContext('2d');
      ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
    };

    if (this.canvas) fitToParent(this.canvas);
    if (this.nnCanvas) fitToParent(this.nnCanvas);
    if (this.chartCanvas) fitToParent(this.chartCanvas);
  }

  // Draw the 3D-like hand skeleton
  drawHand(landmarks, mirrored = true) {
    const ctx = this.ctx;
    const w = this.canvas.width / window.devicePixelRatio;
    const h = this.canvas.height / window.devicePixelRatio;

    ctx.clearRect(0, 0, w, h);

    if (!landmarks || landmarks.length === 0) {
      // Draw grid placeholder if no hand
      this.drawScannerGrid(ctx, w, h);
      return;
    }

    // Colors mapping for fingers
    const getJointColor = (id) => {
      if (id === 0) return '#6b7280'; // Wrist
      if (id >= 1 && id <= 4) return '#06b6d4'; // Thumb (Cyan)
      if (id >= 5 && id <= 8) return '#a855f7'; // Index (Purple)
      if (id >= 9 && id <= 12) return '#10b981'; // Middle (Green)
      if (id >= 13 && id <= 16) return '#f97316'; // Ring (Orange)
      return '#ec4899'; // Pinky (Pink)
    };

    // Project 3D normalized coords onto 2D canvas size
    const points = landmarks.map(lm => {
      let x = lm.x * w;
      if (mirrored) {
        x = (1 - lm.x) * w;
      }
      return {
        x: x,
        y: lm.y * h,
        z: lm.z // relative depth for sizes
      };
    });

    // Draw connection lines
    ctx.lineWidth = 3;
    this.handConnections.forEach(([start, end]) => {
      const p1 = points[start];
      const p2 = points[end];
      if (p1 && p2) {
        // Gradient styling based on finger type
        const grad = ctx.createLinearGradient(p1.x, p1.y, p2.x, p2.y);
        grad.addColorStop(0, getJointColor(start));
        grad.addColorStop(1, getJointColor(end));
        
        ctx.strokeStyle = grad;
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.stroke();
      }
    });

    // Draw joints
    points.forEach((p, idx) => {
      const radius = Math.max(3, 7 + (p.z * 15)); // Z scaling for depth perception
      ctx.fillStyle = getJointColor(idx);
      ctx.beginPath();
      ctx.arc(p.x, p.y, radius, 0, 2 * Math.PI);
      ctx.fill();

      // Add a subtle outer glow to fingertips
      if ([4, 8, 12, 16, 20].includes(idx)) {
        ctx.shadowColor = getJointColor(idx);
        ctx.shadowBlur = 10;
        ctx.fillStyle = '#ffffff';
        ctx.beginPath();
        ctx.arc(p.x, p.y, radius * 0.6, 0, 2 * Math.PI);
        ctx.fill();
        ctx.shadowBlur = 0; // reset
      }

      // Draw node index for developer-like feel
      ctx.fillStyle = '#ffffff';
      ctx.font = '8px monospace';
      ctx.fillText(idx, p.x + radius + 2, p.y + 3);
    });
  }

  drawScannerGrid(ctx, w, h) {
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.05)';
    ctx.lineWidth = 1;
    const size = 30;
    
    for (let x = 0; x < w; x += size) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    
    for (let y = 0; y < h; y += size) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    // Scanning target corners
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.2)';
    ctx.lineWidth = 2;
    const margin = 40;
    const len = 20;

    // Top-left
    ctx.beginPath();
    ctx.moveTo(margin, margin + len);
    ctx.lineTo(margin, margin);
    ctx.lineTo(margin + len, margin);
    ctx.stroke();

    // Top-right
    ctx.beginPath();
    ctx.moveTo(w - margin, margin + len);
    ctx.lineTo(w - margin, margin);
    ctx.lineTo(w - margin - len, margin);
    ctx.stroke();

    // Bottom-left
    ctx.beginPath();
    ctx.moveTo(margin, h - margin - len);
    ctx.lineTo(margin, h - margin);
    ctx.lineTo(margin + len, h - margin);
    ctx.stroke();

    // Bottom-right
    ctx.beginPath();
    ctx.moveTo(w - margin, h - margin - len);
    ctx.lineTo(w - margin, h - margin);
    ctx.lineTo(w - margin - len, h - margin);
    ctx.stroke();

    // Center text
    ctx.fillStyle = 'rgba(255, 255, 255, 0.2)';
    ctx.font = '13px "Inter", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('CAMERA DISCONNECTED / WAITING FOR HAND', w / 2, h / 2);
  }

  // Draw Neural Net Structure & Pulses
  initPulses() {
    // Generate static pulse lines
    for (let i = 0; i < 15; i++) {
      this.pulses.push({
        layer: Math.floor(Math.random() * 2), // 0: input->hidden, 1: hidden->output
        startIdx: 0,
        endIdx: 0,
        progress: Math.random(),
        speed: 0.015 + Math.random() * 0.01
      });
    }
  }

  drawNeuralNet(activeLandmarks = null) {
    const ctx = this.nnCtx;
    const w = this.nnCanvas.width / window.devicePixelRatio;
    const h = this.nnCanvas.height / window.devicePixelRatio;

    ctx.clearRect(0, 0, w, h);

    const layers = [this.nnNodes.input, this.nnNodes.hidden, this.nnNodes.output];
    const layerXs = [40, w / 2, w - 40];
    const nodeYLists = [];

    // Calculate node coordinates
    layers.forEach((count, lIdx) => {
      const yList = [];
      const spacing = h / (count + 1);
      for (let i = 0; i < count; i++) {
        yList.push(spacing * (i + 1));
      }
      nodeYLists.push(yList);
    });

    // Draw connections
    ctx.lineWidth = 1;
    for (let l = 0; l < 2; l++) {
      const x1 = layerXs[l];
      const x2 = layerXs[l + 1];
      const y1List = nodeYLists[l];
      const y2List = nodeYLists[l + 1];

      y1List.forEach((y1, i) => {
        y2List.forEach((y2, j) => {
          // Weight representation: stronger/brighter if activated
          let opacity = 0.08;
          if (activeLandmarks && l === 0 && i < activeLandmarks.length) {
            opacity = 0.15 + (activeLandmarks[i] * 0.15); // Glow lines matching active inputs
          }
          ctx.strokeStyle = `hsla(271, 91%, 65%, ${opacity})`;
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        });
      });
    }

    // Draw active traveling pulses
    ctx.lineWidth = 2.5;
    this.pulses.forEach(p => {
      p.progress += p.speed;
      if (p.progress > 1) {
        p.progress = 0;
        p.layer = Math.floor(Math.random() * 2);
        const lCount = layers[p.layer];
        const nextCount = layers[p.layer + 1];
        p.startIdx = Math.floor(Math.random() * lCount);
        p.endIdx = Math.floor(Math.random() * nextCount);
      }

      const x1 = layerXs[p.layer];
      const x2 = layerXs[p.layer + 1];
      const y1 = nodeYLists[p.layer][p.startIdx];
      const y2 = nodeYLists[p.layer + 1][p.endIdx];

      if (y1 && y2) {
        const cx = x1 + (x2 - x1) * p.progress;
        const cy = y1 + (y2 - y1) * p.progress;
        
        ctx.strokeStyle = p.layer === 0 ? 'rgba(6, 182, 212, 0.7)' : 'rgba(168, 85, 247, 0.7)';
        ctx.beginPath();
        ctx.moveTo(cx - (x2 - x1) * 0.1, cy - (y2 - y1) * 0.1);
        ctx.lineTo(cx, cy);
        ctx.stroke();
      }
    });

    // Draw nodes
    const nodeRadius = 8;
    layers.forEach((count, lIdx) => {
      const x = layerXs[lIdx];
      const yList = nodeYLists[lIdx];

      yList.forEach((y, nIdx) => {
        let isGlow = false;
        let color = '#374151'; // inactive: slate grey
        let glowColor = 'transparent';

        if (lIdx === 0) {
          // Input nodes
          color = 'rgba(6, 182, 212, 0.3)';
          if (activeLandmarks && nIdx < activeLandmarks.length && activeLandmarks[nIdx] > 0.6) {
            color = 'var(--color-cyan)';
            isGlow = true;
            glowColor = 'var(--color-cyan-glow)';
          }
        } else if (lIdx === 1) {
          // Hidden nodes
          color = 'rgba(168, 85, 247, 0.3)';
          if (activeLandmarks && Math.random() < 0.4) { // simulate active weight activations
            color = 'var(--color-purple)';
            isGlow = true;
            glowColor = 'var(--color-purple-glow)';
          }
        } else {
          // Output nodes
          color = 'rgba(16, 185, 129, 0.3)';
          if (activeLandmarks && nIdx === 0) { // Highlight main prediction
            color = 'var(--color-green)';
            isGlow = true;
            glowColor = 'var(--color-green-glow)';
          }
        }

        if (isGlow) {
          ctx.shadowColor = glowColor;
          ctx.shadowBlur = 10;
        }

        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(x, y, nodeRadius, 0, 2 * Math.PI);
        ctx.fill();
        
        ctx.strokeStyle = 'rgba(255,255,255,0.1)';
        ctx.lineWidth = 1.5;
        ctx.stroke();

        ctx.shadowBlur = 0; // reset
      });
    });
  }

  // Draw Real-time Coordinate Chart
  pushChartData(landmarks) {
    if (!landmarks || landmarks.length < 13) return;
    
    // Add Y-coordinate of tips (normalise around 0.5)
    // Subtraction helps inverting chart lines so "up" on screen looks like "up" on chart
    const thumbY = 1 - landmarks[4].y;
    const indexY = 1 - landmarks[8].y;
    const middleY = 1 - landmarks[12].y;

    this.chartData.thumb.push(thumbY);
    this.chartData.index.push(indexY);
    this.chartData.middle.push(middleY);

    // Limit buffer length
    if (this.chartData.thumb.length > this.maxChartPoints) {
      this.chartData.thumb.shift();
      this.chartData.index.shift();
      this.chartData.middle.shift();
    }
  }

  clearChart() {
    this.chartData.thumb = [];
    this.chartData.index = [];
    this.chartData.middle = [];
  }

  drawCoordinateChart() {
    const ctx = this.chartCtx;
    const w = this.chartCanvas.width / window.devicePixelRatio;
    const h = this.chartCanvas.height / window.devicePixelRatio;

    ctx.clearRect(0, 0, w, h);

    // Draw background grid lines
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.03)';
    ctx.lineWidth = 1;
    const rows = 4;
    for (let r = 1; r < rows; r++) {
      const y = (h / rows) * r;
      ctx.beginPath();
      ctx.moveTo(10, y);
      ctx.lineTo(w - 10, y);
      ctx.stroke();
    }

    const drawLine = (data, strokeColor) => {
      if (data.length < 2) return;
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 2;
      ctx.beginPath();
      
      const step = (w - 20) / (this.maxChartPoints - 1);
      
      data.forEach((val, idx) => {
        // Map val (typically 0.1 to 0.9) to canvas height
        const x = 10 + idx * step;
        // Invert Y mapping to match screen coordinates
        const y = h - 20 - (val * (h - 40));
        
        if (idx === 0) {
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
      });
      ctx.stroke();
    };

    // Draw charts for the three fingertips
    drawLine(this.chartData.thumb, 'var(--color-cyan)');
    drawLine(this.chartData.index, 'var(--color-purple)');
    drawLine(this.chartData.middle, 'var(--color-green)');
  }
}

/**
 * LEXISIGN AI - Dataset Builder
 * Handles recording and exporting of spatial-temporal coordinate sequences.
 */

export class DatasetBuilder {
  constructor(uiElements) {
    this.ui = uiElements;
    this.recordedSamples = [];
    
    // Recording state
    this.isRecording = false;
    this.isCountingDown = false;
    this.currentLabel = "";
    this.recordedFrames = [];
    this.frameCountTarget = 30;

    this.initEvents();
  }

  initEvents() {
    this.ui.startRecordBtn.addEventListener('click', () => this.startRecordingProcess());
    this.ui.exportBtn.addEventListener('click', () => this.exportDataset());
  }

  // Set the visual state
  updateUIList() {
    const list = this.ui.samplesList;
    list.innerHTML = "";

    if (this.recordedSamples.length === 0) {
      list.innerHTML = `<li class="empty-list-msg">No samples recorded yet. Choose a label and press Record.</li>`;
      this.ui.exportBtn.disabled = true;
      this.ui.sampleCount.innerText = "0";
      return;
    }

    this.ui.exportBtn.disabled = false;
    this.ui.sampleCount.innerText = this.recordedSamples.length.toString();

    this.recordedSamples.forEach((sample, idx) => {
      const li = document.createElement('li');
      li.innerHTML = `
        <div>
          <span class="sample-label">${sample.label}</span>
          <span class="sample-frames">(${sample.frames.length} frames, ${sample.timestamp})</span>
        </div>
        <button class="btn-delete-sample" data-idx="${idx}">✕</button>
      `;
      list.appendChild(li);
    });

    // Wire up delete buttons
    list.querySelectorAll('.btn-delete-sample').forEach(btn => {
      btn.addEventListener('click', (e) => {
        const idx = parseInt(e.target.getAttribute('data-idx'));
        this.deleteSample(idx);
      });
    });
  }

  deleteSample(idx) {
    this.recordedSamples.splice(idx, 1);
    this.updateUIList();
  }

  startRecordingProcess() {
    if (this.isRecording || this.isCountingDown) return;

    this.currentLabel = this.ui.labelInput.value.trim().toUpperCase() || "GESTURE";
    this.isCountingDown = true;
    
    this.ui.countdownTimer.classList.remove('hide');
    this.ui.startRecordBtn.disabled = true;

    let countdown = 3;
    this.ui.countdownTimer.innerText = countdown.toString();

    const timer = setInterval(() => {
      countdown--;
      if (countdown > 0) {
        this.ui.countdownTimer.innerText = countdown.toString();
      } else {
        clearInterval(timer);
        this.ui.countdownTimer.classList.add('hide');
        this.isCountingDown = false;
        this.startCapture();
      }
    }, 1000);
  }

  startCapture() {
    this.isRecording = true;
    this.recordedFrames = [];
    
    // Show progress bar
    this.ui.progressWrapper.classList.remove('hide');
    this.ui.progressFill.style.width = "0%";
    this.ui.frameCountText.innerText = `0/${this.frameCountTarget}`;
  }

  // Push landmarks from the active hand tracker to the dataset
  captureFrame(landmarks) {
    if (!this.isRecording || !landmarks || landmarks.length < 21) return;

    // Deep copy coordinates
    const frameData = landmarks.map(lm => ({ x: lm.x, y: lm.y, z: lm.z }));
    this.recordedFrames.push(frameData);

    const count = this.recordedFrames.length;
    const progress = (count / this.frameCountTarget) * 100;
    
    this.ui.progressFill.style.width = `${progress}%`;
    this.ui.frameCountText.innerText = `${count}/${this.frameCountTarget}`;

    if (count >= this.frameCountTarget) {
      this.finishRecording();
    }
  }

  finishRecording() {
    this.isRecording = false;
    
    // Hide progress bar
    setTimeout(() => {
      this.ui.progressWrapper.classList.add('hide');
      this.ui.startRecordBtn.disabled = false;
    }, 800);

    // Save sample
    const date = new Date();
    const timeStr = date.toTimeString().split(' ')[0];
    
    this.recordedSamples.push({
      label: this.currentLabel,
      frames: this.recordedFrames,
      timestamp: timeStr
    });

    this.updateUIList();
    this.showToastNotification(`Saved sample for "${this.currentLabel}"!`);
  }

  showToastNotification(message) {
    const toast = document.getElementById('gesture-toast');
    if (toast) {
      toast.innerText = message;
      toast.classList.add('show');
      setTimeout(() => {
        toast.classList.remove('show');
      }, 2500);
    }
  }

  exportDataset() {
    if (this.recordedSamples.length === 0) return;

    const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(this.recordedSamples, null, 2));
    const downloadAnchor = document.createElement('a');
    downloadAnchor.setAttribute("href", dataStr);
    downloadAnchor.setAttribute("download", `isl_landmark_dataset_${Date.now()}.json`);
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
  }
}

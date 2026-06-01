/**
 * LEXISIGN AI - Upgraded Gesture Recognizer Engine
 * Math-based joint angle, finger direction, and Fingerpose classifier.
 */

export class GestureRecognizer {
  constructor() {
    this.frameBuffer = [];
    this.bufferSize = 30; // ~1 second of frames at 30fps
    
    // Dynamic Vocabularies
    this.dynamicVocab = {
      'HELLO': 'Hello (Waving Hand)',
      'YES': 'Yes (Nodding Fist)',
      'NO': 'No (Snapping Fingers)',
      'THANK_YOU': 'Thank You (Forward Sweep)',
      'LOVE': 'Love (ILY Handshape)',
      'FAMILY': 'Family (Circulating F-Hand)'
    };

    // Calibration thresholds
    this.calibrationProfile = {
      isActive: false,
      distRU: 0.045,      // separation threshold between R and U tip-distance
      distUV: 0.075,      // separation threshold between U and V tip-distance
      middleCurlGH: 0.70  // curl ratio threshold between G and H middle curl
    };
    this.loadSavedProfile();

    // Initialize Fingerpose if loaded
    this.fpEstimator = null;
    this.initFingerposeGestures();
  }

  // Calculate Euclidean distance in 3D
  dist(p1, p2) {
    if (!p1 || !p2) return 0;
    return Math.sqrt(
      Math.pow(p1.x - p2.x, 2) +
      Math.pow(p1.y - p2.y, 2) +
      Math.pow(p1.z - p2.z, 2)
    );
  }

  // Vector helper for angle calculations
  getVector(p1, p2) {
    return {
      x: p2.x - p1.x,
      y: p2.y - p1.y,
      z: p2.z - p1.z
    };
  }

  // Calculate bend angle at joint B between points A and C (A -> B -> C)
  // Straight joint = 180 degrees, fully bent joint is closer to 60-90 degrees.
  calculateJointAngle(p1, p2, p3) {
    if (!p1 || !p2 || !p3) return 180;

    // Vectors BA and BC
    const vBA = this.getVector(p2, p1);
    const vBC = this.getVector(p2, p3);

    // Dot product
    const dot = vBA.x * vBC.x + vBA.y * vBC.y + vBA.z * vBC.z;

    // Magnitudes
    const magBA = Math.sqrt(vBA.x * vBA.x + vBA.y * vBA.y + vBA.z * vBA.z);
    const magBC = Math.sqrt(vBC.x * vBC.x + vBC.y * vBC.y + vBC.z * vBC.z);

    if (magBA === 0 || magBC === 0) return 180;

    // Angle cosine
    let cosTheta = dot / (magBA * magBC);
    // Clamp to prevent floating point inaccuracies
    cosTheta = Math.max(-1, Math.min(1, cosTheta));

    // Radians to degrees
    const angleRad = Math.acos(cosTheta);
    return (angleRad * 180) / Math.PI;
  }

  // Calculate 2D direction vectors of each finger (pointing in the XY plane)
  getFingerDirection2D(mcp, tip) {
    if (!mcp || !tip) return 'Unknown';

    // Calculate angle in the XY plane. Note Y is inverted because in screen coords, Y increases downwards.
    const dy = -(tip.y - mcp.y);
    const dx = tip.x - mcp.x;
    
    // Angle in degrees from -180 to 180
    const angle = (Math.atan2(dy, dx) * 180) / Math.PI;

    // Map angle to Fingerpose Directions
    if (angle >= 67.5 && angle <= 112.5) return 'Up';
    if (angle >= -112.5 && angle <= -67.5) return 'Down';
    if (angle >= -22.5 && angle <= 22.5) return 'Horizontal Right';
    if (angle > 135 || angle < -135) return 'Horizontal Left';
    
    if (angle > 22.5 && angle < 67.5) return 'Diagonal Up Right';
    if (angle > 112.5 && angle < 135) return 'Diagonal Up Left';
    if (angle > -67.5 && angle < -22.5) return 'Diagonal Down Right';
    if (angle > -135 && angle < -112.5) return 'Diagonal Down Left';

    return 'Diagonal';
  }

  // Differentiate fingers curls in percentage for table stats (compat code)
  getFingerCurl(landmarks, tip, pip, mcp, wrist = 0) {
    const l = landmarks;
    const dTipWrist = this.dist(l[tip], l[wrist]);
    const dPipWrist = this.dist(l[pip], l[wrist]);
    const ratio = dTipWrist / dPipWrist;
    if (ratio < 0.85) return 1.0;
    if (ratio > 1.1) return 0.0;
    return (1.1 - ratio) / (1.1 - 0.85);
  }

  getThumbCurl(landmarks) {
    const l = landmarks;
    const dTipMCP9 = this.dist(l[4], l[9]);
    const dMCP2MCP9 = this.dist(l[2], l[9]);
    const ratio = dTipMCP9 / dMCP2MCP9;
    if (ratio < 0.75) return 1.0;
    if (ratio > 1.1) return 0.0;
    return (1.1 - ratio) / (1.1 - 0.75);
  }

  // Get full analytical angles & directions for visualizer tab
  getKnuckleAnalysis(landmarks) {
    if (!landmarks || landmarks.length < 21) return null;

    return {
      thumb: {
        mcp: this.calculateJointAngle(landmarks[1], landmarks[2], landmarks[3]),
        ip: this.calculateJointAngle(landmarks[2], landmarks[3], landmarks[4]),
        dir: this.getFingerDirection2D(landmarks[2], landmarks[4])
      },
      index: {
        mcp: this.calculateJointAngle(landmarks[0], landmarks[5], landmarks[6]),
        pip: this.calculateJointAngle(landmarks[5], landmarks[6], landmarks[7]),
        dip: this.calculateJointAngle(landmarks[6], landmarks[7], landmarks[8]),
        dir: this.getFingerDirection2D(landmarks[5], landmarks[8])
      },
      middle: {
        mcp: this.calculateJointAngle(landmarks[0], landmarks[9], landmarks[10]),
        pip: this.calculateJointAngle(landmarks[9], landmarks[10], landmarks[11]),
        dip: this.calculateJointAngle(landmarks[10], landmarks[11], landmarks[12]),
        dir: this.getFingerDirection2D(landmarks[9], landmarks[12])
      },
      ring: {
        mcp: this.calculateJointAngle(landmarks[0], landmarks[13], landmarks[14]),
        pip: this.calculateJointAngle(landmarks[13], landmarks[14], landmarks[15]),
        dip: this.calculateJointAngle(landmarks[14], landmarks[15], landmarks[16]),
        dir: this.getFingerDirection2D(landmarks[13], landmarks[16])
      },
      pinky: {
        mcp: this.calculateJointAngle(landmarks[0], landmarks[17], landmarks[18]),
        pip: this.calculateJointAngle(landmarks[17], landmarks[18], landmarks[19]),
        dip: this.calculateJointAngle(landmarks[18], landmarks[19], landmarks[20]),
        dir: this.getFingerDirection2D(landmarks[17], landmarks[20])
      }
    };
  }

  // Setup Fingerpose descriptors
  initFingerposeGestures() {
    if (typeof fp === 'undefined') {
      console.warn("Fingerpose library is not loaded from CDN yet. Fallback mode will handle estimation.");
      return;
    }

    const { GestureDescription, Finger, FingerCurl, FingerDirection, GestureEstimator } = fp;
    const gestures = [];

    // Helper to generate descriptors quickly
    const buildGesture = (name, curls, directions) => {
      const desc = new GestureDescription(name);
      for (let f = 0; f < 5; f++) {
        if (curls[f] !== undefined && curls[f] !== null) {
          desc.addCurl(f, curls[f], 1.0);
        }
        if (directions[f] !== undefined && directions[f] !== null) {
          if (Array.isArray(directions[f])) {
            directions[f].forEach(d => desc.addDirection(f, d, 1.0));
          } else {
            desc.addDirection(f, directions[f], 1.0);
          }
        }
      }
      return desc;
    };

    // Constant aliases
    const NC = FingerCurl.NoCurl;
    const HC = FingerCurl.HalfCurl;
    const FC = FingerCurl.FullCurl;

    const VU = FingerDirection.VerticalUp;
    const VD = FingerDirection.VerticalDown;
    const HL = FingerDirection.HorizontalLeft;
    const HR = FingerDirection.HorizontalRight;
    const DUL = FingerDirection.DiagonalUpLeft;
    const DUR = FingerDirection.DiagonalUpRight;
    const DDL = FingerDirection.DiagonalDownLeft;
    const DDR = FingerDirection.DiagonalDownRight;

    const allDirs = [VU, VD, HL, HR, DUL, DUR, DDL, DDR];
    const upDiag = [VU, DUL, DUR];
    const sideDiag = [HL, HR, DUL, DUR];
    const downDiag = [VD, DDL, DDR];

    // Define all 26 ASL alphabet signs
    // A: Fist, thumb extended up at side
    gestures.push(buildGesture('A', [NC, FC, FC, FC, FC], [upDiag, null, null, null, null]));

    // B: Flat open hand, thumb tucked across palm
    gestures.push(buildGesture('B', [FC, NC, NC, NC, NC], [null, VU, VU, VU, VU]));

    // C: Curved cup hand shape
    gestures.push(buildGesture('C', [HC, HC, HC, HC, HC], [sideDiag, sideDiag, sideDiag, sideDiag, sideDiag]));

    // D: Index pointing vertical up, other fingers curled
    gestures.push(buildGesture('D', [FC, NC, FC, FC, FC], [null, VU, null, null, null]));

    // E: Fist shape with fingernails overlapping thumb
    gestures.push(buildGesture('E', [FC, FC, FC, FC, FC], [null, upDiag, upDiag, upDiag, upDiag]));

    // F: Thumb and Index touch, Middle, Ring, Pinky open
    gestures.push(buildGesture('F', [FC, FC, NC, NC, NC], [null, null, VU, VU, VU]));

    // G: Index pointing sideways, thumb pointing up/sideways, others curled
    gestures.push(buildGesture('G', [NC, NC, FC, FC, FC], [sideDiag, sideDiag, null, null, null]));

    // H: Index and Middle pointing sideways, others curled
    gestures.push(buildGesture('H', [FC, NC, NC, FC, FC], [null, sideDiag, sideDiag, null, null]));

    // I: Pinky pointing up, others curled
    gestures.push(buildGesture('I', [FC, FC, FC, FC, NC], [null, null, null, null, VU]));

    // J: Pinky up (static target)
    gestures.push(buildGesture('J', [FC, FC, FC, FC, NC], [null, null, null, null, upDiag]));

    // K: Index up, Middle pointing diagonal-forward, thumb touching middle
    gestures.push(buildGesture('K', [NC, NC, NC, FC, FC], [upDiag, VU, upDiag, null, null]));

    // L: Index vertical up, thumb pointing horizontal out, others curled
    gestures.push(buildGesture('L', [NC, NC, FC, FC, FC], [sideDiag, VU, null, null, null]));

    // M: Fist, thumb tucked under index/middle/ring
    gestures.push(buildGesture('M', [FC, FC, FC, FC, FC], [null, null, null, null, null]));

    // N: Fist, thumb tucked under index/middle
    gestures.push(buildGesture('N', [FC, FC, FC, FC, FC], [null, null, null, null, null]));

    // O: All fingers curved touching thumb tip
    gestures.push(buildGesture('O', [HC, HC, HC, HC, HC], [null, null, null, null, null]));

    // P: Like K but index/middle point downwards
    gestures.push(buildGesture('P', [NC, NC, NC, FC, FC], [null, downDiag, downDiag, null, null]));

    // Q: Like G but pointing downwards
    gestures.push(buildGesture('Q', [NC, NC, FC, FC, FC], [downDiag, downDiag, null, null, null]));

    // R: Index and Middle crossed, others curled
    gestures.push(buildGesture('R', [FC, NC, NC, FC, FC], [null, VU, VU, null, null]));

    // S: Standard fist, thumb over index/middle
    gestures.push(buildGesture('S', [FC, FC, FC, FC, FC], [null, null, null, null, null]));

    // T: Fist, thumb tucked under index
    gestures.push(buildGesture('T', [FC, FC, FC, FC, FC], [null, null, null, null, null]));

    // U: Index and Middle straight pointing up, touching
    gestures.push(buildGesture('U', [FC, NC, NC, FC, FC], [null, VU, VU, null, null]));

    // V: Index and Middle straight pointing up, spread in V
    gestures.push(buildGesture('V', [FC, NC, NC, FC, FC], [null, VU, VU, null, null]));

    // W: Index, Middle, Ring pointing up, spread in W
    gestures.push(buildGesture('W', [FC, NC, NC, NC, FC], [null, VU, VU, VU, null]));

    // X: Index hooked (half curled) pointing up, others curled
    gestures.push(buildGesture('X', [FC, HC, FC, FC, FC], [null, VU, null, null, null]));

    // Y: Thumb and Pinky extended out, others curled
    gestures.push(buildGesture('Y', [NC, FC, FC, FC, NC], [sideDiag, null, null, null, upDiag]));

    // Z: Index pointing up (same as D, tracked dynamically later)
    gestures.push(buildGesture('Z', [FC, NC, FC, FC, FC], [null, VU, null, null, null]));

    // Build the Estimator
    this.fpEstimator = new GestureEstimator(gestures);
  }

  // Classify a static frame of 21 landmarks using Fingerpose + Heuristics
  classifyStaticFrame(landmarks) {
    if (!landmarks || landmarks.length < 21) return { char: '-', confidence: 0 };

    // 1. If Fingerpose is not initialized, run fallback rules
    if (!this.fpEstimator) {
      return this.fallbackClassify(landmarks);
    }

    // 2. Format MediaPipe landmarks into Fingerpose structure [[x,y,z], ...]
    const fpLandmarks = landmarks.map(lm => [lm.x, lm.y, lm.z]);

    // Estimate gestures. Threshold at 5.0 to get all candidate overlaps.
    const estimation = this.fpEstimator.estimate(fpLandmarks, 5.0);

    if (!estimation || estimation.gestures.length === 0) {
      return { char: '-', confidence: 0 };
    }

    // Sort matching gestures by score (out of 10)
    const matches = estimation.gestures.sort((a, b) => b.score - a.score);
    let bestMatch = matches[0];
    let matchedChar = bestMatch.name;
    let confidence = bestMatch.score / 10;

    // 3. Resolve Ambiguities using Knuckle distances & relative offsets
    const resolved = this.disambiguate(landmarks, matchedChar, confidence);
    matchedChar = resolved.char;
    confidence = resolved.confidence;

    // 4. Apply CONFIDENCE THRESHOLD of 85% (8.5/10 score) for similar/ambiguous categories
    // Similar subsets: (R, U, V), (M, N, S, T), (G, H)
    const ambiguousSet = ['R', 'U', 'V', 'M', 'N', 'S', 'T', 'G', 'H'];
    if (ambiguousSet.includes(matchedChar) && confidence < 0.85) {
      return { char: 'uncertain', confidence: confidence };
    }

    // Direct filter for any matched letter below 85% to satisfy instruction #4
    if (confidence < 0.85) {
      return { char: 'uncertain', confidence: confidence };
    }

    return { char: matchedChar, confidence: confidence };
  }

  // Hybrid resolver for identical Fingerpose classifications
  disambiguate(landmarks, char, confidence) {
    // A. Separating R, U, V (Index & Middle open, Ring & Pinky closed)
    if (char === 'R' || char === 'U' || char === 'V') {
      const dIndexMiddleTips = this.dist(landmarks[8], landmarks[12]);
      
      // Calculate crossing check for R (index crossed in front of middle)
      // We check the tip distance relative to calibrated limits
      if (dIndexMiddleTips < this.calibrationProfile.distRU) {
        // Tips are touching or crossed
        // R has a tighter crossing structure than U. Let's make 0.85 * distRU the cutoff for crossing
        if (dIndexMiddleTips < this.calibrationProfile.distRU * 0.85) {
          return { char: 'R', confidence: 0.95 };
        } else {
          return { char: 'U', confidence: 0.92 };
        }
      } else if (dIndexMiddleTips >= this.calibrationProfile.distRU && dIndexMiddleTips < this.calibrationProfile.distUV) {
        return { char: 'U', confidence: 0.94 };
      } else {
        // Tips are spread
        return { char: 'V', confidence: 0.96 };
      }
    }

    // B. Separating G and H (Pointing sideways)
    if (char === 'G' || char === 'H') {
      // G: Index extended, Middle curled.
      // H: Index extended, Middle extended.
      // Check Middle finger curl ratio against calibrated threshold
      const middleCurl = this.getFingerCurl(landmarks, 12, 10, 9);
      if (middleCurl > this.calibrationProfile.middleCurlGH) {
        return { char: 'G', confidence: 0.93 };
      } else {
        return { char: 'H', confidence: 0.95 };
      }
    }

    // C. Separating M, N, S, T (Fist shapes, all curls full)
    if (char === 'M' || char === 'N' || char === 'S' || char === 'T') {
      const thumbTip = landmarks[4];
      const indexKnuckle = landmarks[5];
      const middleKnuckle = landmarks[9];
      const ringKnuckle = landmarks[13];

      // Relative distances
      const dT_Index = this.dist(thumbTip, indexKnuckle);
      const dT_Middle = this.dist(thumbTip, middleKnuckle);
      const dT_Ring = this.dist(thumbTip, ringKnuckle);

      // Check height: S usually has thumb folded over index/middle knuckles
      if (thumbTip.y < indexKnuckle.y + 0.02 && dT_Middle < 0.06 && thumbTip.x > indexKnuckle.x - 0.02) {
        return { char: 'S', confidence: 0.92 };
      }

      // Check X positions for tuck points:
      // T: thumb tucked under index (closest to index knuckle)
      // N: thumb tucked between index and middle (closest to middle knuckle)
      // M: thumb tucked under middle and ring (closest to ring knuckle)
      if (dT_Index < dT_Middle && dT_Index < dT_Ring) {
        return { char: 'T', confidence: 0.91 };
      } else if (dT_Middle < dT_Index && dT_Middle < dT_Ring) {
        return { char: 'N', confidence: 0.93 };
      } else {
        return { char: 'M', confidence: 0.90 };
      }
    }

    // D. Explicit check to verify L and B are distinguished
    if (char === 'L') {
      // Ensure middle, ring, pinky are curled. If not, it's not L.
      const middleCurl = this.getFingerCurl(landmarks, 12, 10, 9);
      const ringCurl = this.getFingerCurl(landmarks, 16, 14, 13);
      if (middleCurl < 0.6 || ringCurl < 0.6) {
        return { char: 'uncertain', confidence: 0.5 };
      }
    }

    if (char === 'B') {
      // Ensure 4 fingers are straight. If index is curled, it's not B.
      const indexCurl = this.getFingerCurl(landmarks, 8, 6, 5);
      if (indexCurl > 0.4) {
        return { char: 'uncertain', confidence: 0.5 };
      }
    }

    return { char, confidence };
  }

  // Fallback heuristic classifier if Fingerpose CDN fails
  fallbackClassify(landmarks) {
    const thumbCurl = this.getThumbCurl(landmarks);
    const indexCurl = this.getFingerCurl(landmarks, 8, 6, 5);
    const middleCurl = this.getFingerCurl(landmarks, 12, 10, 9);
    const ringCurl = this.getFingerCurl(landmarks, 16, 14, 13);
    const pinkyCurl = this.getFingerCurl(landmarks, 20, 18, 17);

    // L: Index and Thumb open, Middle, Ring, Pinky curled
    if (indexCurl < 0.25 && thumbCurl < 0.25 && middleCurl > 0.8 && ringCurl > 0.8 && pinkyCurl > 0.8) {
      return { char: 'L', confidence: 0.95 };
    }

    // B: Index, Middle, Ring, Pinky open, Thumb curled
    if (indexCurl < 0.25 && middleCurl < 0.25 && ringCurl < 0.25 && pinkyCurl < 0.25 && thumbCurl > 0.7) {
      return { char: 'B', confidence: 0.90 };
    }

    // L/B Fallbacks
    return { char: '-', confidence: 0 };
  }

  // Buffer coordinate sequences and output dynamic gestures
  addFrameToBuffer(landmarks) {
    if (!landmarks || landmarks.length < 21) return null;
    
    const frameData = landmarks.map(p => ({ x: p.x, y: p.y, z: p.z }));
    this.frameBuffer.push(frameData);
    
    if (this.frameBuffer.length > this.bufferSize) {
      this.frameBuffer.shift();
    }

    return this.classifySequence();
  }

  classifySequence() {
    if (this.frameBuffer.length < 15) return null;

    const frames = this.frameBuffer;
    const n = frames.length;
    const wristYs = frames.map(f => f[0].y);
    const wristXs = frames.map(f => f[0].x);

    const stdDev = (arr) => {
      const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
      return Math.sqrt(arr.map(x => Math.pow(x - mean, 2)).reduce((a, b) => a + b, 0) / arr.length);
    };

    const stdX = stdDev(wristXs);
    const stdY = stdDev(wristYs);

    const lastFrame = frames[n - 1];
    const currentStatic = this.classifyStaticFrame(lastFrame);

    // 1. "HELLO" - Waving gesture (Flat B-hand moving side-to-side)
    if (stdX > 0.045 && stdY < 0.02) {
      const openCount = frames.filter(f => this.getFingerCurl(f, 8, 6, 5) < 0.3).length;
      if (openCount > n * 0.5) {
        return { word: 'HELLO', confidence: 0.90 };
      }
    }

    // 2. "YES" - Nodding fist (Fist A-shape moving up-and-down)
    if (stdY > 0.035 && stdX < 0.02) {
      const fistCount = frames.filter(f => this.getFingerCurl(f, 8, 6, 5) > 0.7).length;
      if (fistCount > n * 0.5) {
        return { word: 'YES', confidence: 0.88 };
      }
    }

    // 3. "NO" - Snapping index and middle down to meet thumb
    const startFrame = frames[0];
    const endFrame = frames[n - 1];
    const dThumbIndexStart = this.dist(startFrame[4], startFrame[8]);
    const dThumbIndexEnd = this.dist(endFrame[4], endFrame[8]);

    if (dThumbIndexStart > 0.15 && dThumbIndexEnd < 0.05) {
      return { word: 'NO', confidence: 0.91 };
    }

    // 4. "THANK_YOU" - Hand moving down-forward
    if (stdY > 0.035 && wristYs[n-1] > wristYs[0] + 0.04) {
      const openCount = frames.filter(f => this.getFingerCurl(f, 8, 6, 5) < 0.3).length;
      if (openCount > n * 0.5) {
        return { word: 'THANK_YOU', confidence: 0.86 };
      }
    }

    // 5. "LOVE" - Static ILY shape
    if (currentStatic.char === 'Y') {
      const indexCurl = this.getFingerCurl(lastFrame, 8, 6, 5);
      if (indexCurl < 0.3) {
        return { word: 'LOVE', confidence: 0.93 };
      }
    }

    // 6. "FAMILY" - Circulating movement with F-shape
    const dThumbIndexCurrent = this.dist(lastFrame[4], lastFrame[8]);
    if (dThumbIndexCurrent < 0.07 && stdX > 0.025 && stdY > 0.025) {
      return { word: 'FAMILY', confidence: 0.82 };
    }

    return null;
  }
}

import {
  classifyStenosisSeverity,
  computeDiameterStenosis,
  formatCArmAngle,
  inferCoronaryTerritory,
  measureDistanceMm,
} from './qcaTools';
import type {
  AiLocalizedFinding,
  AiRunAnalysis,
  DecodedFrame,
  DicomRun,
  Point2D,
  QcaMeasurement,
  RulerMeasurement,
  ViewportState,
} from './types/dicom';

const MAX_CACHE_ENTRIES = 160;
const frameCanvasCache = new Map<string, HTMLCanvasElement>();

export function clearFrameRenderCache(): void {
  frameCanvasCache.clear();
}

function getCacheKey(
  runId: string,
  frameIdx: number,
  wc: number,
  ww: number,
  invert: boolean,
  dsa: boolean,
  shutter: boolean
): string {
  return `${runId}|${frameIdx}|${Math.round(wc)}|${Math.round(ww)}|${invert ? 1 : 0}|${dsa ? 1 : 0}|${shutter ? 1 : 0}`;
}

export function buildRenderedFrameCanvas(
  run: DicomRun,
  frame: DecodedFrame,
  frameIndex: number,
  wc: number,
  ww: number,
  invert: boolean,
  dsaEnabled: boolean,
  shutterEnabled: boolean
): HTMLCanvasElement {
  const effectiveDsa =
    dsaEnabled && run.dsaBackground !== null && frame.samplesPerPixel === 1;
  const effectiveShutter = shutterEnabled && Boolean(run.shutter);
  const key = getCacheKey(
    run.id,
    frameIndex,
    wc,
    ww,
    invert,
    effectiveDsa,
    effectiveShutter
  );

  const cached = frameCanvasCache.get(key);
  if (cached) {
    // Refresh LRU order
    frameCanvasCache.delete(key);
    frameCanvasCache.set(key, cached);
    return cached;
  }

  const canvas = document.createElement('canvas');
  canvas.width = frame.width;
  canvas.height = frame.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return canvas;

  const imgData = ctx.createImageData(frame.width, frame.height);
  const out = imgData.data;
  const shutter = effectiveShutter ? run.shutter : undefined;
  const safeWw = Math.max(1, ww);
  const low = wc - safeWw / 2;
  const scale = 255 / safeWw;

  if (frame.samplesPerPixel === 3) {
    const d = frame.data;
    for (let y = 0; y < frame.height; y++) {
      const inY = !shutter || (y >= shutter.upper && y <= shutter.lower);
      for (let x = 0; x < frame.width; x++) {
        const idx = y * frame.width + x;
        const p4 = idx * 4;
        if (!inY || (shutter && (x < shutter.left || x > shutter.right))) {
          out[p4] = 0;
          out[p4 + 1] = 0;
          out[p4 + 2] = 0;
          out[p4 + 3] = 255;
        } else {
          let r = d[idx * 3];
          let g = d[idx * 3 + 1];
          let b = d[idx * 3 + 2];
          if (invert) {
            r = 255 - r;
            g = 255 - g;
            b = 255 - b;
          }
          out[p4] = r;
          out[p4 + 1] = g;
          out[p4 + 2] = b;
          out[p4 + 3] = 255;
        }
      }
    }
  } else if (effectiveDsa && run.dsaBackground) {
    const d = frame.data;
    const bg = run.dsaBackground;
    const normFactor = run.bitsStored > 8 ? 255 / Math.max(safeWw, 255) : 1;
    for (let y = 0; y < frame.height; y++) {
      const inY = !shutter || (y >= shutter.upper && y <= shutter.lower);
      for (let x = 0; x < frame.width; x++) {
        const idx = y * frame.width + x;
        const p4 = idx * 4;
        if (!inY || (shutter && (x < shutter.left || x > shutter.right))) {
          out[p4] = 0;
          out[p4 + 1] = 0;
          out[p4 + 2] = 0;
          out[p4 + 3] = 255;
        } else {
          const diff = (bg[idx] - d[idx]) * normFactor * 2.5;
          const clamped = diff < 0 ? 0 : diff > 255 ? 255 : diff;
          let g = 255 - clamped;
          if (invert) g = 255 - g;
          out[p4] = g;
          out[p4 + 1] = g;
          out[p4 + 2] = g;
          out[p4 + 3] = 255;
        }
      }
    }
  } else {
    const d = frame.data;
    for (let y = 0; y < frame.height; y++) {
      const inY = !shutter || (y >= shutter.upper && y <= shutter.lower);
      for (let x = 0; x < frame.width; x++) {
        const idx = y * frame.width + x;
        const p4 = idx * 4;
        if (!inY || (shutter && (x < shutter.left || x > shutter.right))) {
          out[p4] = 0;
          out[p4 + 1] = 0;
          out[p4 + 2] = 0;
          out[p4 + 3] = 255;
        } else {
          let g = (d[idx] - low) * scale;
          if (g < 0) g = 0;
          else if (g > 255) g = 255;
          if (invert) g = 255 - g;
          out[p4] = g;
          out[p4 + 1] = g;
          out[p4 + 2] = g;
          out[p4 + 3] = 255;
        }
      }
    }
  }

  ctx.putImageData(imgData, 0, 0);

  if (frameCanvasCache.size >= MAX_CACHE_ENTRIES) {
    const oldestKey = frameCanvasCache.keys().next().value;
    if (oldestKey !== undefined) {
      frameCanvasCache.delete(oldestKey);
    }
  }
  frameCanvasCache.set(key, canvas);
  return canvas;
}

export interface ImageTransform {
  drawX: number;
  drawY: number;
  drawW: number;
  drawH: number;
  totalScale: number;
}

export function computeImageTransform(
  viewportW: number,
  viewportH: number,
  imgW: number,
  imgH: number,
  zoom: number,
  panX: number,
  panY: number
): ImageTransform {
  const baseScale = Math.min(viewportW / imgW, viewportH / imgH) * 0.96;
  const totalScale = baseScale * zoom;
  const drawW = imgW * totalScale;
  const drawH = imgH * totalScale;
  const drawX = (viewportW - drawW) / 2 + panX;
  const drawY = (viewportH - drawH) / 2 + panY;
  return { drawX, drawY, drawW, drawH, totalScale };
}

export function screenToImagePoint(
  screenX: number,
  screenY: number,
  transform: ImageTransform
): Point2D {
  return {
    x: (screenX - transform.drawX) / transform.totalScale,
    y: (screenY - transform.drawY) / transform.totalScale,
  };
}

export function imageToScreenPoint(
  pt: Point2D,
  transform: ImageTransform
): Point2D {
  return {
    x: transform.drawX + pt.x * transform.totalScale,
    y: transform.drawY + pt.y * transform.totalScale,
  };
}

function drawScrimmedLabel(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  textColor: string,
  borderColor?: string
): void {
  ctx.save();
  ctx.font = '600 11px "IBM Plex Mono", monospace';
  const metrics = ctx.measureText(text);
  const padX = 6;
  const boxW = metrics.width + padX * 2;
  const boxH = 20;

  let bx = x;
  let by = y - boxH / 2;
  if (bx + boxW > ctx.canvas.width / (window.devicePixelRatio || 1) - 10) {
    bx = x - boxW - 10;
  }

  ctx.fillStyle = 'rgba(7, 10, 15, 0.86)';
  ctx.fillRect(bx, by, boxW, boxH);
  if (borderColor) {
    ctx.strokeStyle = borderColor;
    ctx.lineWidth = 1;
    ctx.strokeRect(bx + 0.5, by + 0.5, boxW - 1, boxH - 1);
  }

  ctx.fillStyle = textColor;
  ctx.textBaseline = 'middle';
  ctx.fillText(text, bx + padX, by + boxH / 2 + 0.5);
  ctx.restore();
}

function drawLineWithTicks(
  ctx: CanvasRenderingContext2D,
  p1: Point2D,
  p2: Point2D,
  color: string,
  lineWidth = 2,
  dashed = false
): void {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  if (dashed) ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(p1.x, p1.y);
  ctx.lineTo(p2.x, p2.y);
  ctx.stroke();

  // Endpoint perpendicular ticks
  ctx.setLineDash([]);
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  const len = Math.hypot(dx, dy) || 1;
  const nx = (-dy / len) * 5;
  const ny = (dx / len) * 5;

  ctx.beginPath();
  ctx.moveTo(p1.x - nx, p1.y - ny);
  ctx.lineTo(p1.x + nx, p1.y + ny);
  ctx.moveTo(p2.x - nx, p2.y - ny);
  ctx.lineTo(p2.x + nx, p2.y + ny);
  ctx.stroke();

  ctx.fillStyle = color;
  for (const pt of [p1, p2]) {
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 2.5, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

export interface ActiveDraftOverlay {
  kind: 'ruler' | 'qca_rvd' | 'qca_mld';
  p1: Point2D;
  p2: Point2D;
  rvdP1?: Point2D;
  rvdP2?: Point2D;
  rvdMm?: number;
}

export function drawAnnotations(
  ctx: CanvasRenderingContext2D,
  run: DicomRun,
  transform: ImageTransform,
  rulers: RulerMeasurement[],
  qcaList: QcaMeasurement[],
  activeDraft: ActiveDraftOverlay | null
): void {
  // 1. Ruler measurements
  for (const r of rulers) {
    const sp1 = imageToScreenPoint(r.p1, transform);
    const sp2 = imageToScreenPoint(r.p2, transform);
    drawLineWithTicks(ctx, sp1, sp2, '#38bdf8', 1.8);
    const midX = (sp1.x + sp2.x) / 2 + 8;
    const midY = (sp1.y + sp2.y) / 2 - 8;
    const label = r.isCalibrated
      ? `${r.lengthMm.toFixed(2)} mm`
      : `${r.lengthMm.toFixed(1)} px (uncal)`;
    drawScrimmedLabel(ctx, label, midX, midY, '#e0f2fe', 'rgba(56, 189, 248, 0.6)');
  }

  // 2. Saved QCA blockage points
  for (const q of qcaList) {
    const rvd1 = imageToScreenPoint(q.rvdP1, transform);
    const rvd2 = imageToScreenPoint(q.rvdP2, transform);
    const mld1 = imageToScreenPoint(q.mldP1, transform);
    const mld2 = imageToScreenPoint(q.mldP2, transform);

    const { colorHex } = classifyStenosisSeverity(q.stenosisPct);

    // Reference Vessel Diameter line (cyan)
    drawLineWithTicks(ctx, rvd1, rvd2, '#22d3ee', 2);

    // Minimal Lumen Diameter line (severity-colored)
    drawLineWithTicks(ctx, mld1, mld2, colorHex, 2.4);

    // Double target ring around blockage midpoint
    const cx = (mld1.x + mld2.x) / 2;
    const cy = (mld1.y + mld2.y) / 2;

    ctx.save();
    ctx.strokeStyle = colorHex;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(cx, cy, 13, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.78)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.arc(cx, cy, 18, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    const pctStr = Math.round(q.stenosisPct);
    const unit = q.isCalibrated ? 'mm' : 'px';
    const evalTag =
      q.stenosisPct >= 70
        ? 'Stent Eval'
        : q.stenosisPct >= 50
          ? 'FFR Review'
          : 'Mild';
    const callout = `${q.vessel}: ${pctStr}% BLOCKAGE | ${q.rvdMm.toFixed(2)} -> ${q.mldMm.toFixed(2)} ${unit} | ${evalTag}`;
    drawScrimmedLabel(ctx, callout, cx + 22, cy - 12, '#f8fafc', colorHex);
  }

  // 3. Active interactive draft
  if (activeDraft) {
    if (activeDraft.kind === 'ruler') {
      const sp1 = imageToScreenPoint(activeDraft.p1, transform);
      const sp2 = imageToScreenPoint(activeDraft.p2, transform);
      const { distanceMm, isCalibrated } = measureDistanceMm(
        activeDraft.p1,
        activeDraft.p2,
        run.imagerPixelSpacing
      );
      drawLineWithTicks(ctx, sp1, sp2, '#38bdf8', 2, true);
      const label = isCalibrated
        ? `${distanceMm.toFixed(2)} mm`
        : `${distanceMm.toFixed(1)} px`;
      drawScrimmedLabel(ctx, label, sp2.x + 10, sp2.y - 10, '#7dd3fc', '#38bdf8');
    } else if (activeDraft.kind === 'qca_rvd') {
      const sp1 = imageToScreenPoint(activeDraft.p1, transform);
      const sp2 = imageToScreenPoint(activeDraft.p2, transform);
      const { distanceMm, isCalibrated } = measureDistanceMm(
        activeDraft.p1,
        activeDraft.p2,
        run.imagerPixelSpacing
      );
      drawLineWithTicks(ctx, sp1, sp2, '#22d3ee', 2.2);
      const label = `RVD: ${distanceMm.toFixed(2)} ${isCalibrated ? 'mm' : 'px'}`;
      drawScrimmedLabel(ctx, label, sp2.x + 10, sp2.y - 10, '#22d3ee', '#22d3ee');
    } else if (activeDraft.kind === 'qca_mld' && activeDraft.rvdP1 && activeDraft.rvdP2) {
      const r1 = imageToScreenPoint(activeDraft.rvdP1, transform);
      const r2 = imageToScreenPoint(activeDraft.rvdP2, transform);
      drawLineWithTicks(ctx, r1, r2, '#22d3ee', 2);

      const m1 = imageToScreenPoint(activeDraft.p1, transform);
      const m2 = imageToScreenPoint(activeDraft.p2, transform);
      const { distanceMm: mldMm, isCalibrated } = measureDistanceMm(
        activeDraft.p1,
        activeDraft.p2,
        run.imagerPixelSpacing
      );
      const rvdMm = activeDraft.rvdMm ?? mldMm;
      const pct = computeDiameterStenosis(rvdMm, mldMm);
      const { colorHex } = classifyStenosisSeverity(pct);

      drawLineWithTicks(ctx, m1, m2, colorHex, 2.4);
      const label = `MLD: ${mldMm.toFixed(2)} ${isCalibrated ? 'mm' : 'px'} | Stenosis: ${Math.round(pct)}%`;
      drawScrimmedLabel(ctx, label, m2.x + 10, m2.y - 10, '#ffffff', colorHex);
    }
  }
}

export function drawHospitalHud(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  run: DicomRun,
  frameIndex: number,
  viewport: ViewportState,
  imageTransform: ImageTransform
): void {
  const pad = 14;
  const lineH = 16;

  ctx.save();
  ctx.shadowColor = 'rgba(0, 0, 0, 0.95)';
  ctx.shadowBlur = 4;
  ctx.shadowOffsetX = 1;
  ctx.shadowOffsetY = 1;

  const drawText = (
    text: string,
    x: number,
    y: number,
    color = '#e2e8f0',
    align: CanvasTextAlign = 'left',
    font = '500 11.5px "IBM Plex Sans", sans-serif'
  ) => {
    ctx.font = font;
    ctx.fillStyle = color;
    ctx.textAlign = align;
    ctx.textBaseline = 'top';
    ctx.fillText(text, x, y);
  };

  // --- TOP LEFT ---
  const territory = inferCoronaryTerritory(run);
  drawText(
    run.patientName,
    pad,
    pad,
    '#f8fafc',
    'left',
    '600 13px "IBM Plex Sans", sans-serif'
  );
  drawText(
    `ID: ${run.patientId}   Sex: ${run.patientSex}`,
    pad,
    pad + lineH + 2,
    '#cbd5e1',
    'left',
    '500 11.5px "IBM Plex Mono", monospace'
  );
  drawText(
    `Study: ${run.studyDescription}`,
    pad,
    pad + lineH * 2 + 2,
    '#94a3b8'
  );
  drawText(
    `Run #${run.seriesNumber} · ${run.seriesDescription}`,
    pad,
    pad + lineH * 3 + 2,
    run.isStentBoost ? '#fbbf24' : '#e2e8f0',
    'left',
    '600 11.5px "IBM Plex Sans", sans-serif'
  );
  drawText(
    territory,
    pad,
    pad + lineH * 4 + 4,
    run.isStentBoost ? '#fcd34d' : '#22d3ee',
    'left',
    '600 11.5px "IBM Plex Sans", sans-serif'
  );

  // --- TOP RIGHT ---
  const rightX = width - pad;
  drawText(
    `${run.institutionName} · ${run.departmentName}`,
    rightX,
    pad,
    '#e2e8f0',
    'right',
    '600 11.5px "IBM Plex Sans", sans-serif'
  );
  const equipParts = [
    run.manufacturer,
    run.manufacturerModelName,
    run.fovLabel ? `FOV ${run.fovLabel}` : '',
  ]
    .filter(Boolean)
    .join(' · ');
  drawText(
    equipParts || `${run.modality} Angiography System`,
    rightX,
    pad + lineH + 1,
    '#94a3b8',
    'right'
  );
  drawText(
    `Physician: ${run.performingPhysician}`,
    rightX,
    pad + lineH * 2 + 1,
    '#cbd5e1',
    'right'
  );
  drawText(
    `${run.acquisitionDate}${run.acquisitionTime ? `  ${run.acquisitionTime}` : ''}`,
    rightX,
    pad + lineH * 3 + 1,
    '#94a3b8',
    'right',
    '500 11.5px "IBM Plex Mono", monospace'
  );

  // --- BOTTOM LEFT ---
  const cArmText = formatCArmAngle(run.primaryAngle, run.secondaryAngle);
  const blBaseY = height - pad - lineH * 2 - 4;
  drawText(
    `C-ARM: ${cArmText}`,
    pad,
    blBaseY,
    '#38bdf8',
    'left',
    '600 12.5px "IBM Plex Mono", monospace'
  );
  drawText(
    `Img: ${frameIndex + 1} / ${run.numFrames}`,
    pad,
    blBaseY + lineH + 2,
    '#f8fafc',
    'left',
    '600 12px "IBM Plex Mono", monospace'
  );
  drawText(
    `Cine: ${run.fps} fps  (${run.columns}×${run.rows})`,
    pad,
    blBaseY + lineH * 2 + 2,
    '#94a3b8',
    'left',
    '500 11px "IBM Plex Mono", monospace'
  );

  // --- BOTTOM RIGHT ---
  const brBaseY = height - pad - lineH * 2 - 4;
  const exposureParts: string[] = [];
  if (run.kvp !== null) exposureParts.push(`${run.kvp} kVp`);
  if (run.tubeCurrentMa !== null) exposureParts.push(`${run.tubeCurrentMa} mA`);
  if (run.exposureMs !== null) exposureParts.push(`${run.exposureMs} ms`);
  const exposureStr = exposureParts.length > 0 ? exposureParts.join(' · ') : run.modality;

  drawText(
    exposureStr,
    rightX,
    brBaseY,
    '#cbd5e1',
    'right',
    '500 11.5px "IBM Plex Mono", monospace'
  );
  drawText(
    `WL ${Math.round(viewport.windowCenter)} / WW ${Math.round(viewport.windowWidth)}   Zoom ${viewport.zoom.toFixed(2)}×`,
    rightX,
    brBaseY + lineH + 2,
    '#e2e8f0',
    'right',
    '500 11.5px "IBM Plex Mono", monospace'
  );
  const calStr = run.imagerPixelSpacing
    ? `Cal: ${run.imagerPixelSpacing[0].toFixed(3)} mm/px`
    : 'Uncalibrated (px)';
  drawText(
    calStr,
    rightX,
    brBaseY + lineH * 2 + 2,
    run.imagerPixelSpacing ? '#34d399' : '#fbbf24',
    'right',
    '500 11px "IBM Plex Mono", monospace'
  );

  // --- RIGHT-EDGE CALIBRATED SCALE BAR (5 / 10 / 20 / 50 mm) ---
  if (run.imagerPixelSpacing && run.imagerPixelSpacing[0] > 0 && !run.isEcgWaveform) {
    const pxPerMm = imageTransform.totalScale / run.imagerPixelSpacing[0];
    const candidates = [50, 20, 10, 5];
    const maxAllowedPx = height * 0.42;
    let barMm = 10;
    for (const c of candidates) {
      if (c * pxPerMm <= maxAllowedPx && c * pxPerMm >= 32) {
        barMm = c;
        break;
      }
    }
    if (barMm * pxPerMm > maxAllowedPx) {
      barMm = 5;
    }

    const barPx = barMm * pxPerMm;
    const barX = width - 18;
    const barTop = (height - barPx) / 2;
    const barBottom = barTop + barPx;

    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(barX, barTop);
    ctx.lineTo(barX, barBottom);
    ctx.stroke();

    const numTicks = 5;
    for (let t = 0; t <= numTicks; t++) {
      const ty = barTop + (barPx * t) / numTicks;
      const tickLen = t === 0 || t === numTicks ? 8 : 4;
      ctx.beginPath();
      ctx.moveTo(barX - tickLen, ty);
      ctx.lineTo(barX, ty);
      ctx.stroke();
    }

    drawText(
      `${barMm} mm`,
      barX - 11,
      barTop + barPx / 2 - 6,
      '#38bdf8',
      'right',
      '600 10.5px "IBM Plex Mono", monospace'
    );
  }

  ctx.restore();
}

function getAiFindingColor(f: AiLocalizedFinding): string {
  const cat = f.category.toLowerCase();
  const st = f.status.toLowerCase();
  if (cat.includes('blockage') || st === 'abnormal') return '#f43f5e'; // rose-500
  if (cat.includes('stent') || st === 'stent') return '#f59e0b'; // amber-500
  if (cat.includes('suspicious') || st === 'suspicious') return '#fb923c'; // orange-400
  if (cat.includes('normal') || st === 'normal') return '#10b981'; // emerald-500
  if (cat.includes('calcification')) return '#a78bfa'; // violet-400
  return '#38bdf8'; // sky-400
}

export function drawAiAnalysisOverlay(
  ctx: CanvasRenderingContext2D,
  imgW: number,
  imgH: number,
  transform: ImageTransform,
  analysis: AiRunAnalysis,
  selectedFindingId: string | null,
  showFlowVectors: boolean,
  currentFrameIndex?: number,
  timeMs: number = performance.now()
): void {
  const normToScreen = (nx: number, ny: number): Point2D =>
    imageToScreenPoint(
      {
        x: (nx / 1000) * imgW,
        y: (ny / 1000) * imgH,
      },
      transform
    );

  const isFrameScoped = analysis.mode === 'all_frames';
  const matchesFrame = (itemFrame?: number): boolean => {
    if (!isFrameScoped || currentFrameIndex === undefined || itemFrame === undefined) {
      return true;
    }
    return Math.abs(itemFrame - currentFrameIndex) <= 1;
  };

  // 1. Draw animated directional Blood Flow vectors
  if (showFlowVectors && analysis.bloodFlowAssessment.flowVectors.length > 0) {
    const visibleVectors = analysis.bloodFlowAssessment.flowVectors.filter((v) =>
      matchesFrame(v.frameIndex)
    );
    for (let vi = 0; vi < visibleVectors.length; vi++) {
      const vec = visibleVectors[vi];
      const p1 = normToScreen(vec.fromX, vec.fromY);
      const p2 = normToScreen(vec.toX, vec.toY);
      const color =
        vec.status === 'Blocked'
          ? '#f43f5e'
          : vec.status === 'Delayed'
            ? '#f59e0b'
            : '#22d3ee';

      ctx.save();
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 2;

      // Flowing animated dash offset along blood direction
      const dashSpeed =
        vec.status === 'Blocked' ? 0.01 : vec.status === 'Delayed' ? 0.022 : 0.045;
      ctx.setLineDash([7, 5]);
      ctx.lineDashOffset = -((timeMs * dashSpeed) % 12);
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.stroke();

      // Animated traveling blood-flow contrast bead
      ctx.setLineDash([]);
      const rawPhase = (timeMs * (vec.status === 'Delayed' ? 0.00045 : 0.00085) + vi * 0.27) % 1;
      const t = vec.status === 'Blocked' ? Math.min(0.62, rawPhase * 0.72) : rawPhase;
      const bx = p1.x + (p2.x - p1.x) * t;
      const by = p1.y + (p2.y - p1.y) * t;

      ctx.fillStyle = `${color}55`;
      ctx.beginPath();
      ctx.arc(bx, by, 6.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(bx, by, 2.7, 0, Math.PI * 2);
      ctx.fill();

      // Crisp arrowhead at vessel downstream end
      const angle = Math.atan2(p2.y - p1.y, p2.x - p1.x);
      const headLen = 9;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.moveTo(p2.x, p2.y);
      ctx.lineTo(
        p2.x - headLen * Math.cos(angle - Math.PI / 6),
        p2.y - headLen * Math.sin(angle - Math.PI / 6)
      );
      ctx.lineTo(
        p2.x - headLen * Math.cos(angle + Math.PI / 6),
        p2.y - headLen * Math.sin(angle + Math.PI / 6)
      );
      ctx.closePath();
      ctx.fill();
      ctx.restore();

      const midX = (p1.x + p2.x) / 2;
      const midY = (p1.y + p2.y) / 2;
      if (vec.label && visibleVectors.length <= 4) {
        drawScrimmedLabel(
          ctx,
          `FLOW (${vec.status}): ${vec.label}`,
          midX + 8,
          midY - 8,
          color,
          color
        );
      }
    }
  }

  // 2. Filter findings to active frame window (when in all_frames mode)
  const visibleFindings = analysis.findings.filter(
    (f) => selectedFindingId === f.id || matchesFrame(f.frameIndex)
  );
  const showAllTextCallouts = visibleFindings.length <= 4;

  // 3. Draw pinpoint precision reticles, tight stent boxes, motion graphics, & numbered pins (1, 2, 3...)
  for (let i = 0; i < visibleFindings.length; i++) {
    const f = visibleFindings[i];
    const color = getAiFindingColor(f);
    const isSelected = selectedFindingId === f.id;
    const pinNumber = f.indexNumber || i + 1;

    const normPx =
      f.point && typeof f.point.x === 'number'
        ? f.point.x
        : (f.box.xmin + f.box.xmax) / 2;
    const normPy =
      f.point && typeof f.point.y === 'number'
        ? f.point.y
        : (f.box.ymin + f.box.ymax) / 2;
    const pt = normToScreen(normPx, normPy);

    ctx.save();

    if (f.shape === 'box') {
      // Tight colored bounding square (for stents / localized calcifications)
      // Clamp oversized boxes so they stay tightly focused around the pinpoint
      const clampedXmin = Math.max(f.box.xmin, normPx - 65);
      const clampedXmax = Math.min(f.box.xmax, normPx + 65);
      const clampedYmin = Math.max(f.box.ymin, normPy - 65);
      const clampedYmax = Math.min(f.box.ymax, normPy + 65);
      const tlRaw = normToScreen(clampedXmin, clampedYmin);
      const brRaw = normToScreen(clampedXmax, clampedYmax);
      const w = Math.max(20, brRaw.x - tlRaw.x);
      const h = Math.max(20, brRaw.y - tlRaw.y);
      const bx = pt.x - w / 2;
      const by = pt.y - h / 2;

      const pulse = 0.75 + 0.25 * Math.sin(timeMs * 0.005 + pinNumber);
      ctx.strokeStyle = color;
      ctx.lineWidth = isSelected ? 2.4 : 1.6;
      ctx.fillStyle = isSelected ? `${color}28` : `${color}12`;
      ctx.fillRect(bx, by, w, h);
      ctx.strokeRect(bx, by, w, h);

      // Animated corner brackets
      const tick = Math.min(10, w * 0.28, h * 0.28) * (0.9 + 0.15 * pulse);
      ctx.lineWidth = isSelected ? 3.2 : 2.4;
      ctx.beginPath();
      ctx.moveTo(bx, by + tick);
      ctx.lineTo(bx, by);
      ctx.lineTo(bx + tick, by);
      ctx.moveTo(bx + w - tick, by);
      ctx.lineTo(bx + w, by);
      ctx.lineTo(bx + w, by + tick);
      ctx.moveTo(bx + w, by + h - tick);
      ctx.lineTo(bx + w, by + h);
      ctx.lineTo(bx + w - tick, by + h);
      ctx.moveTo(bx + tick, by + h);
      ctx.lineTo(bx, by + h);
      ctx.lineTo(bx, by + h - tick);
      ctx.stroke();
    }

    // Exact pinpoint core dot + micro-crosshair (NEVER large confusing circles)
    const rot = (timeMs * 0.0016 + pinNumber * 0.7) % (Math.PI * 2);
    const pulseOffset = Math.sin(timeMs * 0.0065 + pinNumber) * 1.4;
    const reticleR = (isSelected ? 15 : 10.5) + pulseOffset;

    if (isSelected) {
      // Subtle focused outer pulse ring only when clicked/selected
      const outerR = 20 + Math.sin(timeMs * 0.008) * 3;
      ctx.strokeStyle = `${color}88`;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, outerR, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Rotating 4-arc precision target reticle
    ctx.strokeStyle = color;
    ctx.lineWidth = isSelected ? 2.2 : 1.7;
    for (let q = 0; q < 4; q++) {
      const aStart = rot + q * (Math.PI / 2) + 0.22;
      const aEnd = rot + (q + 1) * (Math.PI / 2) - 0.22;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, reticleR, aStart, aEnd);
      ctx.stroke();
    }

    // 4 tiny precision crosshair ticks pointing inward to the exact spot
    ctx.strokeStyle = '#ffffffcc';
    ctx.lineWidth = 1.1;
    const tickIn = 4.5;
    const tickOut = reticleR - 1.5;
    if (tickOut > tickIn) {
      ctx.beginPath();
      ctx.moveTo(pt.x - tickOut, pt.y);
      ctx.lineTo(pt.x - tickIn, pt.y);
      ctx.moveTo(pt.x + tickIn, pt.y);
      ctx.lineTo(pt.x + tickOut, pt.y);
      ctx.moveTo(pt.x, pt.y - tickOut);
      ctx.lineTo(pt.x, pt.y - tickIn);
      ctx.moveTo(pt.x, pt.y + tickIn);
      ctx.lineTo(pt.x, pt.y + tickOut);
      ctx.stroke();
    }

    // Exact center pinpoint dot with dark contrast rim
    ctx.fillStyle = '#070a0f';
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 4.2, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 2.8, 0, Math.PI * 2);
    ctx.fill();

    // Leader line + Numbered Color-Coded Pin Badge (1, 2, 3...)
    const badgeX = pt.x + (isSelected ? 21 : 17);
    const badgeY = pt.y - (isSelected ? 21 : 17);
    const badgeR = isSelected ? 10.5 : 9;

    ctx.strokeStyle = color;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(pt.x + 7, pt.y - 7);
    ctx.lineTo(badgeX - 5, badgeY + 5);
    ctx.stroke();

    ctx.fillStyle = '#070a0f';
    ctx.beginPath();
    ctx.arc(badgeX, badgeY, badgeR + 1.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(badgeX, badgeY, badgeR, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#ffffff';
    ctx.font = `700 ${isSelected ? 11 : 10}px "IBM Plex Mono", monospace`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(String(pinNumber), badgeX, badgeY + 0.5);

    ctx.restore();

    if (isSelected || showAllTextCallouts) {
      const pctSuffix =
        f.estimatedSeverityPct > 0
          ? ` (~${Math.round(f.estimatedSeverityPct)}%)`
          : '';
      const labelText = `#${pinNumber} ${f.category.toUpperCase()}: ${f.label}${pctSuffix}`;
      drawScrimmedLabel(
        ctx,
        labelText,
        badgeX + badgeR + 6,
        badgeY,
        '#f8fafc',
        color
      );
    }
  }
}

export function renderViewportScene(
  canvas: HTMLCanvasElement,
  run: DicomRun | null,
  frame: DecodedFrame | null,
  frameIndex: number,
  viewport: ViewportState,
  rulers: RulerMeasurement[],
  qcaList: QcaMeasurement[],
  activeDraft: ActiveDraftOverlay | null,
  aiOverlay?: {
    analysis: AiRunAnalysis;
    selectedFindingId: string | null;
    showFlowVectors: boolean;
    timeMs?: number;
  } | null
): ImageTransform | null {
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.width / dpr;
  const cssH = canvas.height / dpr;

  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, cssW, cssH);

  if (!run || !frame) {
    ctx.restore();
    return null;
  }

  const frameCanvas = buildRenderedFrameCanvas(
    run,
    frame,
    frameIndex,
    viewport.windowCenter,
    viewport.windowWidth,
    viewport.invert,
    viewport.dsaEnabled,
    viewport.shutterEnabled
  );

  const transform = computeImageTransform(
    cssW,
    cssH,
    frame.width,
    frame.height,
    viewport.zoom,
    viewport.panX,
    viewport.panY
  );

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(
    frameCanvas,
    transform.drawX,
    transform.drawY,
    transform.drawW,
    transform.drawH
  );

  drawAnnotations(ctx, run, transform, rulers, qcaList, activeDraft);

  if (aiOverlay) {
    drawAiAnalysisOverlay(
      ctx,
      frame.width,
      frame.height,
      transform,
      aiOverlay.analysis,
      aiOverlay.selectedFindingId,
      aiOverlay.showFlowVectors,
      frameIndex,
      aiOverlay.timeMs ?? performance.now()
    );
  }

  if (viewport.hudVisible) {
    drawHospitalHud(ctx, cssW, cssH, run, frameIndex, viewport, transform);
  }

  ctx.restore();
  return transform;
}

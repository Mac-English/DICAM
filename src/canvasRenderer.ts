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
  ColorMapPreset,
  DecodedFrame,
  DicomRun,
  Point2D,
  QcaMeasurement,
  RulerMeasurement,
  ViewportState,
} from './types/dicom';

type RgbStop = [number, number, number, number]; // [pos 0..1, r, g, b]

function buildLutFromStops(stops: RgbStop[]): Uint8Array {
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = stops[0];
    let s1 = stops[stops.length - 1];
    for (let k = 0; k < stops.length - 1; k++) {
      if (t >= stops[k][0] && t <= stops[k + 1][0]) {
        s0 = stops[k];
        s1 = stops[k + 1];
        break;
      }
    }
    const span = Math.max(0.0001, s1[0] - s0[0]);
    const f = Math.max(0, Math.min(1, (t - s0[0]) / span));
    lut[i * 3] = Math.round(s0[1] + (s1[1] - s0[1]) * f);
    lut[i * 3 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * f);
    lut[i * 3 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * f);
  }
  return lut;
}

const COLOR_LUTS: Record<Exclude<ColorMapPreset, 'grayscale'>, Uint8Array> = {
  angiocrimson: buildLutFromStops([
    [0.0, 5, 10, 22],
    [0.28, 18, 42, 78],
    [0.52, 130, 32, 54],
    [0.75, 225, 78, 46],
    [0.9, 250, 180, 70],
    [1.0, 255, 248, 225],
  ]),
  thermal: buildLutFromStops([
    [0.0, 4, 4, 12],
    [0.25, 86, 16, 118],
    [0.5, 210, 42, 48],
    [0.75, 248, 148, 20],
    [0.92, 255, 232, 95],
    [1.0, 255, 255, 255],
  ]),
  vascular_cyan: buildLutFromStops([
    [0.0, 4, 10, 14],
    [0.3, 10, 58, 76],
    [0.58, 14, 138, 168],
    [0.82, 56, 218, 244],
    [1.0, 235, 252, 255],
  ]),
  gold_xray: buildLutFromStops([
    [0.0, 8, 6, 3],
    [0.35, 92, 54, 14],
    [0.68, 198, 134, 34],
    [0.88, 246, 204, 104],
    [1.0, 255, 248, 220],
  ]),
  rainbow_pet: buildLutFromStops([
    [0.0, 4, 4, 16],
    [0.22, 24, 62, 188],
    [0.45, 16, 182, 198],
    [0.66, 62, 208, 92],
    [0.84, 248, 198, 28],
    [1.0, 248, 52, 64],
  ]),
  organ_color: buildLutFromStops([
    [0.0, 10, 16, 42],
    [0.2, 45, 120, 175],
    [0.4, 165, 55, 142],
    [0.65, 245, 35, 55],
    [0.85, 255, 195, 45],
    [1.0, 255, 255, 255],
  ]),
};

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
  shutter: boolean,
  colorMap: ColorMapPreset
): string {
  return `${runId}|${frameIdx}|${Math.round(wc)}|${Math.round(ww)}|${invert ? 1 : 0}|${dsa ? 1 : 0}|${shutter ? 1 : 0}|${colorMap}`;
}

export function buildRenderedFrameCanvas(
  run: DicomRun,
  frame: DecodedFrame,
  frameIndex: number,
  wc: number,
  ww: number,
  invert: boolean,
  dsaEnabled: boolean,
  shutterEnabled: boolean,
  colorMap: ColorMapPreset = 'grayscale'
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
    effectiveShutter,
    colorMap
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
  const lut = colorMap !== 'grayscale' ? COLOR_LUTS[colorMap] : null;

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
          if (lut) {
            const lum = Math.max(
              0,
              Math.min(255, Math.round(0.299 * r + 0.587 * g + 0.114 * b))
            );
            const li = lum * 3;
            out[p4] = lut[li];
            out[p4 + 1] = lut[li + 1];
            out[p4 + 2] = lut[li + 2];
            out[p4 + 3] = 255;
          } else {
            out[p4] = r;
            out[p4 + 1] = g;
            out[p4 + 2] = b;
            out[p4 + 3] = 255;
          }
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
          if (lut) {
            const li = Math.round(g) * 3;
            out[p4] = lut[li];
            out[p4 + 1] = lut[li + 1];
            out[p4 + 2] = lut[li + 2];
            out[p4 + 3] = 255;
          } else {
            out[p4] = g;
            out[p4 + 1] = g;
            out[p4 + 2] = g;
            out[p4 + 3] = 255;
          }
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
          if (lut) {
            const li = Math.round(g) * 3;
            out[p4] = lut[li];
            out[p4 + 1] = lut[li + 1];
            out[p4 + 2] = lut[li + 2];
            out[p4 + 3] = 255;
          } else {
            out[p4] = g;
            out[p4 + 1] = g;
            out[p4 + 2] = g;
            out[p4 + 3] = 255;
          }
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

function evalQuadBezier(
  p0: Point2D,
  c: Point2D,
  p1: Point2D,
  t: number
): Point2D {
  const mt = 1 - t;
  return {
    x: mt * mt * p0.x + 2 * mt * t * c.x + t * t * p1.x,
    y: mt * mt * p0.y + 2 * mt * t * c.y + t * t * p1.y,
  };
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
  timeMs: number = performance.now(),
  showPinNumbers = false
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
    if (
      !isFrameScoped ||
      currentFrameIndex === undefined ||
      itemFrame === undefined
    ) {
      return true;
    }
    return Math.abs(itemFrame - currentFrameIndex) <= 1;
  };

  // 1. Word-free Luminous Curved Fluid / Blood Flow Streams
  if (showFlowVectors && analysis.bloodFlowAssessment.flowVectors.length > 0) {
    const visibleVectors = analysis.bloodFlowAssessment.flowVectors.filter((v) =>
      matchesFrame(v.frameIndex)
    );
    for (let vi = 0; vi < visibleVectors.length; vi++) {
      const vec = visibleVectors[vi];
      const p1 = normToScreen(vec.fromX, vec.fromY);
      const p2 = normToScreen(vec.toX, vec.toY);
      const ctrl = normToScreen(
        vec.ctrlX ?? (vec.fromX + vec.toX) / 2,
        vec.ctrlY ?? (vec.fromY + vec.toY) / 2
      );

      const isBlocked = vec.status === 'Blocked';
      const isDelayed = vec.status === 'Delayed';
      const color = isBlocked ? '#f43f5e' : isDelayed ? '#f59e0b' : '#22d3ee';
      const glowColor = isBlocked
        ? 'rgba(244, 63, 94, 0.24)'
        : isDelayed
          ? 'rgba(245, 158, 11, 0.24)'
          : 'rgba(34, 211, 238, 0.26)';

      ctx.save();

      // Soft luminous vessel fluid wash along the curved path
      ctx.strokeStyle = glowColor;
      ctx.lineWidth = 7;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.quadraticCurveTo(ctrl.x, ctrl.y, p2.x, p2.y);
      ctx.stroke();

      // Animated dashed stream core
      const dashSpeed = isBlocked ? 0.012 : isDelayed ? 0.026 : 0.055;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 6]);
      ctx.lineDashOffset = -((timeMs * dashSpeed) % 12);
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.quadraticCurveTo(ctrl.x, ctrl.y, p2.x, p2.y);
      ctx.stroke();
      ctx.setLineDash([]);

      // Multi-droplet contrast/fluid flow beads moving along curved vessel
      const numBeads = isBlocked ? 2 : 3;
      const beadSpeed = isBlocked ? 0.00042 : isDelayed ? 0.00052 : 0.00095;
      for (let b = 0; b < numBeads; b++) {
        const rawPhase = (timeMs * beadSpeed + vi * 0.23 + b / numBeads) % 1;
        const t = isBlocked ? Math.min(0.66, rawPhase * 0.72) : rawPhase;
        const beadPt = evalQuadBezier(p1, ctrl, p2, t);

        const grad = ctx.createRadialGradient(
          beadPt.x,
          beadPt.y,
          0.5,
          beadPt.x,
          beadPt.y,
          7.5
        );
        grad.addColorStop(0, '#ffffff');
        grad.addColorStop(0.4, color);
        grad.addColorStop(1, 'rgba(0,0,0,0)');
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(beadPt.x, beadPt.y, 7.5, 0, Math.PI * 2);
        ctx.fill();
      }

      if (isBlocked) {
        // Turbulent red obstruction flare where flow stalls
        const stallPt = evalQuadBezier(p1, ctrl, p2, 0.7);
        const stallPulse = 7 + Math.sin(timeMs * 0.008 + vi) * 2.2;
        const blockGrad = ctx.createRadialGradient(
          stallPt.x,
          stallPt.y,
          1,
          stallPt.x,
          stallPt.y,
          stallPulse + 5
        );
        blockGrad.addColorStop(0, 'rgba(244, 63, 94, 0.78)');
        blockGrad.addColorStop(0.55, 'rgba(244, 63, 94, 0.28)');
        blockGrad.addColorStop(1, 'rgba(244, 63, 94, 0)');
        ctx.fillStyle = blockGrad;
        ctx.beginPath();
        ctx.arc(stallPt.x, stallPt.y, stallPulse + 5, 0, Math.PI * 2);
        ctx.fill();
      } else {
        // Clean directional arrowhead tangent to curve end
        const tangentX = p2.x - ctrl.x;
        const tangentY = p2.y - ctrl.y;
        const angle =
          Math.hypot(tangentX, tangentY) > 1
            ? Math.atan2(tangentY, tangentX)
            : Math.atan2(p2.y - p1.y, p2.x - p1.x);
        const headLen = 8.5;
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
      }

      ctx.restore();
    }
  }

  // 2. Pure Visual Color Effects on Focal Findings (ZERO words on screen)
  const visibleFindings = analysis.findings.filter(
    (f) => selectedFindingId === f.id || matchesFrame(f.frameIndex)
  );

  for (let i = 0; i < visibleFindings.length; i++) {
    const f = visibleFindings[i];
    const color = getAiFindingColor(f);
    const isSelected = selectedFindingId === f.id;
    const pinNumber = f.indexNumber || i + 1;
    const cat = f.category.toLowerCase();
    const st = f.status.toLowerCase();
    const isBlockage = cat.includes('blockage') || st === 'abnormal';
    const isStent = cat.includes('stent') || st === 'stent';
    const isSuspicious = cat.includes('suspicious') || st === 'suspicious';
    const isNormal = cat.includes('normal') || st === 'normal';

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

    // Localized soft color aura/glow tightly hugging ONLY the exact spot
    const glowRadius = isSelected ? 26 : isBlockage ? 20 : isSuspicious ? 17 : 14;
    const aura = ctx.createRadialGradient(pt.x, pt.y, 1, pt.x, pt.y, glowRadius);
    aura.addColorStop(0, isSelected ? `${color}88` : `${color}66`);
    aura.addColorStop(0.5, `${color}28`);
    aura.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = aura;
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, glowRadius, 0, Math.PI * 2);
    ctx.fill();

    if (f.shape === 'box' || isStent) {
      // Tight golden/violet corner-bracket box (no text)
      const clampedXmin = Math.max(f.box.xmin, normPx - 60);
      const clampedXmax = Math.min(f.box.xmax, normPx + 60);
      const clampedYmin = Math.max(f.box.ymin, normPy - 60);
      const clampedYmax = Math.min(f.box.ymax, normPy + 60);
      const tlRaw = normToScreen(clampedXmin, clampedYmin);
      const brRaw = normToScreen(clampedXmax, clampedYmax);
      const w = Math.max(18, brRaw.x - tlRaw.x);
      const h = Math.max(18, brRaw.y - tlRaw.y);
      const bx = pt.x - w / 2;
      const by = pt.y - h / 2;

      const pulse = 0.75 + 0.25 * Math.sin(timeMs * 0.005 + pinNumber);
      ctx.strokeStyle = `${color}cc`;
      ctx.lineWidth = isSelected ? 2.2 : 1.4;
      ctx.fillStyle = isSelected ? `${color}28` : `${color}14`;
      ctx.fillRect(bx, by, w, h);
      ctx.strokeRect(bx, by, w, h);

      // Animated corner brackets
      const tick = Math.min(9, w * 0.28, h * 0.28) * (0.9 + 0.15 * pulse);
      ctx.strokeStyle = color;
      ctx.lineWidth = isSelected ? 3 : 2.2;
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

    if (isBlockage) {
      // Animated blockage ripple & tight stenosis pinch ring
      const ripplePhase = (timeMs * 0.0012 + pinNumber * 0.31) % 1;
      const rippleR = 6 + ripplePhase * 16;
      ctx.strokeStyle = `rgba(244, 63, 94, ${(1 - ripplePhase) * 0.75})`;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, rippleR, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Rotating focal reticle (compact & exact)
    const rot = (timeMs * 0.0018 + pinNumber * 0.7) % (Math.PI * 2);
    const pulseOffset = Math.sin(timeMs * 0.0065 + pinNumber) * 1.2;
    const reticleR = (isSelected ? 14 : isNormal ? 7.5 : 9.5) + pulseOffset;

    if (isSelected) {
      const outerR = 20 + Math.sin(timeMs * 0.008) * 2.5;
      ctx.strokeStyle = '#ffffffcc';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, outerR, 0, Math.PI * 2);
      ctx.stroke();
    }

    ctx.strokeStyle = color;
    ctx.lineWidth = isSelected ? 2.2 : 1.7;
    const segments = isNormal ? 2 : 4;
    for (let q = 0; q < segments; q++) {
      const span = (Math.PI * 2) / segments;
      const aStart = rot + q * span + 0.22;
      const aEnd = rot + (q + 1) * span - 0.22;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, reticleR, aStart, aEnd);
      ctx.stroke();
    }

    // Tiny precision center glow point
    ctx.fillStyle = '#070a0f';
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 3.8, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 2.6, 0, Math.PI * 2);
    ctx.fill();

    // Optional digit-only badge (hidden by default so screen stays pure color effects)
    if (showPinNumbers || isSelected) {
      const badgeX = pt.x + (isSelected ? 19 : 15);
      const badgeY = pt.y - (isSelected ? 19 : 15);
      const badgeR = isSelected ? 9.5 : 8;

      ctx.strokeStyle = color;
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.moveTo(pt.x + 5, pt.y - 5);
      ctx.lineTo(badgeX - 4, badgeY + 4);
      ctx.stroke();

      ctx.fillStyle = '#070a0f';
      ctx.beginPath();
      ctx.arc(badgeX, badgeY, badgeR + 1.2, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(badgeX, badgeY, badgeR, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#ffffff';
      ctx.font = `700 ${isSelected ? 10 : 9}px "IBM Plex Mono", monospace`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(pinNumber), badgeX, badgeY + 0.5);
    }

    ctx.restore();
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
    showPinNumbers?: boolean;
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
    viewport.shutterEnabled,
    viewport.colorMap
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
      aiOverlay.timeMs ?? performance.now(),
      aiOverlay.showPinNumbers ?? false
    );
  }

  if (viewport.hudVisible) {
    drawHospitalHud(ctx, cssW, cssH, run, frameIndex, viewport, transform);
  }

  if (viewport.futuristicHologram) {
    drawFuturisticHologramOverlay(ctx, cssW, cssH, transform, frameIndex, run);
  }

  ctx.restore();
  return transform;
}

function drawFuturisticHologramOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  transform: ImageTransform,
  frameIndex: number,
  run: DicomRun
) {
  ctx.save();
  ctx.fillStyle = 'rgba(0, 240, 255, 0.04)';
  for (let y = 0; y < height; y += 4) {
    ctx.fillRect(0, y, width, 1);
  }

  ctx.strokeStyle = '#00f0ff';
  ctx.lineWidth = 1.5;
  const bSz = 24;
  const margin = 16;

  ctx.beginPath();
  ctx.moveTo(margin, margin + bSz);
  ctx.lineTo(margin, margin);
  ctx.lineTo(margin + bSz, margin);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(width - margin - bSz, margin);
  ctx.lineTo(width - margin, margin);
  ctx.lineTo(width - margin, margin + bSz);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(margin, height - margin - bSz);
  ctx.lineTo(margin, height - margin);
  ctx.lineTo(margin + bSz, height - margin);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(width - margin - bSz, height - margin);
  ctx.lineTo(width - margin, height - margin);
  ctx.lineTo(width - margin, height - margin - bSz);
  ctx.stroke();

  const cx = transform.drawX + transform.drawW / 2;
  const cy = transform.drawY + transform.drawH / 2;
  ctx.strokeStyle = 'rgba(0, 240, 255, 0.4)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(cx, cy, 45, 0, Math.PI * 2);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(cx - 55, cy);
  ctx.lineTo(cx - 20, cy);
  ctx.moveTo(cx + 20, cy);
  ctx.lineTo(cx + 55, cy);
  ctx.moveTo(cx, cy - 55);
  ctx.lineTo(cx, cy - 20);
  ctx.moveTo(cx, cy + 20);
  ctx.lineTo(cx, cy + 55);
  ctx.stroke();

  ctx.font = '600 10.5px "IBM Plex Mono", monospace';
  ctx.fillStyle = '#00f0ff';
  ctx.textAlign = 'center';
  ctx.fillText(
    `AI HOLO-PACS // FRAME ${frameIndex + 1}/${run.numFrames} // VASCULAR AI ACTIVE`,
    width / 2,
    height - 36
  );
  ctx.restore();
}

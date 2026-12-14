import dicomParser from 'dicom-parser';
import { Decoder as JpegLosslessDecoder } from 'jpeg-lossless-decoder-js';
import type {
  DecodedFrame,
  DicomPatientInfo,
  DicomRun,
  PresentationState,
  RunCategory,
  ShutterRect,
} from './types/dicom';

const IGNORED_EXTENSIONS = new Set([
  '.dat',
  '.exe',
  '.inf',
  '.txt',
  '.xml',
  '.pdf',
  '.htm',
  '.html',
  '.dll',
  '.ini',
  '.bat',
  '.jpg',
  '.jpeg',
  '.png',
  '.bmp',
  '.gif',
  '.zip',
  '.db',
  '.ds_store',
  '.log',
  '.cfg',
  '.ico',
  '.cab',
]);

const IGNORED_FILENAMES = new Set([
  'dicomdir',
  'autorun.inf',
  'thumbs.db',
  '.ds_store',
  'readme.txt',
  'index.html',
]);

export function shouldIgnoreFile(file: File): boolean {
  const lowerName = file.name.toLowerCase();
  if (IGNORED_FILENAMES.has(lowerName)) return true;
  if (lowerName.startsWith('.')) return true;
  const dotIdx = lowerName.lastIndexOf('.');
  if (dotIdx >= 0) {
    const ext = lowerName.slice(dotIdx);
    if (IGNORED_EXTENSIONS.has(ext)) return true;
  }
  if (file.size < 132) return true;
  return false;
}

async function readEntryFiles(entry: FileSystemEntry, pathPrefix = ''): Promise<File[]> {
  if (entry.isFile) {
    const fileEntry = entry as FileSystemFileEntry;
    return new Promise((resolve) => {
      fileEntry.file(
        (file) => {
          if (pathPrefix && !('webkitRelativePath' in file && file.webkitRelativePath)) {
            try {
              Object.defineProperty(file, 'relativePathOverride', {
                value: `${pathPrefix}/${file.name}`,
                configurable: true,
              });
            } catch {
              // Ignore if non-configurable
            }
          }
          resolve([file]);
        },
        () => resolve([])
      );
    });
  }

  if (entry.isDirectory) {
    const dirEntry = entry as FileSystemDirectoryEntry;
    const reader = dirEntry.createReader();
    const allEntries: FileSystemEntry[] = [];
    const readBatch = (): Promise<FileSystemEntry[]> =>
      new Promise((resolve) => {
        reader.readEntries(
          (entries) => resolve(entries),
          () => resolve([])
        );
      });

    while (true) {
      const batch = await readBatch();
      if (batch.length === 0) break;
      allEntries.push(...batch);
    }

    const nested = await Promise.all(
      allEntries.map((child) =>
        readEntryFiles(child, pathPrefix ? `${pathPrefix}/${entry.name}` : entry.name)
      )
    );
    return nested.flat();
  }

  return [];
}

export async function collectFilesFromDrop(dataTransfer: DataTransfer): Promise<File[]> {
  const items = Array.from(dataTransfer.items || []);
  const entries = items
    .map((item) => item.webkitGetAsEntry?.())
    .filter((e): e is FileSystemEntry => Boolean(e));

  if (entries.length > 0) {
    const nested = await Promise.all(entries.map((entry) => readEntryFiles(entry)));
    return nested.flat();
  }

  return Array.from(dataTransfer.files || []);
}

function getFilePath(file: File): string {
  const override = (file as File & { relativePathOverride?: string }).relativePathOverride;
  return override || file.webkitRelativePath || file.name;
}

function cleanPersonName(raw: string | undefined): string {
  if (!raw) return 'Unknown Patient';
  const trimmed = raw.trim();
  if (!trimmed) return 'Unknown Patient';
  const parts = trimmed.split('^').map((s) => s.trim()).filter(Boolean);
  if (parts.length >= 2) {
    return `${parts[0].toUpperCase()}, ${parts.slice(1).join(' ')}`;
  }
  return parts[0] || trimmed;
}

function formatDicomDate(raw: string | undefined): string {
  if (!raw) return '—';
  const s = raw.trim();
  if (/^\d{8}$/.test(s)) {
    return `${s.slice(0, 4)}-${s.slice(4, 6)}-${s.slice(6, 8)}`;
  }
  return s;
}

function formatDicomTime(raw: string | undefined): string {
  if (!raw) return '';
  const s = raw.trim().split('.')[0];
  if (/^\d{6}$/.test(s)) {
    return `${s.slice(0, 2)}:${s.slice(2, 4)}:${s.slice(4, 6)}`;
  }
  if (/^\d{4}$/.test(s)) {
    return `${s.slice(0, 2)}:${s.slice(2, 4)}`;
  }
  return s;
}

function safeString(dataSet: dicomParser.DataSet, tag: string): string {
  try {
    return (dataSet.string(tag) || '').trim();
  } catch {
    return '';
  }
}

function safeNumber(dataSet: dicomParser.DataSet, tag: string): number | null {
  try {
    const el = dataSet.elements[tag];
    if (!el) return null;
    const strVal = dataSet.string(tag);
    if (strVal !== undefined && strVal.trim() !== '') {
      const first = strVal.split('\\')[0].trim();
      const parsed = Number(first);
      if (Number.isFinite(parsed)) return parsed;
    }
    const vr = el.vr;
    if (vr === 'US') return dataSet.uint16(tag) ?? null;
    if (vr === 'SS') return dataSet.int16(tag) ?? null;
    if (vr === 'UL') return dataSet.uint32(tag) ?? null;
    if (vr === 'SL') return dataSet.int32(tag) ?? null;
    if (vr === 'FL') return dataSet.float(tag) ?? null;
    if (vr === 'FD') return dataSet.double(tag) ?? null;
    return null;
  } catch {
    return null;
  }
}

function safeNumberPair(
  dataSet: dicomParser.DataSet,
  tag: string
): [number, number] | null {
  try {
    const raw = dataSet.string(tag);
    if (!raw) return null;
    const parts = raw
      .split('\\')
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n) && n > 0);
    if (parts.length >= 2) return [parts[0], parts[1]];
    if (parts.length === 1) return [parts[0], parts[0]];
    return null;
  } catch {
    return null;
  }
}

function extractShutter(dataSet: dicomParser.DataSet): ShutterRect | undefined {
  const left = safeNumber(dataSet, 'x00181602');
  const right = safeNumber(dataSet, 'x00181604');
  const upper = safeNumber(dataSet, 'x00181606');
  const lower = safeNumber(dataSet, 'x00181608');
  if (
    left !== null &&
    right !== null &&
    upper !== null &&
    lower !== null &&
    right > left &&
    lower > upper
  ) {
    return { left, right, upper, lower };
  }
  return undefined;
}

function parsePresentationState(dataSet: dicomParser.DataSet): PresentationState | null {
  const sopUid = safeString(dataSet, 'x00080018');
  const refUids: string[] = [];

  const refSeriesEl = dataSet.elements['x00081115'];
  if (refSeriesEl?.items) {
    for (const seriesItem of refSeriesEl.items) {
      const seriesDs = seriesItem.dataSet;
      if (!seriesDs) continue;
      const refImagesEl = seriesDs.elements['x00081140'];
      if (refImagesEl?.items) {
        for (const imgItem of refImagesEl.items) {
          const uid = imgItem.dataSet ? safeString(imgItem.dataSet, 'x00081155') : '';
          if (uid) refUids.push(uid);
        }
      }
    }
  }

  let wc = safeNumber(dataSet, 'x00281050') ?? undefined;
  let ww = safeNumber(dataSet, 'x00281051') ?? undefined;

  if (wc === undefined || ww === undefined) {
    const voiSeq = dataSet.elements['x00283110'];
    if (voiSeq?.items) {
      for (const item of voiSeq.items) {
        if (!item.dataSet) continue;
        wc = wc ?? (safeNumber(item.dataSet, 'x00281050') ?? undefined);
        ww = ww ?? (safeNumber(item.dataSet, 'x00281051') ?? undefined);
      }
    }
  }

  const shutter = extractShutter(dataSet);
  const presentationLabel = safeString(dataSet, 'x00700080') || undefined;

  if (refUids.length === 0 && wc === undefined && !shutter) {
    return null;
  }

  return {
    sopInstanceUid: sopUid,
    referencedSopInstanceUids: refUids,
    windowCenter: wc,
    windowWidth: ww,
    shutter,
    presentationLabel,
  };
}

function isProbablyDicomBytes(bytes: Uint8Array): boolean {
  if (bytes.length < 132) return false;
  // Standard Part 10 'DICM' preamble
  if (
    bytes[128] === 0x44 &&
    bytes[129] === 0x49 &&
    bytes[130] === 0x43 &&
    bytes[131] === 0x4d
  ) {
    return true;
  }
  // Implicit/raw DICOM without preamble: check group 0x0008 or 0x0002 at offset 0
  const g0 = bytes[0] | (bytes[1] << 8);
  return g0 === 0x0002 || g0 === 0x0008;
}

function classifyRun(
  modality: string,
  seriesDescription: string,
  protocolName: string,
  imageType: string,
  numFrames: number,
  fps: number,
  isEcgWaveform: boolean
): { category: RunCategory; isStentBoost: boolean } {
  if (isEcgWaveform || modality === 'ECG') {
    return { category: 'ECG', isStentBoost: false };
  }

  const combined = `${seriesDescription} ${protocolName} ${imageType}`.toLowerCase();
  const isStentBoost =
    combined.includes('stent') ||
    combined.includes('boost') ||
    combined.includes('clearstent') ||
    combined.includes('stentviz');

  if (isStentBoost) {
    return { category: 'STENT', isStentBoost: true };
  }

  if (
    combined.includes('fluoro') ||
    combined.includes('fl ') ||
    combined.includes('last image hold') ||
    combined.includes('lih') ||
    (modality === 'XA' && numFrames === 1 && fps < 5)
  ) {
    return { category: 'FLUORO', isStentBoost: false };
  }

  if (modality === 'XA' || modality === 'XRF' || numFrames > 1) {
    return { category: 'CINE', isStentBoost: false };
  }

  return { category: 'OTHER', isStentBoost: false };
}

function decodeRleFrame(
  compressed: Uint8Array,
  width: number,
  height: number,
  bitsAllocated: number,
  samplesPerPixel: number
): Uint8Array | Uint16Array {
  const view = new DataView(
    compressed.buffer,
    compressed.byteOffset,
    compressed.byteLength
  );
  const numSegments = view.getUint32(0, true);
  const offsets: number[] = [];
  for (let i = 0; i < numSegments && i < 15; i++) {
    offsets.push(view.getUint32(4 + i * 4, true));
  }

  const pixelCount = width * height;
  const decodeSegment = (segIdx: number): Uint8Array => {
    const start = offsets[segIdx];
    const end = segIdx + 1 < numSegments ? offsets[segIdx + 1] : compressed.length;
    const out = new Uint8Array(pixelCount);
    let inPos = start;
    let outPos = 0;
    while (inPos < end && outPos < pixelCount) {
      const n = (compressed[inPos++] << 24) >> 24; // signed int8
      if (n >= 0) {
        const count = n + 1;
        for (let k = 0; k < count && inPos < end && outPos < pixelCount; k++) {
          out[outPos++] = compressed[inPos++];
        }
      } else if (n >= -127) {
        const count = -n + 1;
        const val = compressed[inPos++];
        for (let k = 0; k < count && outPos < pixelCount; k++) {
          out[outPos++] = val;
        }
      }
      // n === -128 is no-op
    }
    return out;
  };

  if (bitsAllocated <= 8 && samplesPerPixel === 1) {
    return decodeSegment(0);
  }

  if (bitsAllocated > 8 && samplesPerPixel === 1 && numSegments >= 2) {
    const hi = decodeSegment(0);
    const lo = decodeSegment(1);
    const out16 = new Uint16Array(pixelCount);
    for (let i = 0; i < pixelCount; i++) {
      out16[i] = (hi[i] << 8) | lo[i];
    }
    return out16;
  }

  if (samplesPerPixel === 3 && numSegments >= 3) {
    const r = decodeSegment(0);
    const g = decodeSegment(1);
    const b = decodeSegment(2);
    const rgb = new Uint8Array(pixelCount * 3);
    for (let i = 0; i < pixelCount; i++) {
      rgb[i * 3] = r[i];
      rgb[i * 3 + 1] = g[i];
      rgb[i * 3 + 2] = b[i];
    }
    return rgb;
  }

  return decodeSegment(0);
}

async function decodeJpegBaseline(
  frameBytes: Uint8Array,
  expectedWidth: number,
  expectedHeight: number,
  samplesPerPixel: number
): Promise<Uint8Array> {
  const copy = new Uint8Array(frameBytes.byteLength);
  copy.set(frameBytes);
  const blob = new Blob([copy], { type: 'image/jpeg' });
  const bitmap = await createImageBitmap(blob);
  const w = bitmap.width || expectedWidth;
  const h = bitmap.height || expectedHeight;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    bitmap.close();
    throw new Error('Failed to acquire 2D context for JPEG baseline decode');
  }
  ctx.drawImage(bitmap, 0, 0);
  bitmap.close();

  const imgData = ctx.getImageData(0, 0, w, h).data;
  const pixelCount = w * h;
  if (samplesPerPixel === 1) {
    const gray = new Uint8Array(pixelCount);
    for (let i = 0; i < pixelCount; i++) {
      gray[i] = imgData[i * 4];
    }
    return gray;
  }
  const rgb = new Uint8Array(pixelCount * 3);
  for (let i = 0; i < pixelCount; i++) {
    rgb[i * 3] = imgData[i * 4];
    rgb[i * 3 + 1] = imgData[i * 4 + 1];
    rgb[i * 3 + 2] = imgData[i * 4 + 2];
  }
  return rgb;
}

function renderWaveformToRgbFrame(dataSet: dicomParser.DataSet): DecodedFrame | null {
  const wfSeq = dataSet.elements['x54000100'];
  if (!wfSeq?.items || wfSeq.items.length === 0) return null;

  const itemDs = wfSeq.items[0].dataSet;
  if (!itemDs) return null;

  const numChannels = itemDs.uint16('x003a0005') ?? 0;
  const numSamples = itemDs.uint32('x003a0010') ?? 0;
  const samplingFreq = safeNumber(itemDs, 'x003a001a') ?? 500;
  const bitsAllocated = itemDs.uint16('x54001004') ?? 16;
  const sampleInterpretation = safeString(itemDs, 'x54001006') || 'SS';
  const wfDataEl = itemDs.elements['x54001010'];

  if (!wfDataEl || numChannels <= 0 || numSamples <= 0) return null;

  // Read lead labels
  const leadNames: string[] = [];
  const chDefSeq = itemDs.elements['x003a0200'];
  if (chDefSeq?.items) {
    for (let c = 0; c < chDefSeq.items.length; c++) {
      const chDs = chDefSeq.items[c].dataSet;
      let label = `Lead ${c + 1}`;
      if (chDs) {
        const chSourceSeq = chDs.elements['x003a0208'];
        const meaning =
          chSourceSeq?.items?.[0]?.dataSet
            ? safeString(chSourceSeq.items[0].dataSet, 'x00080104')
            : '';
        if (meaning) {
          label = meaning.replace(/^Lead\s+/i, '');
        }
      }
      leadNames.push(label);
    }
  }

  const rawOffset = wfDataEl.dataOffset;
  const byteArr = itemDs.byteArray;
  const view = new DataView(byteArr.buffer, byteArr.byteOffset + rawOffset, wfDataEl.length);

  const channels: number[][] = Array.from({ length: numChannels }, () => []);
  const maxSamplesToRead = Math.min(numSamples, 5000);

  for (let s = 0; s < maxSamplesToRead; s++) {
    for (let c = 0; c < numChannels; c++) {
      const idx = s * numChannels + c;
      let val = 0;
      if (bitsAllocated === 16) {
        const byteIdx = idx * 2;
        if (byteIdx + 1 < wfDataEl.length) {
          val =
            sampleInterpretation === 'US'
              ? view.getUint16(byteIdx, true) - 32768
              : view.getInt16(byteIdx, true);
        }
      } else {
        if (idx < wfDataEl.length) {
          val =
            sampleInterpretation === 'SB'
              ? view.getInt8(idx)
              : view.getUint8(idx) - 128;
        }
      }
      channels[c].push(val);
    }
  }

  // Render onto a crisp 1200x860 clinical dark ECG grid canvas
  const width = 1200;
  const height = 860;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  ctx.fillStyle = '#040a09';
  ctx.fillRect(0, 0, width, height);

  // Minor grid (10px) and Major grid (50px)
  ctx.strokeStyle = '#08201b';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 0; x <= width; x += 10) {
    ctx.moveTo(x + 0.5, 0);
    ctx.lineTo(x + 0.5, height);
  }
  for (let y = 0; y <= height; y += 10) {
    ctx.moveTo(0, y + 0.5);
    ctx.lineTo(width, y + 0.5);
  }
  ctx.stroke();

  ctx.strokeStyle = '#0d362d';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 0; x <= width; x += 50) {
    ctx.moveTo(x + 0.5, 0);
    ctx.lineTo(x + 0.5, height);
  }
  for (let y = 0; y <= height; y += 50) {
    ctx.moveTo(0, y + 0.5);
    ctx.lineTo(width, y + 0.5);
  }
  ctx.stroke();

  // Header metadata on grid
  ctx.fillStyle = '#34d399';
  ctx.font = '600 14px "IBM Plex Mono", monospace';
  const durationSec = (maxSamplesToRead / samplingFreq).toFixed(1);
  ctx.fillText(
    `12-LEAD SURFACE ECG   |   ${samplingFreq} Hz   |   ${durationSec}s Window   |   25 mm/s   10 mm/mV`,
    24,
    30
  );

  // Arrange leads in 2 columns x 6 rows (or 1 column if <= 6 leads)
  const useTwoCols = numChannels > 6;
  const cols = useTwoCols ? 2 : 1;
  const rows = Math.ceil(numChannels / cols);
  const topMargin = 54;
  const bottomMargin = 24;
  const usableH = height - topMargin - bottomMargin;
  const cellH = usableH / rows;
  const colW = (width - 48) / cols;

  for (let c = 0; c < numChannels; c++) {
    const colIdx = useTwoCols ? Math.floor(c / rows) : 0;
    const rowIdx = useTwoCols ? c % rows : c;
    const originX = 24 + colIdx * colW;
    const midY = topMargin + rowIdx * cellH + cellH / 2;

    const samples = channels[c];
    let minV = Infinity;
    let maxV = -Infinity;
    for (let i = 0; i < samples.length; i++) {
      if (samples[i] < minV) minV = samples[i];
      if (samples[i] > maxV) maxV = samples[i];
    }
    const span = Math.max(maxV - minV, 1);
    const ampScale = (cellH * 0.72) / span;
    const meanV = (maxV + minV) / 2;

    // Lead label
    ctx.fillStyle = '#a7f3d0';
    ctx.font = '600 13px "IBM Plex Mono", monospace';
    ctx.fillText(leadNames[c] || `CH ${c + 1}`, originX + 6, midY - cellH * 0.25);

    // Trace
    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    const plotW = colW - 20;
    for (let i = 0; i < samples.length; i++) {
      const px = originX + 10 + (i / Math.max(samples.length - 1, 1)) * plotW;
      const py = midY - (samples[i] - meanV) * ampScale;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }

  const rgba = ctx.getImageData(0, 0, width, height).data;
  const rgb = new Uint8Array(width * height * 3);
  for (let i = 0; i < width * height; i++) {
    rgb[i * 3] = rgba[i * 4];
    rgb[i * 3 + 1] = rgba[i * 4 + 1];
    rgb[i * 3 + 2] = rgba[i * 4 + 2];
  }

  return {
    width,
    height,
    samplesPerPixel: 3,
    data: rgb,
    minPixel: 0,
    maxPixel: 255,
  };
}

function computePercentileWindow(frame: DecodedFrame): { wc: number; ww: number } {
  if (frame.samplesPerPixel === 3) {
    return { wc: 127, ww: 255 };
  }
  const data = frame.data;
  const total = data.length;
  const step = Math.max(1, Math.floor(total / 12000));
  const samples: number[] = [];
  for (let i = 0; i < total; i += step) {
    samples.push(data[i]);
  }
  samples.sort((a, b) => a - b);
  const p2 = samples[Math.floor(samples.length * 0.02)] ?? frame.minPixel;
  const p98 = samples[Math.floor(samples.length * 0.98)] ?? frame.maxPixel;
  const ww = Math.max(p98 - p2, 16);
  const wc = p2 + ww / 2;
  return { wc: Math.round(wc), ww: Math.round(ww) };
}

function applyRescaleAndMonochrome1(
  raw: Uint8Array | Uint16Array | Int16Array,
  slope: number,
  intercept: number,
  isMonochrome1: boolean,
  bitsStored: number
): { data: Uint8Array | Uint16Array | Int16Array; minPixel: number; maxPixel: number } {
  const maxPossible = (1 << Math.min(bitsStored, 16)) - 1;
  const needsTransform = slope !== 1 || intercept !== 0 || isMonochrome1;

  if (!needsTransform) {
    let minP = Infinity;
    let maxP = -Infinity;
    for (let i = 0; i < raw.length; i++) {
      const v = raw[i];
      if (v < minP) minP = v;
      if (v > maxP) maxP = v;
    }
    return { data: raw, minPixel: minP, maxPixel: maxP };
  }

  const useSigned = intercept < 0 || raw instanceof Int16Array;
  const out = useSigned
    ? new Int16Array(raw.length)
    : maxPossible > 255
      ? new Uint16Array(raw.length)
      : new Uint8Array(raw.length);

  let minP = Infinity;
  let maxP = -Infinity;
  for (let i = 0; i < raw.length; i++) {
    let v = raw[i];
    if (isMonochrome1) {
      v = maxPossible - v;
    }
    const rescaled = Math.round(v * slope + intercept);
    out[i] = rescaled;
    if (rescaled < minP) minP = rescaled;
    if (rescaled > maxP) maxP = rescaled;
  }
  return { data: out, minPixel: minP, maxPixel: maxP };
}

function ybrToRgb(ybr: Uint8Array, width: number, height: number): Uint8Array {
  const count = width * height;
  const rgb = new Uint8Array(count * 3);
  for (let i = 0; i < count; i++) {
    const y = ybr[i * 3];
    const cb = ybr[i * 3 + 1] - 128;
    const cr = ybr[i * 3 + 2] - 128;
    rgb[i * 3] = Math.max(0, Math.min(255, Math.round(y + 1.402 * cr)));
    rgb[i * 3 + 1] = Math.max(0, Math.min(255, Math.round(y - 0.344136 * cb - 0.714136 * cr)));
    rgb[i * 3 + 2] = Math.max(0, Math.min(255, Math.round(y + 1.772 * cb)));
  }
  return rgb;
}

export async function decodeRunFrame(
  run: DicomRun,
  frameIndex: number,
  cachedDataSet?: dicomParser.DataSet
): Promise<DecodedFrame | null> {
  if (frameIndex < 0 || frameIndex >= run.numFrames) return null;
  if (run.decodedFrames[frameIndex]) return run.decodedFrames[frameIndex];

  let dataSet = cachedDataSet;
  if (!dataSet) {
    if (!run.file) return null;
    const buffer = await run.file.arrayBuffer();
    const bytes = new Uint8Array(buffer);
    dataSet = dicomParser.parseDicom(bytes);
  }

  if (run.isEcgWaveform) {
    const wfFrame = renderWaveformToRgbFrame(dataSet);
    if (wfFrame) {
      run.decodedFrames[0] = wfFrame;
    }
    return wfFrame;
  }

  const pixelDataEl = dataSet.elements['x7fe00010'];
  if (!pixelDataEl) return null;

  const width = run.columns;
  const height = run.rows;
  const samples = run.samplesPerPixel || 1;
  const bitsAllocated = run.bitsAllocated || 8;
  const bitsStored = run.bitsStored || bitsAllocated;
  const isMono1 = run.photometricInterpretation === 'MONOCHROME1';
  const ts = run.transferSyntaxUid;
  const planarConfig = dataSet.uint16('x00280006') ?? 0;

  let rawPixels: Uint8Array | Uint16Array | Int16Array;

  if (pixelDataEl.encapsulatedPixelData) {
    const basicOffsetTable =
      pixelDataEl.basicOffsetTable && pixelDataEl.basicOffsetTable.length > 0
        ? pixelDataEl.basicOffsetTable
        : dicomParser.createJPEGBasicOffsetTable(dataSet, pixelDataEl);

    let frameBytes: Uint8Array;
    if (
      pixelDataEl.fragments &&
      pixelDataEl.fragments.length === run.numFrames &&
      basicOffsetTable.length === 0
    ) {
      frameBytes = dicomParser.readEncapsulatedPixelDataFromFragments(
        dataSet,
        pixelDataEl,
        frameIndex,
        1
      ) as Uint8Array;
    } else {
      frameBytes = dicomParser.readEncapsulatedImageFrame(
        dataSet,
        pixelDataEl,
        frameIndex,
        basicOffsetTable
      ) as Uint8Array;
    }

    if (
      ts === '1.2.840.10008.1.2.4.57' ||
      ts === '1.2.840.10008.1.2.4.70'
    ) {
      const decoder = new JpegLosslessDecoder();
      const copy = new Uint8Array(frameBytes.byteLength);
      copy.set(frameBytes);
      const decoded = decoder.decode(copy.buffer, 0, copy.byteLength);
      if (decoded instanceof Uint16Array) {
        rawPixels =
          run.pixelRepresentation === 1
            ? new Int16Array(decoded.buffer, decoded.byteOffset, decoded.length)
            : decoded;
      } else {
        rawPixels = new Uint8Array(decoded);
      }
    } else if (
      ts === '1.2.840.10008.1.2.4.50' ||
      ts === '1.2.840.10008.1.2.4.51'
    ) {
      rawPixels = await decodeJpegBaseline(frameBytes, width, height, samples);
    } else if (ts === '1.2.840.10008.1.2.5') {
      rawPixels = decodeRleFrame(frameBytes, width, height, bitsAllocated, samples);
    } else if (
      ts === '1.2.840.10008.1.2.4.90' ||
      ts === '1.2.840.10008.1.2.4.91'
    ) {
      // Attempt native ImageBitmap if platform supports JP2/J2K, otherwise report cleanly
      try {
        rawPixels = await decodeJpegBaseline(frameBytes, width, height, samples);
      } catch {
        throw new Error(
          `JPEG 2000 (${ts}) frame decoding is not natively supported by this browser codec.`
        );
      }
    } else {
      throw new Error(`Unsupported encapsulated Transfer Syntax: ${ts}`);
    }
  } else {
    // Uncompressed pixel data
    const framePixelCount = width * height * samples;
    const bytesPerSample = bitsAllocated <= 8 ? 1 : 2;
    const frameByteLength = framePixelCount * bytesPerSample;
    const byteOffset = pixelDataEl.dataOffset + frameIndex * frameByteLength;
    const byteArray = dataSet.byteArray;
    const bigEndian = ts === '1.2.840.10008.1.2.2';

    if (byteOffset + frameByteLength > byteArray.length) {
      throw new Error('DICOM pixel data truncated before expected frame end');
    }

    if (bytesPerSample === 1) {
      const slice = byteArray.subarray(byteOffset, byteOffset + frameByteLength);
      if (samples === 3 && planarConfig === 1) {
        const planeSize = width * height;
        const interleaved = new Uint8Array(framePixelCount);
        for (let i = 0; i < planeSize; i++) {
          interleaved[i * 3] = slice[i];
          interleaved[i * 3 + 1] = slice[planeSize + i];
          interleaved[i * 3 + 2] = slice[planeSize * 2 + i];
        }
        rawPixels = interleaved;
      } else {
        rawPixels = new Uint8Array(slice);
      }
    } else {
      const view = new DataView(
        byteArray.buffer,
        byteArray.byteOffset + byteOffset,
        frameByteLength
      );
      if (run.pixelRepresentation === 1) {
        const arr = new Int16Array(framePixelCount);
        for (let i = 0; i < framePixelCount; i++) {
          arr[i] = view.getInt16(i * 2, !bigEndian);
        }
        rawPixels = arr;
      } else {
        const arr = new Uint16Array(framePixelCount);
        const mask = bitsStored < 16 ? (1 << bitsStored) - 1 : 0xffff;
        for (let i = 0; i < framePixelCount; i++) {
          arr[i] = view.getUint16(i * 2, !bigEndian) & mask;
        }
        rawPixels = arr;
      }
    }
  }

  let finalData: Uint8Array | Uint16Array | Int16Array = rawPixels;
  let minPixel = 0;
  let maxPixel = 255;

  if (samples === 3) {
    if (
      run.photometricInterpretation.startsWith('YBR') &&
      rawPixels instanceof Uint8Array &&
      !pixelDataEl.encapsulatedPixelData
    ) {
      finalData = ybrToRgb(rawPixels, width, height);
    }
  } else {
    const rescaled = applyRescaleAndMonochrome1(
      rawPixels,
      run.rescaleSlope,
      run.rescaleIntercept,
      isMono1,
      bitsStored
    );
    finalData = rescaled.data;
    minPixel = rescaled.minPixel;
    maxPixel = rescaled.maxPixel;
  }

  const decoded: DecodedFrame = {
    width,
    height,
    samplesPerPixel: samples,
    data: finalData,
    minPixel,
    maxPixel,
  };

  run.decodedFrames[frameIndex] = decoded;
  return decoded;
}

function generateRunThumbnail(run: DicomRun, frame: DecodedFrame): string {
  const thumbSize = 160;
  const canvas = document.createElement('canvas');
  canvas.width = thumbSize;
  canvas.height = thumbSize;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';

  const srcCanvas = document.createElement('canvas');
  srcCanvas.width = frame.width;
  srcCanvas.height = frame.height;
  const srcCtx = srcCanvas.getContext('2d');
  if (!srcCtx) return '';

  const imgData = srcCtx.createImageData(frame.width, frame.height);
  const out = imgData.data;
  const wc = run.prWindowCenter ?? run.defaultWindowCenter;
  const ww = Math.max(1, run.prWindowWidth ?? run.defaultWindowWidth);
  const low = wc - ww / 2;
  const scale = 255 / ww;
  const shutter = run.shutter;

  if (frame.samplesPerPixel === 3) {
    const d = frame.data;
    for (let y = 0; y < frame.height; y++) {
      const inShutterY =
        !shutter || (y >= shutter.upper && y <= shutter.lower);
      for (let x = 0; x < frame.width; x++) {
        const idx = y * frame.width + x;
        const p4 = idx * 4;
        if (!inShutterY || (shutter && (x < shutter.left || x > shutter.right))) {
          out[p4] = 0;
          out[p4 + 1] = 0;
          out[p4 + 2] = 0;
          out[p4 + 3] = 255;
        } else {
          out[p4] = d[idx * 3];
          out[p4 + 1] = d[idx * 3 + 1];
          out[p4 + 2] = d[idx * 3 + 2];
          out[p4 + 3] = 255;
        }
      }
    }
  } else {
    const d = frame.data;
    for (let y = 0; y < frame.height; y++) {
      const inShutterY =
        !shutter || (y >= shutter.upper && y <= shutter.lower);
      for (let x = 0; x < frame.width; x++) {
        const idx = y * frame.width + x;
        const p4 = idx * 4;
        if (!inShutterY || (shutter && (x < shutter.left || x > shutter.right))) {
          out[p4] = 0;
          out[p4 + 1] = 0;
          out[p4 + 2] = 0;
          out[p4 + 3] = 255;
        } else {
          let g = (d[idx] - low) * scale;
          if (g < 0) g = 0;
          else if (g > 255) g = 255;
          out[p4] = g;
          out[p4 + 1] = g;
          out[p4 + 2] = g;
          out[p4 + 3] = 255;
        }
      }
    }
  }

  srcCtx.putImageData(imgData, 0, 0);
  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, thumbSize, thumbSize);

  const aspect = frame.width / frame.height;
  let drawW = thumbSize;
  let drawH = thumbSize;
  if (aspect > 1) {
    drawH = thumbSize / aspect;
  } else {
    drawW = thumbSize * aspect;
  }
  const dx = (thumbSize - drawW) / 2;
  const dy = (thumbSize - drawH) / 2;
  ctx.drawImage(srcCanvas, dx, dy, drawW, drawH);

  return canvas.toDataURL('image/jpeg', 0.78);
}

export async function parseDicomFiles(
  rawFiles: File[],
  onScanProgress?: (parsed: number, total: number) => void
): Promise<{
  runs: DicomRun[];
  patients: DicomPatientInfo[];
  ignoredCount: number;
}> {
  const candidateFiles = rawFiles.filter((f) => !shouldIgnoreFile(f));
  const ignoredCount = rawFiles.length - candidateFiles.length;

  const runs: DicomRun[] = [];
  const presentationStates: PresentationState[] = [];

  for (let i = 0; i < candidateFiles.length; i++) {
    const file = candidateFiles[i];
    onScanProgress?.(i + 1, candidateFiles.length);

    try {
      const headerSlice = new Uint8Array(await file.slice(0, 256).arrayBuffer());
      if (!isProbablyDicomBytes(headerSlice)) {
        continue;
      }

      const buffer = await file.arrayBuffer();
      const bytes = new Uint8Array(buffer);
      const dataSet = dicomParser.parseDicom(bytes);

      const modality = safeString(dataSet, 'x00080060') || 'OT';
      const sopClassUid = safeString(dataSet, 'x00080016');

      if (
        modality === 'PR' ||
        sopClassUid === '1.2.840.10008.5.1.4.1.1.11.1'
      ) {
        const pr = parsePresentationState(dataSet);
        if (pr) presentationStates.push(pr);
        continue;
      }

      const hasWaveform = Boolean(dataSet.elements['x54000100']);
      const hasPixels = Boolean(dataSet.elements['x7fe00010']);
      if (!hasPixels && !hasWaveform) {
        continue;
      }

      const patientName = cleanPersonName(safeString(dataSet, 'x00100010'));
      const patientId = safeString(dataSet, 'x00100020') || 'UNKNOWN_ID';
      const patientSex = safeString(dataSet, 'x00100040') || '—';
      const patientKey = `${patientId}::${patientName}`;

      const protocolName = safeString(dataSet, 'x00181030');
      const studyDescription =
        safeString(dataSet, 'x00081030') || protocolName || modality;
      const seriesDescription =
        safeString(dataSet, 'x0008103e') || protocolName || modality;
      const performingPhysician =
        cleanPersonName(
          safeString(dataSet, 'x00081050') ||
            safeString(dataSet, 'x00080090') ||
            safeString(dataSet, 'x00204000')
        ) || '—';

      const fovTag =
        safeString(dataSet, 'x00181149') || safeString(dataSet, 'x20031003');
      const fovLabel = fovTag ? `${fovTag.replace(/\\/g, '×')} mm` : '';

      const institutionName = safeString(dataSet, 'x00080080') || 'Cardiac Catheterization Lab';
      const departmentName = safeString(dataSet, 'x00081040') || 'Interventional Cardiology';
      const manufacturer = safeString(dataSet, 'x00080070');
      const manufacturerModelName = safeString(dataSet, 'x00081090');

      const studyDate = formatDicomDate(safeString(dataSet, 'x00080020'));
      const studyTime = formatDicomTime(safeString(dataSet, 'x00080030'));
      const acquisitionDate =
        formatDicomDate(safeString(dataSet, 'x00080022')) !== '—'
          ? formatDicomDate(safeString(dataSet, 'x00080022'))
          : studyDate;
      const acquisitionTime =
        formatDicomTime(safeString(dataSet, 'x00080032')) || studyTime;

      const seriesNumber = safeNumber(dataSet, 'x00200011') ?? runs.length + 1;
      const instanceNumber = safeNumber(dataSet, 'x00200013') ?? 1;

      const rows = hasWaveform ? 860 : dataSet.uint16('x00280010') ?? 512;
      const columns = hasWaveform ? 1200 : dataSet.uint16('x00280011') ?? 512;
      const numFrames = hasWaveform ? 1 : Math.max(1, safeNumber(dataSet, 'x00280008') ?? 1);

      const cineRate = safeNumber(dataSet, 'x00180040');
      const recRate = safeNumber(dataSet, 'x00082144');
      const frameTimeMs = safeNumber(dataSet, 'x00181063') ?? (cineRate ? 1000 / cineRate : 66.67);
      const imageType = safeString(dataSet, 'x00080008');

      let fps = 15;
      if (cineRate && cineRate > 0) fps = cineRate;
      else if (recRate && recRate > 0) fps = recRate;
      else if (frameTimeMs > 0 && numFrames > 1) fps = Math.round(1000 / frameTimeMs);
      else if (numFrames === 1) fps = 1;

      const bitsAllocated = dataSet.uint16('x00280100') ?? 8;
      const bitsStored = dataSet.uint16('x00280101') ?? bitsAllocated;
      const pixelRepresentation = dataSet.uint16('x00280103') ?? 0;
      const samplesPerPixel = hasWaveform ? 3 : dataSet.uint16('x00280002') ?? 1;
      const photometricInterpretation =
        safeString(dataSet, 'x00280004') || (samplesPerPixel === 3 ? 'RGB' : 'MONOCHROME2');
      const transferSyntaxUid =
        safeString(dataSet, 'x00020010') || '1.2.840.10008.1.2.1';

      const rescaleSlope = safeNumber(dataSet, 'x00281053') ?? 1;
      const rescaleIntercept = safeNumber(dataSet, 'x00281052') ?? 0;

      const wcTag = safeNumber(dataSet, 'x00281050');
      const wwTag = safeNumber(dataSet, 'x00281051');

      const imagerPixelSpacing =
        safeNumberPair(dataSet, 'x00181164') ||
        safeNumberPair(dataSet, 'x00280030') ||
        null;

      const primaryAngle = safeNumber(dataSet, 'x00181510');
      const secondaryAngle = safeNumber(dataSet, 'x00181511');
      const kvp = safeNumber(dataSet, 'x00180060');
      const tubeCurrentMa = safeNumber(dataSet, 'x00181151');
      const exposureMs =
        safeNumber(dataSet, 'x00181150') ?? safeNumber(dataSet, 'x00181152');

      const shutter = extractShutter(dataSet);
      const { category, isStentBoost } = classifyRun(
        modality,
        seriesDescription,
        protocolName,
        imageType,
        numFrames,
        fps,
        hasWaveform
      );

      if (isStentBoost && (!cineRate || fps < 25)) {
        fps = Math.max(fps, 30);
      }

      const sopInstanceUid = safeString(dataSet, 'x00080018') || `${file.name}-${i}`;
      const seriesInstanceUid =
        safeString(dataSet, 'x0020000e') || `series-${seriesNumber}-${i}`;
      const studyInstanceUid = safeString(dataSet, 'x0020000d') || `study-${patientId}`;

      const run: DicomRun = {
        id: `${sopInstanceUid}_${i}`,
        fileName: file.name,
        filePath: getFilePath(file),
        file,
        sopInstanceUid,
        seriesInstanceUid,
        studyInstanceUid,
        patientKey,
        patientName,
        patientId,
        patientSex,
        studyDate,
        studyTime,
        acquisitionDate,
        acquisitionTime,
        studyDescription,
        seriesDescription,
        protocolName,
        modality: hasWaveform ? 'ECG' : modality,
        seriesNumber,
        instanceNumber,
        institutionName,
        departmentName,
        manufacturer,
        manufacturerModelName,
        performingPhysician:
          performingPhysician === 'Unknown Patient' ? '—' : performingPhysician,
        fovLabel,
        rows,
        columns,
        numFrames,
        fps,
        frameTimeMs,
        bitsAllocated,
        bitsStored,
        pixelRepresentation,
        samplesPerPixel,
        photometricInterpretation,
        transferSyntaxUid,
        rescaleSlope,
        rescaleIntercept,
        defaultWindowCenter: wcTag ?? (bitsStored > 8 ? 1 << (bitsStored - 1) : 127),
        defaultWindowWidth: wwTag ?? (bitsStored > 8 ? 1 << bitsStored : 255),
        shutter,
        imagerPixelSpacing,
        isCalibrated: imagerPixelSpacing !== null,
        primaryAngle,
        secondaryAngle,
        kvp,
        tubeCurrentMa,
        exposureMs,
        category,
        isStentBoost,
        isEcgWaveform: hasWaveform,
        thumbnailDataUrl: null,
        decodedFrames: new Array(numFrames).fill(null),
        isPreloaded: false,
        dsaBackground: null,
        peakContrastFrame: null,
      };

      // Decode mid-frame immediately for crisp thumbnail & auto W/L calibration
      const midFrameIdx = Math.floor(numFrames / 2);
      try {
        const midFrame = await decodeRunFrame(run, midFrameIdx, dataSet);
        if (midFrame) {
          if (wcTag === null || wwTag === null || wwTag <= 1) {
            const auto = computePercentileWindow(midFrame);
            run.defaultWindowCenter = auto.wc;
            run.defaultWindowWidth = auto.ww;
          }
          run.thumbnailDataUrl = generateRunThumbnail(run, midFrame);
        }
      } catch (err) {
        run.decodeError = err instanceof Error ? err.message : 'Frame decode error';
      }

      if (numFrames === 1 && run.decodedFrames[0]) {
        run.isPreloaded = true;
      }

      runs.push(run);
    } catch {
      // Skip non-DICOM or unreadable binary gracefully
    }
  }

  // Merge PR (Presentation State) Window/Level and Shutter onto referenced runs
  if (presentationStates.length > 0) {
    const prBySop = new Map<string, PresentationState>();
    for (const pr of presentationStates) {
      for (const uid of pr.referencedSopInstanceUids) {
        prBySop.set(uid, pr);
      }
    }

    for (const run of runs) {
      const pr = prBySop.get(run.sopInstanceUid);
      if (pr) {
        if (pr.windowCenter !== undefined && pr.windowWidth !== undefined) {
          run.prWindowCenter = pr.windowCenter;
          run.prWindowWidth = pr.windowWidth;
        }
        if (pr.shutter && !run.shutter) {
          run.shutter = pr.shutter;
        }
      }
    }
  }

  // Sort runs chronologically / by SeriesNumber then InstanceNumber
  runs.sort((a, b) => {
    if (a.patientKey !== b.patientKey) {
      return a.patientName.localeCompare(b.patientName);
    }
    if (a.seriesNumber !== b.seriesNumber) {
      return a.seriesNumber - b.seriesNumber;
    }
    return a.instanceNumber - b.instanceNumber;
  });

  // Build unique patients list
  const patientMap = new Map<string, DicomPatientInfo>();
  for (const r of runs) {
    if (!patientMap.has(r.patientKey)) {
      patientMap.set(r.patientKey, {
        patientKey: r.patientKey,
        patientName: r.patientName,
        patientId: r.patientId,
        patientSex: r.patientSex,
        studyDate: r.studyDate,
        studyDescription: r.studyDescription,
        institutionName: r.institutionName,
        departmentName: r.departmentName,
      });
    }
  }

  return {
    runs,
    patients: Array.from(patientMap.values()),
    ignoredCount,
  };
}

export async function preloadAllFramesForRun(run: DicomRun): Promise<void> {
  if (run.isPreloaded || !run.file || run.isEcgWaveform) {
    run.isPreloaded = true;
    return;
  }

  try {
    const buffer = await run.file.arrayBuffer();
    const bytes = new Uint8Array(buffer);
    const dataSet = dicomParser.parseDicom(bytes);

    for (let f = 0; f < run.numFrames; f++) {
      if (!run.decodedFrames[f]) {
        await decodeRunFrame(run, f, dataSet);
      }
      // Yield occasionally to keep UI responsive during heavy multi-frame preload
      if (f % 10 === 9) {
        await new Promise((r) => setTimeout(r, 0));
      }
    }
    run.isPreloaded = true;
  } catch (err) {
    run.decodeError = err instanceof Error ? err.message : 'Preload failed';
  }
}

export async function ensureDsaBackground(run: DicomRun): Promise<Float32Array | null> {
  if (run.dsaBackground) return run.dsaBackground;
  if (run.numFrames < 2 || run.samplesPerPixel !== 1) return null;

  await preloadAllFramesForRun(run);
  const first = run.decodedFrames[0];
  if (!first) return null;

  const totalPixels = first.width * first.height;
  const maxSampled = Math.min(run.numFrames, 20);
  const step = Math.max(1, Math.floor(run.numFrames / maxSampled));
  const sampledFrames: DecodedFrame[] = [];

  for (let f = 0; f < run.numFrames; f += step) {
    const df = run.decodedFrames[f];
    if (df) sampledFrames.push(df);
  }
  if (sampledFrames.length < 2) return null;

  const bg = new Float32Array(totalPixels);
  const vals = new Float32Array(sampledFrames.length);
  const pctIdx = Math.min(
    sampledFrames.length - 1,
    Math.floor(sampledFrames.length * 0.85)
  );

  for (let p = 0; p < totalPixels; p++) {
    for (let k = 0; k < sampledFrames.length; k++) {
      vals[k] = sampledFrames[k].data[p];
    }
    vals.sort();
    bg[p] = vals[pctIdx];
  }

  run.dsaBackground = bg;
  return bg;
}

export async function findPeakContrastFrame(run: DicomRun): Promise<number> {
  if (run.peakContrastFrame !== null) return run.peakContrastFrame;
  if (run.numFrames <= 1) return 0;

  await preloadAllFramesForRun(run);
  let bestFrame = Math.floor(run.numFrames / 2);
  let lowestMean = Infinity;

  for (let f = 0; f < run.numFrames; f++) {
    const df = run.decodedFrames[f];
    if (!df || df.samplesPerPixel !== 1) continue;

    const x0 = Math.floor(df.width * 0.2);
    const x1 = Math.floor(df.width * 0.8);
    const y0 = Math.floor(df.height * 0.2);
    const y1 = Math.floor(df.height * 0.8);

    let sum = 0;
    let count = 0;
    for (let y = y0; y < y1; y += 3) {
      const rowOffset = y * df.width;
      for (let x = x0; x < x1; x += 3) {
        sum += df.data[rowOffset + x];
        count++;
      }
    }

    const mean = count > 0 ? sum / count : Infinity;
    if (mean < lowestMean) {
      lowestMean = mean;
      bestFrame = f;
    }
  }

  run.peakContrastFrame = bestFrame;
  return bestFrame;
}

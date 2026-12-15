import { GIFEncoder, applyPalette, quantize } from 'gifenc';
import { ArrayBufferTarget, Muxer } from 'mp4-muxer';
import {
  buildRenderedFrameCanvas,
  computeImageTransform,
  drawAiAnalysisOverlay,
  drawAnnotations,
  drawHospitalHud,
} from './canvasRenderer';
import { ensureDsaBackground, preloadAllFramesForRun } from './dicomLoader';
import {
  classifyStenosisSeverity,
  detectStentBoostRuns,
  formatCArmAngle,
  inferCoronaryTerritory,
} from './qcaTools';
import type {
  AiRunAnalysis,
  DicomRun,
  QcaMeasurement,
  RulerMeasurement,
  VideoExportOptions,
  ViewportState,
} from './types/dicom';

function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function saveFramePng(
  run: DicomRun,
  frameIndex: number,
  viewport: ViewportState,
  rulers: RulerMeasurement[],
  qcaList: QcaMeasurement[],
  aiOverlay?: {
    analysis: AiRunAnalysis;
    selectedFindingId: string | null;
    showFlowVectors: boolean;
  } | null
): Promise<void> {
  const frame = run.decodedFrames[frameIndex];
  if (!frame) return;

  const size = Math.max(1024, frame.width, frame.height);
  const offscreen = document.createElement('canvas');
  offscreen.width = size;
  offscreen.height = size;
  const ctx = offscreen.getContext('2d');
  if (!ctx) return;

  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, size, size);

  if (viewport.dsaEnabled && !run.dsaBackground) {
    await ensureDsaBackground(run);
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
    size,
    size,
    frame.width,
    frame.height,
    1.0,
    0,
    0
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

  drawAnnotations(ctx, run, transform, rulers, qcaList, null);
  if (aiOverlay) {
    drawAiAnalysisOverlay(
      ctx,
      frame.width,
      frame.height,
      transform,
      aiOverlay.analysis,
      aiOverlay.selectedFindingId,
      aiOverlay.showFlowVectors,
      frameIndex
    );
  }
  if (viewport.hudVisible) {
    drawHospitalHud(ctx, size, size, run, frameIndex, { ...viewport, zoom: 1.0 }, transform);
  }

  const blob = await new Promise<Blob | null>((resolve) =>
    offscreen.toBlob(resolve, 'image/png')
  );
  if (blob) {
    const safePatient = (run.patientName || 'patient').replace(/[^a-zA-Z0-9_-]+/g, '_');
    triggerDownload(
      blob,
      `${safePatient}_Run${run.seriesNumber}_Frame${frameIndex + 1}.png`
    );
  }
}

export async function exportRunGif(
  run: DicomRun,
  viewport: ViewportState,
  qcaList: QcaMeasurement[],
  onProgress: (pct: number, status: string) => void,
  signal: AbortSignal
): Promise<void> {
  onProgress(2, `Preloading ${run.numFrames} frames for GIF...`);
  await preloadAllFramesForRun(run);
  if (signal.aborted) throw new DOMException('Export cancelled', 'AbortError');

  if (viewport.dsaEnabled && !run.dsaBackground) {
    await ensureDsaBackground(run);
  }

  const size = 512;
  const offscreen = document.createElement('canvas');
  offscreen.width = size;
  offscreen.height = size;
  const ctx = offscreen.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Canvas context unavailable');

  const gif = GIFEncoder();
  const delayMs = Math.max(20, Math.round(1000 / Math.max(1, run.fps)));
  const runQca = qcaList.filter((q) => q.runId === run.id);

  for (let f = 0; f < run.numFrames; f++) {
    if (signal.aborted) throw new DOMException('Export cancelled', 'AbortError');
    const frame = run.decodedFrames[f];
    if (!frame) continue;

    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, size, size);

    const frameCanvas = buildRenderedFrameCanvas(
      run,
      frame,
      f,
      viewport.windowCenter,
      viewport.windowWidth,
      viewport.invert,
      viewport.dsaEnabled,
      viewport.shutterEnabled,
      viewport.colorMap
    );
    const transform = computeImageTransform(
      size,
      size,
      frame.width,
      frame.height,
      1.0,
      0,
      0
    );
    ctx.drawImage(
      frameCanvas,
      transform.drawX,
      transform.drawY,
      transform.drawW,
      transform.drawH
    );

    if (runQca.length > 0) {
      drawAnnotations(ctx, run, transform, [], runQca, null);
    }
    if (viewport.hudVisible) {
      drawHospitalHud(ctx, size, size, run, f, { ...viewport, zoom: 1.0 }, transform);
    }

    const rgba = ctx.getImageData(0, 0, size, size).data;
    const palette = quantize(rgba, 128);
    const indexed = applyPalette(rgba, palette);
    gif.writeFrame(indexed, size, size, {
      palette,
      delay: delayMs,
      repeat: 0,
      first: f === 0,
    });

    const pct = Math.round(((f + 1) / run.numFrames) * 95) + 3;
    onProgress(pct, `Encoding GIF frame ${f + 1} / ${run.numFrames}`);
    if (f % 4 === 0) {
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  gif.finish();
  const bytes = gif.bytes();
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const blob = new Blob([copy], { type: 'image/gif' });
  const safePatient = (run.patientName || 'patient').replace(/[^a-zA-Z0-9_-]+/g, '_');
  triggerDownload(blob, `${safePatient}_Run${run.seriesNumber}.gif`);
  onProgress(100, 'GIF ready');
}

function wrapTextLines(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxWidth: number
): string[] {
  const words = text.split(' ');
  const lines: string[] = [];
  let line = '';
  for (const w of words) {
    const test = line ? `${line} ${w}` : w;
    if (ctx.measureText(test).width > maxWidth && line) {
      lines.push(line);
      line = w;
    } else {
      line = test;
    }
  }
  if (line) lines.push(line);
  return lines;
}

function drawOpeningSummarySlate(
  ctx: CanvasRenderingContext2D,
  size: number,
  runs: DicomRun[],
  qcaFindings: QcaMeasurement[]
): void {
  const firstRun = runs[0];
  const stentRuns = detectStentBoostRuns(runs);
  const pad = Math.round(size * 0.065);

  ctx.fillStyle = '#090c11';
  ctx.fillRect(0, 0, size, size);

  // Top hairline bar
  ctx.fillStyle = '#06b6d4';
  ctx.fillRect(pad, pad, size - pad * 2, 2);

  let y = pad + 18;
  ctx.fillStyle = '#22d3ee';
  ctx.font = `600 ${Math.round(size * 0.022)}px "IBM Plex Mono", monospace`;
  ctx.textBaseline = 'top';
  ctx.fillText('CARDIAC ANGIOGRAPHY STUDY SUMMARY', pad, y);
  y += Math.round(size * 0.038);

  ctx.fillStyle = '#f8fafc';
  ctx.font = `700 ${Math.round(size * 0.036)}px "IBM Plex Sans", sans-serif`;
  ctx.fillText(firstRun?.patientName || 'Unknown Patient', pad, y);
  y += Math.round(size * 0.048);

  ctx.fillStyle = '#cbd5e1';
  ctx.font = `500 ${Math.round(size * 0.02)}px "IBM Plex Mono", monospace`;
  ctx.fillText(
    `ID: ${firstRun?.patientId || '—'}   Sex: ${firstRun?.patientSex || '—'}   Date: ${firstRun?.acquisitionDate || '—'}`,
    pad,
    y
  );
  y += Math.round(size * 0.034);

  ctx.fillStyle = '#94a3b8';
  ctx.font = `500 ${Math.round(size * 0.021)}px "IBM Plex Sans", sans-serif`;
  ctx.fillText(
    `Study: ${firstRun?.studyDescription || 'Coronary Angiography'}  (${runs.length} runs included)`,
    pad,
    y
  );
  y += Math.round(size * 0.048);

  // Detected StentBoost Runs
  ctx.fillStyle = '#fbbf24';
  ctx.font = `600 ${Math.round(size * 0.021)}px "IBM Plex Sans", sans-serif`;
  ctx.fillText(
    `Detected StentBoost / Stent Runs (${stentRuns.length})`,
    pad,
    y
  );
  y += Math.round(size * 0.032);

  ctx.font = `400 ${Math.round(size * 0.019)}px "IBM Plex Mono", monospace`;
  ctx.fillStyle = '#e2e8f0';
  if (stentRuns.length === 0) {
    ctx.fillStyle = '#64748b';
    ctx.fillText('• None automatically flagged in selected runs', pad + 10, y);
    y += Math.round(size * 0.028);
  } else {
    for (const sr of stentRuns.slice(0, 4)) {
      ctx.fillText(
        `• Run #${sr.seriesNumber} — ${sr.seriesDescription} (${formatCArmAngle(sr.primaryAngle, sr.secondaryAngle)}, ${sr.fps} fps)`,
        pad + 10,
        y
      );
      y += Math.round(size * 0.028);
    }
  }

  y += Math.round(size * 0.025);

  // QCA Blockage Findings
  ctx.fillStyle = '#38bdf8';
  ctx.font = `600 ${Math.round(size * 0.021)}px "IBM Plex Sans", sans-serif`;
  ctx.fillText(`QCA Stenosis & Stent Review Points (${qcaFindings.length})`, pad, y);
  y += Math.round(size * 0.032);

  ctx.font = `400 ${Math.round(size * 0.0185)}px "IBM Plex Mono", monospace`;
  if (qcaFindings.length === 0) {
    ctx.fillStyle = '#64748b';
    ctx.fillText('• No QCA stenosis measurements recorded', pad + 10, y);
    y += Math.round(size * 0.028);
  } else {
    for (const q of qcaFindings.slice(0, 6)) {
      const { colorHex } = classifyStenosisSeverity(q.stenosisPct);
      ctx.fillStyle = colorHex;
      const unit = q.isCalibrated ? 'mm' : 'px';
      const notePart = q.note ? ` — ${q.note}` : '';
      const line = `• Run #${q.seriesNumber} [${q.vessel}] ${Math.round(q.stenosisPct)}% (${q.severity}) | ${q.rvdMm.toFixed(2)}->${q.mldMm.toFixed(2)} ${unit}${notePart}`;
      const wrapped = wrapTextLines(ctx, line, size - pad * 2 - 16);
      for (const wl of wrapped) {
        ctx.fillText(wl, pad + 10, y);
        y += Math.round(size * 0.026);
      }
    }
  }

  // Disclaimer box at bottom
  const discY = size - pad - Math.round(size * 0.09);
  ctx.fillStyle = 'rgba(245, 158, 11, 0.1)';
  ctx.fillRect(pad, discY, size - pad * 2, Math.round(size * 0.08));
  ctx.strokeStyle = 'rgba(245, 158, 11, 0.45)';
  ctx.lineWidth = 1;
  ctx.strokeRect(pad + 0.5, discY + 0.5, size - pad * 2 - 1, Math.round(size * 0.08) - 1);

  ctx.fillStyle = '#fcd34d';
  ctx.font = `600 ${Math.round(size * 0.018)}px "IBM Plex Sans", sans-serif`;
  const discLines = wrapTextLines(
    ctx,
    'MEDICAL DISCLAIMER: Visual / QCA Review Aid Only — Confirm all stenosis % & stent decisions with a qualified Cardiologist.',
    size - pad * 2 - 24
  );
  let dy = discY + 12;
  for (const dl of discLines) {
    ctx.fillText(dl, pad + 12, dy);
    dy += Math.round(size * 0.024);
  }
}

function drawPerRunSlate(
  ctx: CanvasRenderingContext2D,
  size: number,
  run: DicomRun,
  runQca: QcaMeasurement[],
  runIdx: number,
  totalRuns: number
): void {
  const pad = Math.round(size * 0.08);
  ctx.fillStyle = '#070a0f';
  ctx.fillRect(0, 0, size, size);

  ctx.fillStyle = run.isStentBoost ? '#f59e0b' : '#06b6d4';
  ctx.fillRect(pad, Math.round(size * 0.28), 64, 3);

  let y = Math.round(size * 0.31);
  ctx.fillStyle = '#94a3b8';
  ctx.font = `600 ${Math.round(size * 0.022)}px "IBM Plex Mono", monospace`;
  ctx.textBaseline = 'top';
  ctx.fillText(
    `SERIES ${runIdx + 1} OF ${totalRuns}   ·   RUN #${run.seriesNumber}   ·   ${run.category}`,
    pad,
    y
  );
  y += Math.round(size * 0.045);

  ctx.fillStyle = '#f8fafc';
  ctx.font = `700 ${Math.round(size * 0.042)}px "IBM Plex Sans", sans-serif`;
  ctx.fillText(formatCArmAngle(run.primaryAngle, run.secondaryAngle), pad, y);
  y += Math.round(size * 0.058);

  ctx.fillStyle = run.isStentBoost ? '#fcd34d' : '#22d3ee';
  ctx.font = `600 ${Math.round(size * 0.026)}px "IBM Plex Sans", sans-serif`;
  const territoryLines = wrapTextLines(
    ctx,
    inferCoronaryTerritory(run),
    size - pad * 2
  );
  for (const tl of territoryLines) {
    ctx.fillText(tl, pad, y);
    y += Math.round(size * 0.036);
  }

  y += Math.round(size * 0.015);
  ctx.fillStyle = '#94a3b8';
  ctx.font = `400 ${Math.round(size * 0.021)}px "IBM Plex Mono", monospace`;
  ctx.fillText(
    `${run.seriesDescription}   ·   ${run.numFrames} frames @ ${run.fps} fps`,
    pad,
    y
  );
  y += Math.round(size * 0.045);

  if (runQca.length > 0) {
    ctx.fillStyle = '#e2e8f0';
    ctx.font = `600 ${Math.round(size * 0.02)}px "IBM Plex Sans", sans-serif`;
    ctx.fillText('Recorded QCA Blockage Findings:', pad, y);
    y += Math.round(size * 0.032);
    ctx.font = `500 ${Math.round(size * 0.02)}px "IBM Plex Mono", monospace`;
    for (const q of runQca.slice(0, 4)) {
      const { colorHex } = classifyStenosisSeverity(q.stenosisPct);
      ctx.fillStyle = colorHex;
      ctx.fillText(
        `• ${q.vessel}: ${Math.round(q.stenosisPct)}% (${q.severity}) — ${q.rvdMm.toFixed(2)} -> ${q.mldMm.toFixed(2)} ${q.isCalibrated ? 'mm' : 'px'}`,
        pad,
        y
      );
      y += Math.round(size * 0.03);
    }
  }
}

export async function exportStudyVideo(
  runsToExport: DicomRun[],
  activeRunId: string | null,
  activeViewport: ViewportState,
  qcaFindings: QcaMeasurement[],
  options: VideoExportOptions,
  onProgress: (pct: number, status: string) => void,
  signal: AbortSignal
): Promise<void> {
  if (runsToExport.length === 0) {
    throw new Error('No runs match the selected export scope.');
  }

  const size = options.resolution;
  const targetFps = 30;
  const frameDurationUs = Math.round(1_000_000 / targetFps);

  // Preload all needed runs + DSA backgrounds
  for (let i = 0; i < runsToExport.length; i++) {
    if (signal.aborted) throw new DOMException('Export cancelled', 'AbortError');
    const r = runsToExport[i];
    onProgress(
      Math.round((i / runsToExport.length) * 30),
      `Preloading Run #${r.seriesNumber} (${i + 1}/${runsToExport.length})...`
    );
    await preloadAllFramesForRun(r);
    if (options.applyDsa && r.numFrames > 1 && r.samplesPerPixel === 1 && !r.dsaBackground) {
      await ensureDsaBackground(r);
    }
  }

  const offscreen = document.createElement('canvas');
  offscreen.width = size;
  offscreen.height = size;
  const ctx = offscreen.getContext('2d');
  if (!ctx) throw new Error('Failed to create offscreen export canvas');

  // Count total output frames at 30 fps
  let totalOutFrames = 0;
  if (options.includeSlates) {
    totalOutFrames += 60; // 2.0s opening summary slate
  }
  for (const r of runsToExport) {
    if (options.includeSlates) totalOutFrames += 24; // 0.8s per-run slate
    if (r.numFrames === 1) {
      totalOutFrames += 30; // Hold stills / ECG for 1.0s
    } else {
      const repeat = Math.max(1, Math.round(targetFps / Math.max(1, r.fps)));
      totalOutFrames += r.numFrames * repeat;
    }
  }

  // Try WebCodecs MP4 first
  let useWebCodecs = typeof VideoEncoder !== 'undefined' && typeof VideoFrame !== 'undefined';
  let chosenCodec = 'avc1.4d002a';
  if (useWebCodecs) {
    try {
      const candidates = ['avc1.4d002a', 'avc1.42001f', 'avc1.640028'];
      let supported = false;
      for (const codec of candidates) {
        const res = await VideoEncoder.isConfigSupported({
          codec,
          width: size,
          height: size,
          bitrate: size >= 1024 ? 6_000_000 : 3_800_000,
          framerate: targetFps,
        });
        if (res.supported) {
          chosenCodec = codec;
          supported = true;
          break;
        }
      }
      if (!supported) useWebCodecs = false;
    } catch {
      useWebCodecs = false;
    }
  }

  const safePatient = (runsToExport[0].patientName || 'study').replace(
    /[^a-zA-Z0-9_-]+/g,
    '_'
  );

  if (useWebCodecs) {
    const muxer = new Muxer({
      target: new ArrayBufferTarget(),
      video: {
        codec: 'avc',
        width: size,
        height: size,
        frameRate: targetFps,
      },
      fastStart: 'in-memory',
    });

    let encodeError: Error | null = null;
    const encoder = new VideoEncoder({
      output: (chunk, meta) => muxer.addVideoChunk(chunk, meta),
      error: (err) => {
        encodeError = err instanceof Error ? err : new Error(String(err));
      },
    });

    encoder.configure({
      codec: chosenCodec,
      width: size,
      height: size,
      bitrate: size >= 1024 ? 6_000_000 : 3_800_000,
      framerate: targetFps,
    });

    let frameCounter = 0;

    const pushCanvasFrame = async (forceKey: boolean) => {
      if (signal.aborted) throw new DOMException('Export cancelled', 'AbortError');
      if (encodeError) throw encodeError;
      const timestamp = frameCounter * frameDurationUs;
      const vf = new VideoFrame(offscreen, {
        timestamp,
        duration: frameDurationUs,
      });
      encoder.encode(vf, { keyFrame: forceKey || frameCounter % 30 === 0 });
      vf.close();
      frameCounter++;

      if (encoder.encodeQueueSize > 8) {
        await encoder.flush();
      }
      if (frameCounter % 10 === 0) {
        const pct = 30 + Math.round((frameCounter / Math.max(1, totalOutFrames)) * 65);
        onProgress(Math.min(96, pct), `Encoding MP4 (${frameCounter} / ${totalOutFrames} frames)`);
        await new Promise((r) => setTimeout(r, 0));
      }
    };

    try {
      if (options.includeSlates) {
        drawOpeningSummarySlate(ctx, size, runsToExport, qcaFindings);
        for (let k = 0; k < 60; k++) {
          await pushCanvasFrame(k === 0);
        }
      }

      for (let rIdx = 0; rIdx < runsToExport.length; rIdx++) {
        const run = runsToExport[rIdx];
        const runQca = options.highlightQca
          ? qcaFindings.filter((q) => q.runId === run.id)
          : [];

        if (options.includeSlates) {
          drawPerRunSlate(ctx, size, run, runQca, rIdx, runsToExport.length);
          for (let k = 0; k < 24; k++) {
            await pushCanvasFrame(k === 0);
          }
        }

        const wc =
          options.applyCurrentWl && run.id === activeRunId
            ? activeViewport.windowCenter
            : run.prWindowCenter ?? run.defaultWindowCenter;
        const ww =
          options.applyCurrentWl && run.id === activeRunId
            ? activeViewport.windowWidth
            : run.prWindowWidth ?? run.defaultWindowWidth;
        const invert = options.applyCurrentWl ? activeViewport.invert : false;
        const shutterOn = activeViewport.shutterEnabled;

        const repeat =
          run.numFrames === 1
            ? 30
            : Math.max(1, Math.round(targetFps / Math.max(1, run.fps)));

        for (let f = 0; f < run.numFrames; f++) {
          const frame = run.decodedFrames[f];
          if (!frame) continue;

          ctx.fillStyle = '#000000';
          ctx.fillRect(0, 0, size, size);

          const frameCanvas = buildRenderedFrameCanvas(
            run,
            frame,
            f,
            wc,
            ww,
            invert,
            options.applyDsa,
            shutterOn,
            activeViewport.colorMap
          );
          const transform = computeImageTransform(
            size,
            size,
            frame.width,
            frame.height,
            1.0,
            0,
            0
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

          if (runQca.length > 0) {
            drawAnnotations(ctx, run, transform, [], runQca, null);
          }
          if (options.includeHud) {
            drawHospitalHud(
              ctx,
              size,
              size,
              run,
              f,
              {
                zoom: 1.0,
                panX: 0,
                panY: 0,
                windowCenter: wc,
                windowWidth: ww,
                invert,
                shutterEnabled: shutterOn,
                dsaEnabled: options.applyDsa,
                hudVisible: true,
                colorMap: activeViewport.colorMap,
                futuristicHologram: activeViewport.futuristicHologram,
                sharpen: activeViewport.sharpen,
              },
              transform
            );
          }

          for (let rep = 0; rep < repeat; rep++) {
            await pushCanvasFrame(f === 0 && rep === 0);
          }
        }
      }

      onProgress(97, 'Finalizing MP4 container...');
      await encoder.flush();
      encoder.close();
      muxer.finalize();

      const { buffer } = muxer.target;
      const blob = new Blob([buffer], { type: 'video/mp4' });
      triggerDownload(blob, `${safePatient}_Angiography_Study.mp4`);
      onProgress(100, 'MP4 export complete');
      return;
    } catch (err) {
      try {
        encoder.close();
      } catch {
        // Ignore cleanup errors
      }
      throw err;
    }
  }

  // Fallback: MediaRecorder WebM
  const stream = offscreen.captureStream(targetFps);
  const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
    ? 'video/webm;codecs=vp9'
    : 'video/webm';
  const recorder = new MediaRecorder(stream, {
    mimeType,
    videoBitsPerSecond: 4_000_000,
  });
  const chunks: Blob[] = [];
  recorder.ondataavailable = (e) => {
    if (e.data.size > 0) chunks.push(e.data);
  };
  const stopped = new Promise<void>((resolve) => {
    recorder.onstop = () => resolve();
  });

  recorder.start();
  let frameCounter = 0;

  const waitFrame = async () => {
    if (signal.aborted) {
      recorder.stop();
      throw new DOMException('Export cancelled', 'AbortError');
    }
    frameCounter++;
    const pct = 30 + Math.round((frameCounter / Math.max(1, totalOutFrames)) * 65);
    onProgress(Math.min(96, pct), `Recording WebM (${frameCounter} / ${totalOutFrames})`);
    await new Promise((r) => setTimeout(r, 33));
  };

  if (options.includeSlates) {
    drawOpeningSummarySlate(ctx, size, runsToExport, qcaFindings);
    for (let k = 0; k < 60; k++) await waitFrame();
  }

  for (let rIdx = 0; rIdx < runsToExport.length; rIdx++) {
    const run = runsToExport[rIdx];
    const runQca = options.highlightQca
      ? qcaFindings.filter((q) => q.runId === run.id)
      : [];

    if (options.includeSlates) {
      drawPerRunSlate(ctx, size, run, runQca, rIdx, runsToExport.length);
      for (let k = 0; k < 24; k++) await waitFrame();
    }

    const wc =
      options.applyCurrentWl && run.id === activeRunId
        ? activeViewport.windowCenter
        : run.prWindowCenter ?? run.defaultWindowCenter;
    const ww =
      options.applyCurrentWl && run.id === activeRunId
        ? activeViewport.windowWidth
        : run.prWindowWidth ?? run.defaultWindowWidth;
    const invert = options.applyCurrentWl ? activeViewport.invert : false;
    const shutterOn = activeViewport.shutterEnabled;
    const repeat =
      run.numFrames === 1
        ? 30
        : Math.max(1, Math.round(targetFps / Math.max(1, run.fps)));

    for (let f = 0; f < run.numFrames; f++) {
      const frame = run.decodedFrames[f];
      if (!frame) continue;

      ctx.fillStyle = '#000000';
      ctx.fillRect(0, 0, size, size);

      const frameCanvas = buildRenderedFrameCanvas(
        run,
        frame,
        f,
        wc,
        ww,
        invert,
        options.applyDsa,
        shutterOn,
        activeViewport.colorMap
      );
      const transform = computeImageTransform(
        size,
        size,
        frame.width,
        frame.height,
        1.0,
        0,
        0
      );
      ctx.drawImage(
        frameCanvas,
        transform.drawX,
        transform.drawY,
        transform.drawW,
        transform.drawH
      );
      if (runQca.length > 0) {
        drawAnnotations(ctx, run, transform, [], runQca, null);
      }
      if (options.includeHud) {
        drawHospitalHud(
          ctx,
          size,
          size,
          run,
          f,
          {
            zoom: 1.0,
            panX: 0,
            panY: 0,
            windowCenter: wc,
            windowWidth: ww,
            invert,
            shutterEnabled: shutterOn,
            dsaEnabled: options.applyDsa,
            hudVisible: true,
            colorMap: activeViewport.colorMap,
            futuristicHologram: activeViewport.futuristicHologram,
            sharpen: activeViewport.sharpen,
          },
          transform
        );
      }
      for (let rep = 0; rep < repeat; rep++) {
        await waitFrame();
      }
    }
  }

  recorder.stop();
  await stopped;
  const blob = new Blob(chunks, { type: 'video/webm' });
  triggerDownload(blob, `${safePatient}_Angiography_Study.webm`);
  onProgress(100, 'WebM export complete');
}

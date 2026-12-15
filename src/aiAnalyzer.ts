import { buildRenderedFrameCanvas } from './canvasRenderer';
import { decodeRunFrame, findPeakContrastFrame } from './dicomLoader';
import { formatCArmAngle, inferCoronaryTerritory } from './qcaTools';
import type {
  AiFlowVector,
  AiLocalizedFinding,
  AiProviderId,
  AiProviderInfo,
  AiRunAnalysis,
  DicomRun,
  QcaMeasurement,
  ViewportState,
} from './types/dicom';

export async function fetchAiProviders(): Promise<AiProviderInfo[]> {
  try {
    const res = await fetch('/api/ai-providers');
    if (!res.ok) return [];
    const data = (await res.json()) as { providers?: AiProviderInfo[] };
    return Array.isArray(data.providers) ? data.providers : [];
  } catch {
    return [];
  }
}

async function renderRunFrameToBase64(
  run: DicomRun,
  frameIdx: number,
  wc: number,
  ww: number,
  invert: boolean,
  dsa: boolean,
  shutter: boolean
): Promise<{ mimeType: 'image/jpeg'; dataBase64: string } | null> {
  const frame =
    run.decodedFrames[frameIdx] || (await decodeRunFrame(run, frameIdx));
  if (!frame) return null;

  // Always pass calibrated diagnostic monochrome ('grayscale') to the AI vision model
  // so pseudo-color display LUTs never distort radiographic lumen contrast.
  const rendered = buildRenderedFrameCanvas(
    run,
    frame,
    frameIdx,
    wc,
    ww,
    invert,
    dsa,
    shutter,
    'grayscale'
  );

  const maxDim = 1024;
  const scale = Math.min(1, maxDim / Math.max(rendered.width, rendered.height));
  const outW = Math.max(64, Math.round(rendered.width * scale));
  const outH = Math.max(64, Math.round(rendered.height * scale));

  const outCanvas = document.createElement('canvas');
  outCanvas.width = outW;
  outCanvas.height = outH;
  const ctx = outCanvas.getContext('2d');
  if (!ctx) return null;

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(rendered, 0, 0, outW, outH);

  const dataUrl = outCanvas.toDataURL('image/jpeg', 0.92);
  const commaIdx = dataUrl.indexOf(',');
  if (commaIdx < 0) return null;
  return {
    mimeType: 'image/jpeg',
    dataBase64: dataUrl.slice(commaIdx + 1),
  };
}

function buildMetadataPayload(
  activeRun: DicomRun,
  allPatientRuns: DicomRun[],
  qcaFindings: QcaMeasurement[]
) {
  const runsSummary = allPatientRuns
    .map(
      (r) =>
        `Run #${r.seriesNumber} [${r.category}] ${r.seriesDescription} · ${formatCArmAngle(r.primaryAngle, r.secondaryAngle)} · ${r.numFrames}fr @ ${r.fps}fps`
    )
    .join('\n');

  const qcaFindingsSummary =
    qcaFindings.length > 0
      ? qcaFindings
          .map(
            (q) =>
              `Run #${q.seriesNumber} ${q.vessel}: ${Math.round(q.stenosisPct)}% (${q.severity}) RVD=${q.rvdMm.toFixed(2)} -> MLD=${q.mldMm.toFixed(2)} ${q.isCalibrated ? 'mm' : 'px'} ${q.note ? `(${q.note})` : ''}`
          )
          .join('\n')
      : 'None recorded yet.';

  return {
    patientName: activeRun.patientName,
    patientId: activeRun.patientId,
    patientSex: activeRun.patientSex,
    studyDescription: activeRun.studyDescription,
    seriesNumber: activeRun.seriesNumber,
    seriesDescription: activeRun.seriesDescription,
    modality: activeRun.modality,
    cArmAngle: formatCArmAngle(
      activeRun.primaryAngle,
      activeRun.secondaryAngle
    ),
    coronaryTerritory: inferCoronaryTerritory(activeRun),
    fps: activeRun.fps,
    numFrames: activeRun.numFrames,
    isStentBoost: activeRun.isStentBoost,
    pixelSpacingMm: activeRun.imagerPixelSpacing
      ? `${activeRun.imagerPixelSpacing[0].toFixed(3)} mm/px`
      : 'Uncalibrated',
    runsSummary,
    qcaFindingsSummary,
  };
}

interface RawServerResponse extends Partial<AiRunAnalysis> {
  error?: string;
  findings?: Array<
    AiLocalizedFinding & {
      frameOffset?: number;
    }
  >;
  bloodFlowAssessment?: {
    timiFlowGrade: string;
    flowSummary: string;
    flowVectors: Array<AiFlowVector & { frameOffset?: number }>;
  };
}

async function postAnalyzeBatch(
  provider: AiProviderId,
  mode: 'cine_flow' | 'current_frame' | 'all_frames' | 'full_report',
  framesPayload: Array<{
    label: string;
    mimeType: 'image/jpeg';
    dataBase64: string;
  }>,
  metadata: ReturnType<typeof buildMetadataPayload>,
  signal?: AbortSignal
): Promise<RawServerResponse> {
  const res = await fetch('/api/analyze-angiography', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    signal,
    body: JSON.stringify({
      provider,
      mode,
      frames: framesPayload,
      metadata,
    }),
  });

  const data = (await res.json()) as RawServerResponse;
  if (!res.ok) {
    throw new Error(data.error || `AI analysis failed (${res.status})`);
  }
  return data;
}

export async function runGeminiAngiographyAnalysis(params: {
  provider: AiProviderId;
  mode: 'cine_flow' | 'current_frame' | 'full_report';
  activeRun: DicomRun;
  currentFrameIndex: number;
  viewport: ViewportState;
  allPatientRuns: DicomRun[];
  qcaFindings: QcaMeasurement[];
  signal?: AbortSignal;
}): Promise<AiRunAnalysis> {
  const {
    provider,
    mode,
    activeRun,
    currentFrameIndex,
    viewport,
    allPatientRuns,
    qcaFindings,
    signal,
  } = params;

  const framesPayload: Array<{
    label: string;
    mimeType: 'image/jpeg';
    dataBase64: string;
  }> = [];
  const attachedFrameIndices: number[] = [];

  if (
    mode === 'current_frame' ||
    (mode === 'cine_flow' && activeRun.numFrames <= 1)
  ) {
    const encoded = await renderRunFrameToBase64(
      activeRun,
      currentFrameIndex,
      viewport.windowCenter,
      viewport.windowWidth,
      viewport.invert,
      viewport.dsaEnabled,
      viewport.shutterEnabled
    );
    if (encoded) {
      framesPayload.push({
        label: `Run #${activeRun.seriesNumber} Frame ${currentFrameIndex + 1}/${activeRun.numFrames}`,
        ...encoded,
      });
      attachedFrameIndices.push(currentFrameIndex);
    }
  } else if (mode === 'cine_flow') {
    const peakIdx = await findPeakContrastFrame(activeRun);
    const earlyIdx = Math.max(
      0,
      peakIdx - Math.max(2, Math.floor(activeRun.numFrames * 0.2))
    );
    const lateIdx = Math.min(
      activeRun.numFrames - 1,
      peakIdx + Math.max(2, Math.floor(activeRun.numFrames * 0.25))
    );

    const uniqueIndices = Array.from(new Set([earlyIdx, peakIdx, lateIdx])).sort(
      (a, b) => a - b
    );
    const encodedList = await Promise.all(
      uniqueIndices.map((idx) =>
        renderRunFrameToBase64(
          activeRun,
          idx,
          viewport.windowCenter,
          viewport.windowWidth,
          viewport.invert,
          viewport.dsaEnabled,
          viewport.shutterEnabled
        ).then((encoded) => ({ idx, encoded }))
      )
    );
    for (const { idx, encoded } of encodedList) {
      if (encoded) {
        const phase =
          idx === peakIdx
            ? 'Peak Contrast'
            : idx < peakIdx
              ? 'Early Contrast Inflow'
              : 'Late Contrast Washout';
        framesPayload.push({
          label: `Run #${activeRun.seriesNumber} Frame ${idx + 1}/${activeRun.numFrames} (${phase})`,
          ...encoded,
        });
        attachedFrameIndices.push(idx);
      }
    }
  } else {
    const activePeak =
      activeRun.numFrames > 1
        ? await findPeakContrastFrame(activeRun)
        : currentFrameIndex;
    const activeEncoded = await renderRunFrameToBase64(
      activeRun,
      activePeak,
      viewport.windowCenter,
      viewport.windowWidth,
      viewport.invert,
      viewport.dsaEnabled,
      viewport.shutterEnabled
    );
    if (activeEncoded) {
      framesPayload.push({
        label: `Active Run #${activeRun.seriesNumber} (${formatCArmAngle(activeRun.primaryAngle, activeRun.secondaryAngle)}) Frame ${activePeak + 1}`,
        ...activeEncoded,
      });
      attachedFrameIndices.push(activePeak);
    }

    const otherCandidates = allPatientRuns
      .filter((r) => r.id !== activeRun.id && !r.isEcgWaveform)
      .sort((a, b) => Number(b.isStentBoost) - Number(a.isStentBoost))
      .slice(0, 2);

    for (const r of otherCandidates) {
      const fIdx = r.numFrames > 1 ? await findPeakContrastFrame(r) : 0;
      const enc = await renderRunFrameToBase64(
        r,
        fIdx,
        r.prWindowCenter ?? r.defaultWindowCenter,
        r.prWindowWidth ?? r.defaultWindowWidth,
        false,
        false,
        true
      );
      if (enc) {
        framesPayload.push({
          label: `Run #${r.seriesNumber} (${r.category} · ${formatCArmAngle(r.primaryAngle, r.secondaryAngle)}) Frame ${fIdx + 1}`,
          ...enc,
        });
        attachedFrameIndices.push(activePeak);
      }
    }
  }

  const data = await postAnalyzeBatch(
    provider,
    mode,
    framesPayload,
    buildMetadataPayload(activeRun, allPatientRuns, qcaFindings),
    signal
  );

  const findings: AiLocalizedFinding[] = (data.findings || []).map((f, idx) => ({
    ...f,
    indexNumber: idx + 1,
    frameIndex:
      mode === 'current_frame'
        ? currentFrameIndex
        : typeof f.frameOffset === 'number'
          ? attachedFrameIndices[f.frameOffset] ?? attachedFrameIndices[0]
          : undefined,
  }));

  return {
    runId: activeRun.id,
    mode,
    overallStatus: data.overallStatus || 'Inconclusive',
    headline: data.headline || '',
    bloodFlowAssessment: {
      timiFlowGrade: data.bloodFlowAssessment?.timiFlowGrade || 'Not Determined',
      flowSummary: data.bloodFlowAssessment?.flowSummary || '',
      flowVectors: (data.bloodFlowAssessment?.flowVectors || []).map((v) => ({
        ...v,
        frameIndex:
          mode === 'current_frame'
            ? currentFrameIndex
            : typeof v.frameOffset === 'number'
              ? attachedFrameIndices[v.frameOffset]
              : undefined,
      })),
    },
    stentAssessment: data.stentAssessment || {
      stentDetected: false,
      stentSummary: '',
    },
    findings,
    clinicalReportSummary: data.clinicalReportSummary || {
      keyFindings: [],
      recommendations: [],
    },
    analyzedAt: data.analyzedAt || new Date().toISOString(),
    modelUsed: data.modelUsed || 'gemini-4-hydrogen',
    providerUsed: data.providerUsed || provider,
    analyzedFrameCount: framesPayload.length,
    totalFrameCount: activeRun.numFrames,
  };
}

export async function runGeminiAllFramesAnalysis(params: {
  provider: AiProviderId;
  activeRun: DicomRun;
  viewport: ViewportState;
  allPatientRuns: DicomRun[];
  qcaFindings: QcaMeasurement[];
  onProgress: (
    doneFrames: number,
    totalFrames: number,
    partialAnalysis: AiRunAnalysis
  ) => void;
  signal: AbortSignal;
}): Promise<AiRunAnalysis> {
  const {
    provider,
    activeRun,
    viewport,
    allPatientRuns,
    qcaFindings,
    onProgress,
    signal,
  } = params;

  const total = Math.max(1, activeRun.numFrames);
  const meta = buildMetadataPayload(activeRun, allPatientRuns, qcaFindings);

  const batchRanges: Array<{ start: number; end: number }> = [];
  const batchSize = 4;
  for (let start = 0; start < total; start += batchSize) {
    batchRanges.push({ start, end: Math.min(total, start + batchSize) });
  }

  const allFindings: AiLocalizedFinding[] = [];
  const allFlowVectors: AiFlowVector[] = [];
  const keyFindingsSet = new Set<string>();
  const recommendationsSet = new Set<string>();
  let latestHeadline = '';
  let latestStatus = 'Normal';
  let latestTimi = 'Not Determined';
  let latestFlowSummary = '';
  let stentDetectedAny = false;
  let latestStentSummary = '';
  let latestModelUsed = 'gemini-4-hydrogen';
  let nextNumber = 1;
  let doneCount = 0;

  const processBatch = async (range: { start: number; end: number }) => {
    if (signal.aborted) {
      throw new DOMException('All-frame AI analysis stopped', 'AbortError');
    }
    const indices = Array.from(
      { length: range.end - range.start },
      (_, k) => range.start + k
    );
    const encodedList = await Promise.all(
      indices.map((f) =>
        renderRunFrameToBase64(
          activeRun,
          f,
          viewport.windowCenter,
          viewport.windowWidth,
          viewport.invert,
          viewport.dsaEnabled,
          viewport.shutterEnabled
        ).then((encoded) => ({ f, encoded }))
      )
    );

    const batchIndices: number[] = [];
    const batchFrames: Array<{
      label: string;
      mimeType: 'image/jpeg';
      dataBase64: string;
    }> = [];
    for (const { f, encoded } of encodedList) {
      if (encoded) {
        batchIndices.push(f);
        batchFrames.push({
          label: `Continuous Cine Batch — Frame ${f + 1} of ${total}`,
          ...encoded,
        });
      }
    }

    if (batchFrames.length === 0) return null;
    const batchRes = await postAnalyzeBatch(
      provider,
      'all_frames',
      batchFrames,
      meta,
      signal
    );
    return { range, batchIndices, batchRes };
  };

  // Run 2 batches in parallel for 2x throughput while preserving sequential order
  for (let i = 0; i < batchRanges.length; i += 2) {
    if (signal.aborted) {
      throw new DOMException('All-frame AI analysis stopped', 'AbortError');
    }
    const slice = batchRanges.slice(i, i + 2);
    const results = await Promise.all(slice.map((r) => processBatch(r)));

    for (const item of results) {
      if (!item) continue;
      const { range, batchIndices, batchRes } = item;
      doneCount = Math.max(doneCount, range.end);

      if (batchRes.modelUsed) latestModelUsed = batchRes.modelUsed;
      if (batchRes.overallStatus) {
        const s = batchRes.overallStatus;
        if (s === 'Abnormal' || latestStatus === 'Normal') {
          latestStatus = s;
        } else if (s === 'Suspicious' && latestStatus !== 'Abnormal') {
          latestStatus = s;
        } else if (s === 'Stent Present' && latestStatus === 'Normal') {
          latestStatus = s;
        }
      }
      if (batchRes.headline) latestHeadline = batchRes.headline;
      if (batchRes.bloodFlowAssessment?.timiFlowGrade) {
        latestTimi = batchRes.bloodFlowAssessment.timiFlowGrade;
      }
      if (batchRes.bloodFlowAssessment?.flowSummary) {
        latestFlowSummary = batchRes.bloodFlowAssessment.flowSummary;
      }
      if (batchRes.stentAssessment?.stentDetected) {
        stentDetectedAny = true;
      }
      if (batchRes.stentAssessment?.stentSummary) {
        latestStentSummary = batchRes.stentAssessment.stentSummary;
      }

      for (const kf of batchRes.clinicalReportSummary?.keyFindings || []) {
        keyFindingsSet.add(kf);
      }
      for (const rec of batchRes.clinicalReportSummary?.recommendations || []) {
        recommendationsSet.add(rec);
      }

      for (const vec of batchRes.bloodFlowAssessment?.flowVectors || []) {
        const mappedFrame =
          typeof vec.frameOffset === 'number'
            ? batchIndices[vec.frameOffset] ?? batchIndices[0]
            : batchIndices[0];
        allFlowVectors.push({
          ...vec,
          frameIndex: mappedFrame,
        });
      }

      for (const f of batchRes.findings || []) {
        const mappedFrame =
          typeof f.frameOffset === 'number'
            ? batchIndices[f.frameOffset] ?? batchIndices[0]
            : batchIndices[0];
        allFindings.push({
          ...f,
          id: `ai_all_${mappedFrame}_${nextNumber}`,
          indexNumber: nextNumber++,
          frameIndex: mappedFrame,
        });
      }
    }

    const partial: AiRunAnalysis = {
      runId: activeRun.id,
      mode: 'all_frames',
      overallStatus: latestStatus,
      headline:
        latestHeadline ||
        `Continuous frame-by-frame analysis (${doneCount}/${total} frames scanned).`,
      bloodFlowAssessment: {
        timiFlowGrade: latestTimi,
        flowSummary: latestFlowSummary,
        flowVectors: [...allFlowVectors],
      },
      stentAssessment: {
        stentDetected: stentDetectedAny,
        stentSummary: latestStentSummary,
      },
      findings: [...allFindings],
      clinicalReportSummary: {
        keyFindings: Array.from(keyFindingsSet),
        recommendations: Array.from(recommendationsSet),
      },
      analyzedAt: new Date().toISOString(),
      modelUsed: latestModelUsed,
      providerUsed: provider,
      analyzedFrameCount: doneCount,
      totalFrameCount: total,
    };

    onProgress(doneCount, total, partial);
  }

  return {
    runId: activeRun.id,
    mode: 'all_frames',
    overallStatus: latestStatus,
    headline:
      latestHeadline ||
      `Completed continuous analysis across all ${total} frames.`,
    bloodFlowAssessment: {
      timiFlowGrade: latestTimi,
      flowSummary: latestFlowSummary,
      flowVectors: allFlowVectors,
    },
    stentAssessment: {
      stentDetected: stentDetectedAny,
      stentSummary: latestStentSummary,
    },
    findings: allFindings,
    clinicalReportSummary: {
      keyFindings: Array.from(keyFindingsSet),
      recommendations: Array.from(recommendationsSet),
    },
    analyzedAt: new Date().toISOString(),
    modelUsed: latestModelUsed,
    providerUsed: provider,
    analyzedFrameCount: total,
    totalFrameCount: total,
  };
}

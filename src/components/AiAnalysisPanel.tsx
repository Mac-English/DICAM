import React, { useEffect, useRef } from 'react';
import {
  Activity,
  AlertTriangle,
  Brain,
  CheckCircle2,
  Download,
  Eye,
  EyeOff,
  FileText,
  Film,
  Hash,
  Loader2,
  Maximize2,
  Minimize2,
  Navigation,
  ShieldAlert,
  Square,
  X,
} from 'lucide-react';
import { renderViewportScene } from '../canvasRenderer';
import { formatCArmAngle, inferCoronaryTerritory } from '../qcaTools';
import type {
  AiLocalizedFinding,
  AiProviderId,
  AiProviderInfo,
  AiRunAnalysis,
  DicomRun,
  QcaMeasurement,
  RulerMeasurement,
  ViewportState,
} from '../types/dicom';

interface AiAnalysisPanelProps {
  activeRun: DicomRun | null;
  analysis: AiRunAnalysis | null;
  isLoading: boolean;
  allFramesProgress: { active: boolean; done: number; total: number } | null;
  error: string | null;
  providers: AiProviderInfo[];
  selectedProvider: AiProviderId;
  onSelectProvider: (provider: AiProviderId) => void;
  aiOverlayVisible: boolean;
  showFlowVectors: boolean;
  showPinNumbers: boolean;
  selectedFindingId: string | null;
  onToggleOverlay: () => void;
  onToggleFlowVectors: () => void;
  onTogglePinNumbers: () => void;
  onSelectFinding: (id: string | null) => void;
  onJumpToFrame: (frameIndex: number) => void;
  onRunAnalysis: (
    mode: 'cine_flow' | 'current_frame' | 'all_frames' | 'full_report'
  ) => void;
  onCancelAllFrames: () => void;
  onOpenBigScreen: () => void;
  onClose: () => void;
}

function getCategoryStyle(f: AiLocalizedFinding): {
  textClass: string;
  borderClass: string;
  bgClass: string;
  dotColor: string;
  statusTag: string;
} {
  const cat = f.category.toLowerCase();
  const st = f.status.toLowerCase();
  if (cat.includes('blockage') || st === 'abnormal') {
    return {
      textClass: 'text-rose-600 dark:text-rose-400',
      borderClass: 'border-rose-500/70',
      bgClass: 'bg-rose-50 dark:bg-rose-500/15',
      dotColor: '#f43f5e',
      statusTag: 'Blockage',
    };
  }
  if (cat.includes('stent') || st === 'stent') {
    return {
      textClass: 'text-amber-600 dark:text-amber-400',
      borderClass: 'border-amber-500/70',
      bgClass: 'bg-amber-50 dark:bg-amber-500/15',
      dotColor: '#f59e0b',
      statusTag: 'Stent',
    };
  }
  if (cat.includes('suspicious') || st === 'suspicious') {
    return {
      textClass: 'text-orange-600 dark:text-orange-400',
      borderClass: 'border-orange-500/70',
      bgClass: 'bg-orange-50 dark:bg-orange-500/15',
      dotColor: '#fb923c',
      statusTag: 'Suspicious',
    };
  }
  if (cat.includes('normal') || st === 'normal') {
    return {
      textClass: 'text-emerald-600 dark:text-emerald-400',
      borderClass: 'border-emerald-500/70',
      bgClass: 'bg-emerald-50 dark:bg-emerald-500/15',
      dotColor: '#10b981',
      statusTag: 'Normal',
    };
  }
  if (cat.includes('calcification')) {
    return {
      textClass: 'text-violet-600 dark:text-violet-400',
      borderClass: 'border-violet-500/70',
      bgClass: 'bg-violet-50 dark:bg-violet-500/15',
      dotColor: '#a78bfa',
      statusTag: 'Calcification',
    };
  }
  return {
    textClass: 'text-cyan-700 dark:text-cyan-400',
    borderClass: 'border-cyan-500/70',
    bgClass: 'bg-cyan-50 dark:bg-cyan-500/15',
    dotColor: '#38bdf8',
    statusTag: f.status || 'Observed',
  };
}

function getOverallStatusStyle(status: string): string {
  const s = status.toLowerCase();
  if (s.includes('abnormal'))
    return 'text-rose-700 dark:text-rose-400 border-rose-300 dark:border-rose-500/40 bg-rose-50 dark:bg-rose-500/10';
  if (s.includes('suspicious'))
    return 'text-orange-700 dark:text-orange-300 border-orange-300 dark:border-orange-500/40 bg-orange-50 dark:bg-orange-500/10';
  if (s.includes('stent'))
    return 'text-amber-700 dark:text-amber-300 border-amber-300 dark:border-amber-500/40 bg-amber-50 dark:bg-amber-500/10';
  if (s.includes('normal'))
    return 'text-emerald-700 dark:text-emerald-300 border-emerald-300 dark:border-emerald-500/40 bg-emerald-50 dark:bg-emerald-500/10';
  return 'text-slate-700 dark:text-slate-300 border-slate-300 dark:border-slate-700 bg-slate-100 dark:bg-slate-800/60';
}

const ColorLegendStrip: React.FC = () => (
  <div className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0b0d10] px-2.5 py-1.5 text-[10.5px] text-slate-700 dark:text-slate-300">
    <span className="flex items-center gap-1">
      <span className="inline-block h-2.5 w-2.5 rounded-full bg-rose-500" />
      <span>Blockage</span>
    </span>
    <span className="flex items-center gap-1">
      <span className="inline-block h-2.5 w-2.5 rounded-sm bg-amber-500" />
      <span>Stent</span>
    </span>
    <span className="flex items-center gap-1">
      <span className="inline-block h-2.5 w-2.5 rounded-full bg-orange-400" />
      <span>Suspicious</span>
    </span>
    <span className="flex items-center gap-1">
      <span className="inline-block h-2.5 w-2.5 rounded-full bg-emerald-500" />
      <span>Normal</span>
    </span>
    <span className="flex items-center gap-1">
      <span className="inline-block h-1.5 w-3 rounded bg-cyan-500 dark:bg-cyan-400" />
      <span>Flow</span>
    </span>
  </div>
);

export const AiAnalysisPanel: React.FC<AiAnalysisPanelProps> = ({
  activeRun,
  analysis,
  isLoading,
  allFramesProgress,
  error,
  providers,
  selectedProvider,
  onSelectProvider,
  aiOverlayVisible,
  showFlowVectors,
  showPinNumbers,
  selectedFindingId,
  onToggleOverlay,
  onToggleFlowVectors,
  onTogglePinNumbers,
  onSelectFinding,
  onJumpToFrame,
  onRunAnalysis,
  onCancelAllFrames,
  onOpenBigScreen,
  onClose,
}) => {
  const isAllFramesActive = Boolean(allFramesProgress?.active);
  const canMultiFrame = Boolean(activeRun && activeRun.numFrames > 1);
  const currentProviderInfo = providers.find((p) => p.id === selectedProvider);

  return (
    <aside className="flex h-full w-[365px] shrink-0 flex-col border-l border-slate-200 dark:border-slate-800/80 bg-white dark:bg-[#11151c]">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-slate-200 dark:border-slate-800/80 px-3.5 py-2.5">
        <div className="flex items-center gap-2">
          <Brain className="h-4 w-4 text-cyan-600 dark:text-cyan-400" />
          <h2 className="text-xs font-semibold tracking-wide text-slate-900 dark:text-slate-100">
            AI Color FX &amp; Flow Inspector
          </h2>
        </div>
        <div className="flex items-center gap-1">
          {analysis && (
            <button
              type="button"
              onClick={onOpenBigScreen}
              className="flex items-center gap-1 rounded border border-cyan-500/40 bg-cyan-50 dark:bg-cyan-500/10 px-2 py-1 text-[11px] font-medium text-cyan-700 dark:text-cyan-300 hover:bg-cyan-100 dark:hover:bg-cyan-500/20"
              title="Open AI Report in Big Screen View"
            >
              <Maximize2 className="h-3 w-3" />
              <span>Big Screen</span>
            </button>
          )}
          <button
            type="button"
            onClick={onClose}
            className="rounded p-1 text-slate-500 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-slate-100"
            aria-label="Minimize AI Inspector"
            title="Minimize AI Panel"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Action Trigger Controls */}
      <div className="space-y-2 border-b border-slate-200 dark:border-slate-800/80 bg-slate-50 dark:bg-[#0d1016] p-3">
        {/* Multi-Provider AI Selector */}
        <div className="flex items-center justify-between gap-2 rounded border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#11151c] px-2.5 py-1.5">
          <div className="flex items-center gap-1.5 shrink-0">
            <span
              className={`h-2 w-2 rounded-full ${
                currentProviderInfo?.configured ? 'bg-emerald-500' : 'bg-amber-500'
              }`}
            />
            <span className="text-[11px] font-medium text-slate-600 dark:text-slate-400">
              AI Model
            </span>
          </div>
          <select
            value={selectedProvider}
            disabled={isLoading}
            onChange={(e) => onSelectProvider(e.target.value as AiProviderId)}
            className="min-w-0 flex-1 rounded bg-transparent text-right text-[11.5px] font-semibold text-slate-900 dark:text-slate-100 focus:outline-none disabled:opacity-60"
            aria-label="Select AI Provider"
          >
            {providers.length > 0 ? (
              providers.map((p) => (
                <option
                  key={p.id}
                  value={p.id}
                  className="bg-white text-slate-900 dark:bg-[#11151c] dark:text-slate-100"
                >
                  {p.label} ({p.model}){p.configured ? '' : ' — Off'}
                </option>
              ))
            ) : (
              <>
                <option value="gemini">Google Gemini (gemini-4-hydrogen)</option>
                <option value="openai">ChatGPT (OpenAI)</option>
                <option value="anthropic">Claude (Anthropic)</option>
                <option value="custom">Custom AI (OpenAI-Compatible)</option>
              </>
            )}
          </select>
        </div>

        <div className="grid grid-cols-1 gap-1.5">
          <button
            type="button"
            disabled={!activeRun || isLoading}
            onClick={() => onRunAnalysis('cine_flow')}
            className="flex items-center justify-center gap-2 rounded bg-cyan-600 px-3 py-2 text-xs font-semibold text-white transition-colors hover:bg-cyan-500 disabled:opacity-50"
          >
            {isLoading && !isAllFramesActive ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Activity className="h-3.5 w-3.5" />
            )}
            <span>
              {canMultiFrame
                ? 'Analyze Key Phases & Flow'
                : 'Analyze Current X-Ray / Strip'}
            </span>
          </button>

          {/* Continuous All-Frames Analysis Button */}
          {canMultiFrame && (
            <button
              type="button"
              disabled={!activeRun || isLoading}
              onClick={() => onRunAnalysis('all_frames')}
              className="flex items-center justify-center gap-2 rounded border border-cyan-500/60 bg-cyan-50 dark:bg-cyan-950/40 px-3 py-1.5 text-xs font-semibold text-cyan-800 dark:text-cyan-200 transition-colors hover:bg-cyan-100 dark:hover:bg-cyan-500/20 disabled:opacity-50"
              title="Continuously analyze every frame in this DICOM run in batches"
            >
              {isAllFramesActive ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-600 dark:text-cyan-300" />
              ) : (
                <Film className="h-3.5 w-3.5 text-cyan-600 dark:text-cyan-400" />
              )}
              <span>
                Analyze All {activeRun?.numFrames} Frames (Continuous)
              </span>
            </button>
          )}

          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              disabled={!activeRun || isLoading}
              onClick={() => onRunAnalysis('current_frame')}
              className="flex items-center justify-center gap-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-[#11151c] px-2 py-1.5 text-[11px] font-medium text-slate-700 dark:text-slate-200 hover:border-cyan-500/60 hover:text-cyan-700 dark:hover:text-cyan-300 disabled:opacity-40"
            >
              <Eye className="h-3.5 w-3.5" />
              <span>This Frame Only</span>
            </button>

            <button
              type="button"
              disabled={!activeRun || isLoading}
              onClick={() => onRunAnalysis('full_report')}
              className="flex items-center justify-center gap-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-[#11151c] px-2 py-1.5 text-[11px] font-medium text-slate-700 dark:text-slate-200 hover:border-cyan-500/60 hover:text-cyan-700 dark:hover:text-cyan-300 disabled:opacity-40"
            >
              <FileText className="h-3.5 w-3.5" />
              <span>Full Study Report</span>
            </button>
          </div>
        </div>

        {/* Continuous All-Frames Progress & Stop Control */}
        {allFramesProgress?.active && (
          <div className="space-y-1.5 rounded border border-cyan-500/40 bg-white dark:bg-[#0b0d10] p-2">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-mono text-cyan-700 dark:text-cyan-300">
                Scanning frames: {allFramesProgress.done} /{' '}
                {allFramesProgress.total}
              </span>
              <button
                type="button"
                onClick={onCancelAllFrames}
                className="flex items-center gap-1 rounded border border-rose-500/50 bg-rose-50 dark:bg-rose-500/15 px-2 py-0.5 text-[10.5px] font-semibold text-rose-700 dark:text-rose-300 hover:bg-rose-100 dark:hover:bg-rose-500/25"
              >
                <Square className="h-2.5 w-2.5 fill-current" />
                <span>Stop</span>
              </button>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded bg-slate-200 dark:bg-slate-800">
              <div
                className="h-full bg-cyan-500 transition-all duration-200"
                style={{
                  width: `${Math.round((allFramesProgress.done / Math.max(1, allFramesProgress.total)) * 100)}%`,
                }}
              />
            </div>
          </div>
        )}

        {/* Canvas Overlay Toggles (Zero-Text Color FX default) */}
        {analysis && (
          <div className="flex items-center justify-between gap-1.5 pt-0.5">
            <button
              type="button"
              onClick={onToggleOverlay}
              className={`flex flex-1 items-center justify-center gap-1 rounded border px-2 py-1 text-[11px] font-medium transition-colors ${
                aiOverlayVisible
                  ? 'border-cyan-500 bg-cyan-50 dark:bg-cyan-500/15 text-cyan-800 dark:text-cyan-200'
                  : 'border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0b0d10] text-slate-500 dark:text-slate-400'
              }`}
              title="Toggle glowing pinpoint color effects on X-ray"
            >
              {aiOverlayVisible ? (
                <Eye className="h-3 w-3" />
              ) : (
                <EyeOff className="h-3 w-3" />
              )}
              <span>Color FX</span>
            </button>

            <button
              type="button"
              onClick={onToggleFlowVectors}
              className={`flex flex-1 items-center justify-center gap-1 rounded border px-2 py-1 text-[11px] font-medium transition-colors ${
                showFlowVectors && aiOverlayVisible
                  ? 'border-cyan-500 bg-cyan-50 dark:bg-cyan-500/15 text-cyan-800 dark:text-cyan-200'
                  : 'border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0b0d10] text-slate-500 dark:text-slate-400'
              }`}
              title="Toggle animated blood/fluid flow streams"
            >
              <Navigation className="h-3 w-3" />
              <span>Flow Stream</span>
            </button>

            <button
              type="button"
              onClick={onTogglePinNumbers}
              className={`flex items-center justify-center gap-1 rounded border px-2 py-1 text-[11px] font-medium transition-colors ${
                showPinNumbers && aiOverlayVisible
                  ? 'border-cyan-500 bg-cyan-50 dark:bg-cyan-500/15 text-cyan-800 dark:text-cyan-200'
                  : 'border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0b0d10] text-slate-500 dark:text-slate-400'
              }`}
              title="Optionally show tiny index digits (1, 2, 3) next to color highlights"
            >
              <Hash className="h-3 w-3" />
              <span>Pins</span>
            </button>
          </div>
        )}

        <ColorLegendStrip />
      </div>

      {/* Scrollable Results Body */}
      <div className="flex-1 space-y-3.5 overflow-y-auto p-3.5 text-xs">
        {error && (
          <div className="rounded-md border border-rose-300 dark:border-rose-500/40 bg-rose-50 dark:bg-rose-500/10 p-3 text-xs text-rose-800 dark:text-rose-200">
            <div className="font-semibold text-rose-700 dark:text-rose-300">
              AI Analysis Error
            </div>
            <div className="mt-1 leading-relaxed">{error}</div>
          </div>
        )}

        {isLoading && !analysis && (
          <div className="flex flex-col items-center justify-center gap-2.5 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] px-4 py-8 text-center">
            <Loader2 className="h-6 w-6 animate-spin text-cyan-600 dark:text-cyan-400" />
            <div className="font-medium text-slate-900 dark:text-slate-200">
              {isAllFramesActive
                ? 'Continuously Scanning All Frames...'
                : 'Pinpointing Vessels & Contrast Flow...'}
            </div>
            <div className="text-[11px] text-slate-500 dark:text-slate-400">
              Locating exact lesion coordinates (#1, #2, #3...), blood flow
              vectors, stents, and suspicious vs. normal segments
            </div>
          </div>
        )}

        {!isLoading && !analysis && !error && (
          <div className="space-y-2.5 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] p-4 text-slate-600 dark:text-slate-400">
            <div className="font-semibold text-slate-900 dark:text-slate-200">
              Pinpoint Angiography AI Review
            </div>
            <p className="leading-relaxed">
              Run AI inspection on a single frame, key contrast phases, or{' '}
              <span className="font-medium text-cyan-700 dark:text-cyan-300">
                continuously across all frames
              </span>
              . Each finding is marked on the X-ray with an exact animated
              pinpoint reticle and a sequential number (
              <span className="font-mono font-semibold text-slate-900 dark:text-slate-200">
                1, 2, 3...
              </span>
              ) explained here by number.
            </p>
          </div>
        )}

        {analysis && (
          <>
            {/* Overall Status & Headline */}
            <div
              className={`rounded-md border p-3 ${getOverallStatusStyle(analysis.overallStatus)}`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-[11px] font-semibold uppercase tracking-wider">
                  Status: {analysis.overallStatus}
                </span>
                <span className="font-mono text-[10px] opacity-80">
                  {analysis.analyzedFrameCount
                    ? `${analysis.analyzedFrameCount}/${analysis.totalFrameCount ?? analysis.analyzedFrameCount} fr`
                    : analysis.modelUsed}
                </span>
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-900 dark:text-slate-100">
                {analysis.headline}
              </p>
            </div>

            {/* Numbered Point-by-Point Explanations (#1, #2, #3...) */}
            <div>
              <div className="mb-2 flex items-center justify-between">
                <span className="font-semibold text-slate-900 dark:text-slate-200">
                  Numbered Findings Breakdown ({analysis.findings.length})
                </span>
                {selectedFindingId && (
                  <button
                    type="button"
                    onClick={() => onSelectFinding(null)}
                    className="text-[11px] font-medium text-cyan-700 dark:text-cyan-400 hover:underline"
                  >
                    Clear Focus
                  </button>
                )}
              </div>

              {analysis.findings.length === 0 ? (
                <div className="rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] p-3 text-slate-500">
                  No focal pinpoint anomalies or landmarks reported yet.
                </div>
              ) : (
                <div className="space-y-2">
                  {analysis.findings.map((f, idx) => {
                    const style = getCategoryStyle(f);
                    const isSelected = selectedFindingId === f.id;
                    const pinNumber = f.indexNumber || idx + 1;
                    return (
                      <button
                        key={f.id}
                        type="button"
                        onClick={() => {
                          onSelectFinding(isSelected ? null : f.id);
                          if (f.frameIndex !== undefined) {
                            onJumpToFrame(f.frameIndex);
                          }
                        }}
                        className={`w-full rounded-md border p-2.5 text-left transition-colors ${
                          isSelected
                            ? `${style.borderClass} bg-cyan-50/70 dark:bg-[#161e2b]`
                            : 'border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] hover:border-slate-300 dark:hover:border-slate-700'
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex min-w-0 items-center gap-2">
                            <span
                              className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full font-mono text-[11px] font-bold text-white shadow"
                              style={{ backgroundColor: style.dotColor }}
                            >
                              {pinNumber}
                            </span>
                            <div className="min-w-0">
                              <div className="flex items-center gap-1.5">
                                <span
                                  className={`font-mono text-[11px] font-semibold uppercase ${style.textClass}`}
                                >
                                  {style.statusTag}
                                </span>
                                <span className="text-slate-400 dark:text-slate-600">
                                  ·
                                </span>
                                <span className="truncate font-semibold text-slate-900 dark:text-slate-100">
                                  {f.vesselOrRegion}
                                </span>
                              </div>
                            </div>
                          </div>

                          <div className="flex shrink-0 items-center gap-1.5">
                            {f.frameIndex !== undefined && (
                              <span className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-700 dark:text-slate-300">
                                Fr {f.frameIndex + 1}
                              </span>
                            )}
                            {f.estimatedSeverityPct > 0 && (
                              <span className="font-mono text-[11px] font-semibold text-rose-600 dark:text-rose-400">
                                ~{Math.round(f.estimatedSeverityPct)}%
                              </span>
                            )}
                          </div>
                        </div>

                        <div className="mt-1.5 font-medium text-slate-800 dark:text-slate-200">
                          {f.label}
                        </div>
                        <p className="mt-1 text-[11.5px] leading-relaxed text-slate-600 dark:text-slate-300">
                          {f.description}
                        </p>
                        <div className="mt-1.5 flex items-center justify-between font-mono text-[10px] text-slate-500">
                          <span>
                            Status: {f.status} · Pin ({Math.round(f.point?.x ?? 0)},
                            {Math.round(f.point?.y ?? 0)})
                          </span>
                          <span>Conf: {f.confidence}</span>
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Blood Flow & TIMI Assessment */}
            <div className="rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] p-3">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-cyan-700 dark:text-cyan-300">
                  Blood Flow &amp; Perfusion
                </span>
                <span className="font-mono text-[11px] text-slate-700 dark:text-slate-300">
                  {analysis.bloodFlowAssessment.timiFlowGrade}
                </span>
              </div>
              <p className="mt-1.5 leading-relaxed text-slate-700 dark:text-slate-300">
                {analysis.bloodFlowAssessment.flowSummary}
              </p>
              <div className="mt-2 font-mono text-[10.5px] text-slate-500">
                {analysis.bloodFlowAssessment.flowVectors.length} animated flow
                vector(s) plotted
              </div>
            </div>

            {/* Stent Detection */}
            <div className="rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] p-3">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-amber-700 dark:text-amber-300">
                  Stent &amp; Hardware Check
                </span>
                <span
                  className={`font-mono text-[11px] font-semibold ${
                    analysis.stentAssessment.stentDetected
                      ? 'text-amber-600 dark:text-amber-400'
                      : 'text-slate-500 dark:text-slate-400'
                  }`}
                >
                  {analysis.stentAssessment.stentDetected
                    ? 'STENT DETECTED'
                    : 'NONE SEEN'}
                </span>
              </div>
              <p className="mt-1.5 leading-relaxed text-slate-700 dark:text-slate-300">
                {analysis.stentAssessment.stentSummary}
              </p>
            </div>

            {/* Clinical Report Summary */}
            <div className="space-y-2.5 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] p-3">
              <div className="font-semibold text-slate-900 dark:text-slate-200">
                Clinical Report Summary
              </div>

              {analysis.clinicalReportSummary.keyFindings.length > 0 && (
                <ul className="space-y-1 text-[11.5px] text-slate-700 dark:text-slate-300">
                  {analysis.clinicalReportSummary.keyFindings.map((kf, i) => (
                    <li key={i} className="flex items-start gap-1.5">
                      <CheckCircle2 className="mt-0.5 h-3 w-3 shrink-0 text-cyan-600 dark:text-cyan-400" />
                      <span>{kf}</span>
                    </li>
                  ))}
                </ul>
              )}

              {analysis.clinicalReportSummary.recommendations.length > 0 && (
                <div className="border-t border-slate-200 dark:border-slate-800 pt-2">
                  <div className="mb-1 text-[11px] font-medium text-slate-500 dark:text-slate-400">
                    Suggested Clinical Review Steps
                  </div>
                  <ul className="space-y-1 text-[11.5px] text-slate-700 dark:text-slate-300">
                    {analysis.clinicalReportSummary.recommendations.map(
                      (rec, i) => (
                        <li key={i} className="flex items-start gap-1.5">
                          <ShieldAlert className="mt-0.5 h-3 w-3 shrink-0 text-amber-600 dark:text-amber-400" />
                          <span>{rec}</span>
                        </li>
                      )
                    )}
                  </ul>
                </div>
              )}
            </div>

            {/* Medical Disclaimer */}
            <div className="flex items-start gap-2 rounded border border-amber-300 dark:border-amber-500/30 bg-amber-50 dark:bg-amber-500/10 p-2.5 text-[11px] leading-relaxed text-amber-900 dark:text-amber-200/90">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
              <span>
                AI Visual Review Aid Only — Confirm all blood flow grades,
                blockages, and stent assessments with a qualified Cardiologist.
              </span>
            </div>
          </>
        )}
      </div>
    </aside>
  );
};

interface AiBigScreenModalProps {
  run: DicomRun;
  frameIndex: number;
  viewport: ViewportState;
  rulers: RulerMeasurement[];
  qcaList: QcaMeasurement[];
  analysis: AiRunAnalysis;
  aiOverlayVisible: boolean;
  showFlowVectors: boolean;
  showPinNumbers: boolean;
  selectedFindingId: string | null;
  onToggleOverlay: () => void;
  onToggleFlowVectors: () => void;
  onTogglePinNumbers: () => void;
  onSelectFinding: (id: string | null) => void;
  onJumpToFrame: (frameIndex: number) => void;
  onClose: () => void;
}

export const AiBigScreenModal: React.FC<AiBigScreenModalProps> = ({
  run,
  frameIndex,
  viewport,
  rulers,
  qcaList,
  analysis,
  aiOverlayVisible,
  showFlowVectors,
  showPinNumbers,
  selectedFindingId,
  onToggleOverlay,
  onToggleFlowVectors,
  onTogglePinNumbers,
  onSelectFinding,
  onJumpToFrame,
  onClose,
}) => {
  const bigCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const bigCanvasWrapRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const wrap = bigCanvasWrapRef.current;
    const canvas = bigCanvasRef.current;
    if (!wrap || !canvas) return;

    const syncCanvasDimensions = () => {
      const rect = wrap.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const targetW = Math.max(1, Math.floor(rect.width * dpr));
      const targetH = Math.max(1, Math.floor(rect.height * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
    };

    const draw = (timeMs: number) => {
      syncCanvasDimensions();
      const frame = run.decodedFrames[frameIndex] ?? null;
      renderViewportScene(
        canvas,
        run,
        frame,
        frameIndex,
        { ...viewport, zoom: 1.0, panX: 0, panY: 0 },
        rulers.filter((r) => r.runId === run.id && r.frameIndex === frameIndex),
        qcaList.filter((q) => q.runId === run.id),
        null,
        aiOverlayVisible
          ? {
              analysis,
              selectedFindingId,
              showFlowVectors,
              showPinNumbers,
              timeMs,
            }
          : null
      );
    };

    syncCanvasDimensions();
    draw(performance.now());
    const ro = new ResizeObserver(() => draw(performance.now()));
    ro.observe(wrap);

    let rafId = 0;
    if (aiOverlayVisible) {
      const animate = (now: number) => {
        draw(now);
        rafId = requestAnimationFrame(animate);
      };
      rafId = requestAnimationFrame(animate);
    }

    return () => {
      ro.disconnect();
      if (rafId) cancelAnimationFrame(rafId);
    };
  }, [
    run,
    frameIndex,
    viewport,
    rulers,
    qcaList,
    analysis,
    aiOverlayVisible,
    showFlowVectors,
    showPinNumbers,
    selectedFindingId,
  ]);

  const handleExportAiReportJson = () => {
    const payload = {
      patient: {
        name: run.patientName,
        id: run.patientId,
        sex: run.patientSex,
        study: run.studyDescription,
      },
      series: {
        number: run.seriesNumber,
        description: run.seriesDescription,
        cArmAngle: formatCArmAngle(run.primaryAngle, run.secondaryAngle),
        territory: inferCoronaryTerritory(run),
      },
      aiAnalysis: analysis,
      disclaimer:
        'AI Visual Review Aid Only — Confirm all blood flow grades, blockages, and stent assessments with a qualified Cardiologist.',
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    const safeName = (run.patientName || 'study').replace(/[^a-zA-Z0-9_-]+/g, '_');
    a.href = url;
    a.download = `${safeName}_Run${run.seriesNumber}_AI_Report.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <div className="fixed inset-0 z-50 flex flex-col bg-slate-50 dark:bg-[#07090d]">
      {/* Big Screen Top Header */}
      <header className="flex shrink-0 items-center justify-between border-b border-slate-200 dark:border-slate-800 bg-white dark:bg-[#11151c] px-5 py-3">
        <div className="flex items-center gap-3">
          <Brain className="h-5 w-5 text-cyan-600 dark:text-cyan-400" />
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Full-Screen AI Angiography &amp; Pinpoint Clinical Report
            </h2>
            <p className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
              {run.patientName} · ID {run.patientId} · Run #{run.seriesNumber} (
              {formatCArmAngle(run.primaryAngle, run.secondaryAngle)}) · Frame{' '}
              {frameIndex + 1}/{run.numFrames} · {inferCoronaryTerritory(run)}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onToggleOverlay}
            className={`flex items-center gap-1.5 rounded border px-3 py-1.5 text-xs font-medium ${
              aiOverlayVisible
                ? 'border-cyan-500 bg-cyan-50 dark:bg-cyan-500/15 text-cyan-800 dark:text-cyan-200'
                : 'border-slate-300 dark:border-slate-700 bg-white dark:bg-[#0b0d10] text-slate-600 dark:text-slate-400'
            }`}
          >
            {aiOverlayVisible ? (
              <Eye className="h-3.5 w-3.5" />
            ) : (
              <EyeOff className="h-3.5 w-3.5" />
            )}
            <span>Color FX</span>
          </button>

          <button
            type="button"
            onClick={onToggleFlowVectors}
            className={`flex items-center gap-1.5 rounded border px-3 py-1.5 text-xs font-medium ${
              showFlowVectors && aiOverlayVisible
                ? 'border-cyan-500 bg-cyan-50 dark:bg-cyan-500/15 text-cyan-800 dark:text-cyan-200'
                : 'border-slate-300 dark:border-slate-700 bg-white dark:bg-[#0b0d10] text-slate-600 dark:text-slate-400'
            }`}
          >
            <Navigation className="h-3.5 w-3.5" />
            <span>Flow Stream</span>
          </button>

          <button
            type="button"
            onClick={onTogglePinNumbers}
            className={`flex items-center gap-1.5 rounded border px-2.5 py-1.5 text-xs font-medium ${
              showPinNumbers && aiOverlayVisible
                ? 'border-cyan-500 bg-cyan-50 dark:bg-cyan-500/15 text-cyan-800 dark:text-cyan-200'
                : 'border-slate-300 dark:border-slate-700 bg-white dark:bg-[#0b0d10] text-slate-600 dark:text-slate-400'
            }`}
          >
            <Hash className="h-3.5 w-3.5" />
            <span>Pins</span>
          </button>

          <button
            type="button"
            onClick={handleExportAiReportJson}
            className="flex items-center gap-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-[#0b0d10] px-3 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 hover:border-slate-400 dark:hover:border-slate-500"
          >
            <Download className="h-3.5 w-3.5" />
            <span>Export JSON</span>
          </button>

          <button
            type="button"
            onClick={onClose}
            className="flex items-center gap-1.5 rounded bg-cyan-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-cyan-500"
          >
            <Minimize2 className="h-3.5 w-3.5" />
            <span>Exit Big Screen</span>
          </button>
        </div>
      </header>

      {/* Split Full-Screen Content: Left Annotated X-Ray Canvas + Right Large Report */}
      <div className="flex min-h-0 flex-1 flex-col lg:flex-row">
        {/* Large Annotated X-Ray Viewport (kept diagnostic pure black) */}
        <div
          ref={bigCanvasWrapRef}
          className="relative min-h-[340px] flex-1 border-b border-slate-200 dark:border-slate-800 bg-black lg:border-b-0 lg:border-r"
        >
          <canvas ref={bigCanvasRef} className="block h-full w-full" />
        </div>

        {/* Full-Width Readable Clinical Report Column */}
        <div className="w-full overflow-y-auto bg-slate-50 dark:bg-[#0d1016] p-6 lg:w-[550px] xl:w-[630px]">
          <div className="space-y-5 text-sm">
            <ColorLegendStrip />

            {/* Status Card */}
            <div
              className={`rounded-lg border p-4 ${getOverallStatusStyle(analysis.overallStatus)}`}
            >
              <div className="flex items-center justify-between">
                <span className="font-mono text-xs font-semibold uppercase tracking-wider">
                  Overall Assessment: {analysis.overallStatus}
                </span>
                <span className="font-mono text-[11px] opacity-80">
                  {analysis.analyzedFrameCount
                    ? `${analysis.analyzedFrameCount}/${analysis.totalFrameCount ?? analysis.analyzedFrameCount} frames`
                    : analysis.modelUsed}
                </span>
              </div>
              <p className="mt-2 text-sm leading-relaxed text-slate-900 dark:text-slate-100">
                {analysis.headline}
              </p>
            </div>

            {/* Numbered X-Ray Findings Breakdown */}
            <div>
              <div className="mb-2.5 flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-700 dark:text-slate-300">
                  Numbered Pinpoint Findings — Click to Jump &amp; Focus (
                  {analysis.findings.length})
                </h3>
                {selectedFindingId && (
                  <button
                    type="button"
                    onClick={() => onSelectFinding(null)}
                    className="text-xs font-medium text-cyan-700 dark:text-cyan-400 hover:underline"
                  >
                    Show All Highlights
                  </button>
                )}
              </div>

              <div className="space-y-2.5">
                {analysis.findings.map((f, idx) => {
                  const style = getCategoryStyle(f);
                  const isSelected = selectedFindingId === f.id;
                  const pinNumber = f.indexNumber || idx + 1;
                  return (
                    <button
                      key={f.id}
                      type="button"
                      onClick={() => {
                        onSelectFinding(isSelected ? null : f.id);
                        if (f.frameIndex !== undefined) {
                          onJumpToFrame(f.frameIndex);
                        }
                      }}
                      className={`w-full rounded-lg border p-3.5 text-left transition-colors ${
                        isSelected
                          ? `${style.borderClass} bg-cyan-50/70 dark:bg-[#161e2b]`
                          : 'border-slate-200 dark:border-slate-800 bg-white dark:bg-[#11151c] hover:border-slate-300 dark:hover:border-slate-700'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2.5">
                          <span
                            className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full font-mono text-xs font-bold text-white shadow"
                            style={{ backgroundColor: style.dotColor }}
                          >
                            {pinNumber}
                          </span>
                          <span
                            className={`font-mono text-xs font-semibold uppercase ${style.textClass}`}
                          >
                            {style.statusTag}
                          </span>
                          <span className="text-slate-400 dark:text-slate-500">
                            ·
                          </span>
                          <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                            {f.vesselOrRegion}
                          </span>
                        </div>
                        <div className="flex items-center gap-2">
                          {f.frameIndex !== undefined && (
                            <span className="rounded border border-slate-300 dark:border-slate-700 bg-slate-100 dark:bg-slate-900 px-2 py-0.5 font-mono text-[11px] text-slate-700 dark:text-slate-300">
                              Frame {f.frameIndex + 1}
                            </span>
                          )}
                          {f.estimatedSeverityPct > 0 && (
                            <span className="font-mono text-xs font-semibold text-rose-600 dark:text-rose-400">
                              ~{Math.round(f.estimatedSeverityPct)}% Narrowing
                            </span>
                          )}
                        </div>
                      </div>

                      <div className="mt-2 text-xs font-medium text-slate-800 dark:text-slate-200">
                        {f.label}
                      </div>
                      <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
                        {f.description}
                      </p>
                      <div className="mt-2 flex items-center justify-between font-mono text-[11px] text-slate-500">
                        <span>
                          Status: {f.status} · Pinpoint ({Math.round(f.point?.x ?? 0)},
                          {Math.round(f.point?.y ?? 0)})
                        </span>
                        <span>Confidence: {f.confidence}</span>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Blood Flow & Stent Cards Side-by-Side */}
            <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2">
              <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#11151c] p-4">
                <div className="text-xs font-semibold uppercase tracking-wider text-cyan-700 dark:text-cyan-400">
                  Blood Flow &amp; Perfusion
                </div>
                <div className="mt-1.5 font-mono text-xs font-semibold text-slate-900 dark:text-slate-100">
                  {analysis.bloodFlowAssessment.timiFlowGrade}
                </div>
                <p className="mt-2 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                  {analysis.bloodFlowAssessment.flowSummary}
                </p>
              </div>

              <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#11151c] p-4">
                <div className="text-xs font-semibold uppercase tracking-wider text-amber-700 dark:text-amber-400">
                  Stent &amp; Hardware Check
                </div>
                <div
                  className={`mt-1.5 font-mono text-xs font-semibold ${
                    analysis.stentAssessment.stentDetected
                      ? 'text-amber-600 dark:text-amber-300'
                      : 'text-slate-500 dark:text-slate-400'
                  }`}
                >
                  {analysis.stentAssessment.stentDetected
                    ? 'STENT DETECTED'
                    : 'NO STENT VISUALIZED'}
                </div>
                <p className="mt-2 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                  {analysis.stentAssessment.stentSummary}
                </p>
              </div>
            </div>

            {/* Key Findings & Clinical Recommendations */}
            <div className="space-y-3 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#11151c] p-4">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-900 dark:text-slate-200">
                Clinical Report Summary
              </h3>

              {analysis.clinicalReportSummary.keyFindings.length > 0 && (
                <ul className="space-y-1.5 text-xs text-slate-700 dark:text-slate-200">
                  {analysis.clinicalReportSummary.keyFindings.map((kf, i) => (
                    <li key={i} className="flex items-start gap-2">
                      <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-cyan-600 dark:text-cyan-400" />
                      <span className="leading-relaxed">{kf}</span>
                    </li>
                  ))}
                </ul>
              )}

              {analysis.clinicalReportSummary.recommendations.length > 0 && (
                <div className="border-t border-slate-200 dark:border-slate-800 pt-3">
                  <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                    Suggested Clinical Review Steps
                  </div>
                  <ul className="space-y-1.5 text-xs text-slate-700 dark:text-slate-300">
                    {analysis.clinicalReportSummary.recommendations.map(
                      (rec, i) => (
                        <li key={i} className="flex items-start gap-2">
                          <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
                          <span className="leading-relaxed">{rec}</span>
                        </li>
                      )
                    )}
                  </ul>
                </div>
              )}
            </div>

            <div className="flex items-start gap-2.5 rounded-lg border border-amber-300 dark:border-amber-500/30 bg-amber-50 dark:bg-amber-500/10 p-3 text-xs leading-relaxed text-amber-900 dark:text-amber-200">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
              <span>
                AI Visual Review Aid Only — Confirm all blood flow grades,
                blockages, and stent assessments with a qualified Cardiologist.
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

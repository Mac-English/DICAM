import React, { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  Film,
  Grid,
  Play,
  Trash2,
  X,
} from 'lucide-react';
import {
  classifyStenosisSeverity,
  detectStentBoostRuns,
  exportQcaReportJson,
  formatCArmAngle,
  inferCoronaryTerritory,
} from '../qcaTools';
import type {
  CoronaryVessel,
  DicomRun,
  ExportProgressState,
  PendingQcaDraft,
  QcaMeasurement,
  VideoExportOptions,
  VideoExportScope,
  VideoResolution,
} from '../types/dicom';

const VESSEL_OPTIONS: CoronaryVessel[] = [
  'LAD',
  'LCx',
  'RCA',
  'LMCA',
  'Diagonal',
  'OM',
  'Stent Site',
  'Other',
];

interface AllRunsGridModalProps {
  runs: DicomRun[];
  activeRunId: string | null;
  onSelectRun: (runId: string) => void;
  onClose: () => void;
}

export const AllRunsGridModal: React.FC<AllRunsGridModalProps> = ({
  runs,
  activeRunId,
  onSelectRun,
  onClose,
}) => {
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/60 dark:bg-black/80 p-6"
      onClick={onClose}
    >
      <div
        className="flex max-h-[88vh] w-full max-w-6xl flex-col rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#11151c] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-slate-200 dark:border-slate-800 px-5 py-3.5">
          <div className="flex items-center gap-2.5">
            <Grid className="h-4 w-4 text-cyan-600 dark:text-cyan-400" />
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              All Runs Overview ({runs.length} Series)
            </h2>
          </div>
          <button
            onClick={onClose}
            className="rounded p-1.5 text-slate-500 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-slate-100"
            aria-label="Close grid modal"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="grid grid-cols-2 gap-3 overflow-y-auto p-5 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5">
          {runs.map((run) => {
            const isActive = run.id === activeRunId;
            const cArm = formatCArmAngle(run.primaryAngle, run.secondaryAngle);
            const catColor =
              run.category === 'STENT'
                ? 'text-amber-400'
                : run.category === 'ECG'
                  ? 'text-emerald-400'
                  : run.category === 'FLUORO'
                    ? 'text-slate-300'
                    : 'text-cyan-400';

            return (
              <button
                key={run.id}
                onClick={() => {
                  onSelectRun(run.id);
                  onClose();
                }}
                className={`group flex flex-col overflow-hidden rounded-md border text-left transition-colors ${
                  isActive
                    ? 'border-cyan-500 bg-cyan-50 dark:bg-cyan-950/20'
                    : 'border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] hover:border-slate-400 dark:hover:border-slate-600'
                }`}
              >
                <div className="relative aspect-square w-full bg-black">
                  {run.thumbnailDataUrl ? (
                    <img
                      src={run.thumbnailDataUrl}
                      alt={`Run ${run.seriesNumber}`}
                      className="h-full w-full object-contain"
                    />
                  ) : (
                    <div className="flex h-full w-full items-center justify-center font-mono text-xs text-slate-500">
                      NO PREVIEW
                    </div>
                  )}
                  <div className="absolute left-1.5 top-1.5 rounded bg-black/75 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-slate-200">
                    #{run.seriesNumber}
                  </div>
                  <div
                    className={`absolute right-1.5 top-1.5 rounded bg-black/75 px-1.5 py-0.5 font-mono text-[10px] font-semibold ${catColor}`}
                  >
                    {run.category}
                  </div>
                </div>

                <div className="flex flex-col gap-0.5 p-2.5">
                  <div className="truncate text-xs font-medium text-slate-900 dark:text-slate-100">
                    {cArm !== 'N/A' ? cArm : run.seriesDescription}
                  </div>
                  <div className="truncate text-[11px] text-slate-500 dark:text-slate-400">
                    {run.seriesDescription}
                  </div>
                  <div className="font-mono text-[10.5px] text-slate-500">
                    {run.numFrames} fr · {run.fps} fps
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};

interface QcaConfirmModalProps {
  draft: PendingQcaDraft;
  run: DicomRun;
  onConfirm: (vessel: CoronaryVessel, note: string) => void;
  onCancel: () => void;
}

export const QcaConfirmModal: React.FC<QcaConfirmModalProps> = ({
  draft,
  run,
  onConfirm,
  onCancel,
}) => {
  const [vessel, setVessel] = useState<CoronaryVessel>('LAD');
  const [note, setNote] = useState('');
  const { severity, recommendation, badgeTextClass } = classifyStenosisSeverity(
    draft.stenosisPct
  );
  const unit = draft.isCalibrated ? 'mm' : 'px';

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/60 dark:bg-black/75 p-4">
      <div className="w-full max-w-md rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#11151c] shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-200 dark:border-slate-800 px-5 py-3.5">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Save QCA Stenosis Measurement
          </h2>
          <button
            onClick={onCancel}
            className="rounded p-1 text-slate-500 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-4 p-5">
          <div className="grid grid-cols-3 gap-2 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] p-3">
            <div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400">
                Reference (RVD)
              </div>
              <div className="font-mono text-sm font-semibold text-cyan-700 dark:text-cyan-400">
                {draft.rvdMm.toFixed(2)} {unit}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400">
                Minimal (MLD)
              </div>
              <div className="font-mono text-sm font-semibold text-slate-900 dark:text-slate-100">
                {draft.mldMm.toFixed(2)} {unit}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400">
                Stenosis %
              </div>
              <div className={`font-mono text-sm font-semibold ${badgeTextClass}`}>
                {Math.round(draft.stenosisPct)}% ({severity})
              </div>
            </div>
          </div>

          <div className="rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] px-3 py-2 text-xs text-slate-700 dark:text-slate-300">
            <span className={`font-semibold ${badgeTextClass}`}>{severity}: </span>
            {recommendation}
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
              Coronary Vessel / Territory
            </label>
            <div className="grid grid-cols-4 gap-1.5">
              {VESSEL_OPTIONS.map((opt) => (
                <button
                  key={opt}
                  type="button"
                  onClick={() => setVessel(opt)}
                  className={`rounded border px-2 py-1.5 text-xs font-medium transition-colors ${
                    vessel === opt
                      ? 'border-cyan-500 bg-cyan-50 dark:bg-cyan-500/15 text-cyan-700 dark:text-cyan-300'
                      : 'border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-700'
                  }`}
                >
                  {opt}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
              Clinical / Stent Evaluation Note (Optional)
            </label>
            <input
              type="text"
              value={note}
              onChange={(e) => setNote(e.target.value)}
              placeholder={`e.g. Proximal lesion · Run #${run.seriesNumber}`}
              className="w-full rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-[#0b0d10] px-3 py-2 text-xs text-slate-900 dark:text-slate-100 placeholder:text-slate-400 dark:placeholder:text-slate-600 focus:border-cyan-500 focus:outline-none"
            />
          </div>

          <p className="text-[11px] leading-relaxed text-amber-700 dark:text-amber-300/80">
            Visual / QCA Review Aid Only — Confirm all stenosis % &amp; stent decisions
            with a qualified Cardiologist.
          </p>
        </div>

        <div className="flex items-center justify-end gap-2 border-t border-slate-200 dark:border-slate-800 px-5 py-3">
          <button
            onClick={onCancel}
            className="rounded border border-slate-300 dark:border-slate-700 px-3.5 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
          >
            Discard
          </button>
          <button
            onClick={() => onConfirm(vessel, note.trim())}
            className="rounded bg-cyan-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-cyan-500"
          >
            Save QCA Finding
          </button>
        </div>
      </div>
    </div>
  );
};

interface ReportModalProps {
  runs: DicomRun[];
  findings: QcaMeasurement[];
  patientName: string;
  patientId: string;
  studyDescription: string;
  onJumpToFinding: (runId: string, frameIndex: number) => void;
  onJumpToRun: (runId: string) => void;
  onDeleteFinding: (id: string) => void;
  onClose: () => void;
}

export const ReportModal: React.FC<ReportModalProps> = ({
  runs,
  findings,
  patientName,
  patientId,
  studyDescription,
  onJumpToFinding,
  onJumpToRun,
  onDeleteFinding,
  onClose,
}) => {
  const stentRuns = detectStentBoostRuns(runs);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/60 dark:bg-black/80 p-5"
      onClick={onClose}
    >
      <div
        className="flex max-h-[88vh] w-full max-w-3xl flex-col rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#11151c] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-slate-200 dark:border-slate-800 px-5 py-3.5">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              QCA Blockage &amp; StentBoost Review Report
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              {patientName} · ID: {patientId} · {studyDescription}
            </p>
          </div>
          <button
            onClick={onClose}
            className="rounded p-1.5 text-slate-500 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-5 overflow-y-auto p-5">
          {/* Disclaimer */}
          <div className="flex items-start gap-2.5 rounded-md border border-amber-300 dark:border-amber-500/30 bg-amber-50 dark:bg-amber-500/10 p-3 text-xs text-amber-900 dark:text-amber-200">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
            <span>
              <strong>Medical Disclaimer:</strong> Visual / QCA Review Aid Only —
              Confirm all stenosis % &amp; stent decisions with a qualified
              Cardiologist. Measurements rely on DICOM calibration tags when
              present.
            </span>
          </div>

          {/* Detected StentBoost Runs */}
          <div>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-amber-700 dark:text-amber-400">
              Detected StentBoost / Stent Runs ({stentRuns.length})
            </h3>
            {stentRuns.length === 0 ? (
              <div className="rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] px-3.5 py-3 text-xs text-slate-500">
                No dedicated StentBoost runs detected automatically in this patient
                study.
              </div>
            ) : (
              <div className="divide-y divide-slate-200 dark:divide-slate-800 rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10]">
                {stentRuns.map((sr) => (
                  <div
                    key={sr.id}
                    className="flex items-center justify-between px-3.5 py-2.5 text-xs"
                  >
                    <div>
                      <div className="font-medium text-slate-900 dark:text-slate-100">
                        Run #{sr.seriesNumber} · {sr.seriesDescription}
                      </div>
                      <div className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                        {formatCArmAngle(sr.primaryAngle, sr.secondaryAngle)} ·{' '}
                        {sr.numFrames} frames @ {sr.fps} fps
                      </div>
                    </div>
                    <button
                      onClick={() => {
                        onJumpToRun(sr.id);
                        onClose();
                      }}
                      className="flex items-center gap-1.5 rounded border border-amber-400 dark:border-amber-500/40 bg-amber-50 dark:bg-amber-500/10 px-2.5 py-1 text-xs font-medium text-amber-700 dark:text-amber-300 hover:bg-amber-100 dark:hover:bg-amber-500/20"
                    >
                      <Play className="h-3 w-3" />
                      Inspect
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Saved QCA Blockage Points */}
          <div>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-cyan-700 dark:text-cyan-400">
              Recorded QCA Stenosis Findings ({findings.length})
            </h3>
            {findings.length === 0 ? (
              <div className="rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] px-3.5 py-4 text-xs text-slate-500">
                No QCA measurements saved yet. Select the{' '}
                <strong>QCA Stenosis %</strong> tool from the toolbar, drag across a
                normal reference segment (RVD), then drag across the narrowest lumen
                (MLD).
              </div>
            ) : (
              <div className="divide-y divide-slate-200 dark:divide-slate-800 rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10]">
                {findings.map((q) => {
                  const { badgeTextClass } = classifyStenosisSeverity(q.stenosisPct);
                  const unit = q.isCalibrated ? 'mm' : 'px';
                  return (
                    <div
                      key={q.id}
                      className="flex flex-wrap items-center justify-between gap-3 px-3.5 py-3 text-xs"
                    >
                      <div className="min-w-0 flex-1 space-y-0.5">
                        <div className="flex items-center gap-2">
                          <span className="font-semibold text-slate-900 dark:text-slate-100">
                            {q.vessel}
                          </span>
                          <span className={`font-mono font-semibold ${badgeTextClass}`}>
                            {Math.round(q.stenosisPct)}% ({q.severity})
                          </span>
                          <span className="font-mono text-slate-500 dark:text-slate-400">
                            · Run #{q.seriesNumber} Fr {q.frameIndex + 1} · {q.cArmLabel}
                          </span>
                        </div>
                        <div className="font-mono text-[11px] text-slate-700 dark:text-slate-300">
                          RVD {q.rvdMm.toFixed(2)} {unit} → MLD {q.mldMm.toFixed(2)}{' '}
                          {unit} · {q.recommendation}
                        </div>
                        {q.note && (
                          <div className="text-[11px] text-slate-500 dark:text-slate-400">
                            Note: {q.note}
                          </div>
                        )}
                      </div>

                      <div className="flex items-center gap-1.5">
                        <button
                          onClick={() => {
                            onJumpToFinding(q.runId, q.frameIndex);
                            onClose();
                          }}
                          className="rounded border border-slate-300 dark:border-slate-700 px-2.5 py-1 text-xs font-medium text-slate-700 dark:text-slate-200 hover:border-cyan-500 hover:text-cyan-700 dark:hover:text-cyan-300"
                        >
                          Jump
                        </button>
                        <button
                          onClick={() => onDeleteFinding(q.id)}
                          className="rounded border border-slate-200 dark:border-slate-800 p-1.5 text-slate-500 hover:border-rose-400 dark:hover:border-rose-500/40 hover:text-rose-600 dark:hover:text-rose-400"
                          title="Delete QCA finding"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        <div className="flex items-center justify-between border-t border-slate-200 dark:border-slate-800 px-5 py-3">
          <span className="font-mono text-[11px] text-slate-500">
            Saved locally in browser storage
          </span>
          <div className="flex items-center gap-2">
            <button
              onClick={() =>
                exportQcaReportJson(
                  patientName,
                  patientId,
                  studyDescription,
                  findings,
                  stentRuns
                )
              }
              className="flex items-center gap-1.5 rounded border border-slate-300 dark:border-slate-700 bg-slate-100 dark:bg-slate-800/70 px-3.5 py-1.5 text-xs font-medium text-slate-800 dark:text-slate-100 hover:bg-slate-200 dark:hover:bg-slate-700"
            >
              <Download className="h-3.5 w-3.5" />
              Export JSON Report
            </button>
            <button
              onClick={onClose}
              className="rounded bg-cyan-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-cyan-500"
            >
              Done
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

interface VideoExportModalProps {
  allRunsCount: number;
  cineStentCount: number;
  filteredCount: number;
  activeRun: DicomRun | null;
  qcaCount: number;
  progress: ExportProgressState;
  onStartExport: (options: VideoExportOptions) => void;
  onCancelExport: () => void;
  onClose: () => void;
}

export const VideoExportModal: React.FC<VideoExportModalProps> = ({
  allRunsCount,
  cineStentCount,
  filteredCount,
  activeRun,
  qcaCount,
  progress,
  onStartExport,
  onCancelExport,
  onClose,
}) => {
  const [scope, setScope] = useState<VideoExportScope>('all');
  const [resolution, setResolution] = useState<VideoResolution>(768);
  const [includeHud, setIncludeHud] = useState(true);
  const [includeSlates, setIncludeSlates] = useState(true);
  const [highlightQca, setHighlightQca] = useState(true);
  const [applyDsa, setApplyDsa] = useState(false);
  const [applyCurrentWl, setApplyCurrentWl] = useState(true);

  const scopes: { id: VideoExportScope; label: string; sub: string }[] = [
    { id: 'all', label: 'All Runs Combined', sub: `${allRunsCount} runs` },
    {
      id: 'cine_stent',
      label: 'Cine & StentBoost Only',
      sub: `${cineStentCount} runs`,
    },
    { id: 'filtered', label: 'Current Filter', sub: `${filteredCount} runs` },
    {
      id: 'current',
      label: 'Current Run Only',
      sub: activeRun ? `Run #${activeRun.seriesNumber}` : 'None',
    },
  ];

  const resolutions: VideoResolution[] = [512, 768, 1024];

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/60 dark:bg-black/80 p-4"
      onClick={() => !progress.active && onClose()}
    >
      <div
        className="w-full max-w-lg rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#11151c] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-slate-200 dark:border-slate-800 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Film className="h-4 w-4 text-cyan-600 dark:text-cyan-400" />
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Export Combined Study Video (30 fps MP4)
            </h2>
          </div>
          {!progress.active && (
            <button
              onClick={onClose}
              className="rounded p-1 text-slate-500 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-slate-100"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>

        <div className="space-y-4 p-5 text-xs">
          <div>
            <div className="mb-1.5 font-medium text-slate-700 dark:text-slate-300">
              Export Scope
            </div>
            <div className="grid grid-cols-2 gap-2">
              {scopes.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  disabled={progress.active}
                  onClick={() => setScope(s.id)}
                  className={`flex items-center justify-between rounded border px-3 py-2 text-left transition-colors ${
                    scope === s.id
                      ? 'border-cyan-500 bg-cyan-50 dark:bg-cyan-500/15 text-cyan-800 dark:text-cyan-200'
                      : 'border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-700'
                  }`}
                >
                  <span className="font-medium">{s.label}</span>
                  <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                    {s.sub}
                  </span>
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="mb-1.5 font-medium text-slate-700 dark:text-slate-300">
              Resolution
            </div>
            <div className="grid grid-cols-3 gap-2">
              {resolutions.map((res) => (
                <button
                  key={res}
                  type="button"
                  disabled={progress.active}
                  onClick={() => setResolution(res)}
                  className={`rounded border py-1.5 font-mono text-xs font-medium transition-colors ${
                    resolution === res
                      ? 'border-cyan-500 bg-cyan-50 dark:bg-cyan-500/15 text-cyan-800 dark:text-cyan-200'
                      : 'border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-700'
                  }`}
                >
                  {res}×{res}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-2 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] p-3">
            <label className="flex cursor-pointer items-center gap-2.5 text-slate-800 dark:text-slate-200">
              <input
                type="checkbox"
                checked={includeHud}
                disabled={progress.active}
                onChange={(e) => setIncludeHud(e.target.checked)}
                className="accent-cyan-600 dark:accent-cyan-500"
              />
              <span>Include 4-Corner Hospital HUD &amp; Calibrated Scale Bar</span>
            </label>
            <label className="flex cursor-pointer items-center gap-2.5 text-slate-800 dark:text-slate-200">
              <input
                type="checkbox"
                checked={includeSlates}
                disabled={progress.active}
                onChange={(e) => setIncludeSlates(e.target.checked)}
                className="accent-cyan-600 dark:accent-cyan-500"
              />
              <span>
                Include Opening Summary Slate (2.0s) &amp; Per-Run Explanatory Slates
                (0.8s)
              </span>
            </label>
            <label className="flex cursor-pointer items-center gap-2.5 text-slate-800 dark:text-slate-200">
              <input
                type="checkbox"
                checked={highlightQca}
                disabled={progress.active}
                onChange={(e) => setHighlightQca(e.target.checked)}
                className="accent-cyan-600 dark:accent-cyan-500"
              />
              <span>
                Highlight QCA Blockage Points &amp; % ({qcaCount} saved)
              </span>
            </label>
            <label className="flex cursor-pointer items-center gap-2.5 text-slate-800 dark:text-slate-200">
              <input
                type="checkbox"
                checked={applyDsa}
                disabled={progress.active}
                onChange={(e) => setApplyDsa(e.target.checked)}
                className="accent-cyan-600 dark:accent-cyan-500"
              />
              <span>Apply DSA Vessel Enhancement Subtraction</span>
            </label>
            <label className="flex cursor-pointer items-center gap-2.5 text-slate-800 dark:text-slate-200">
              <input
                type="checkbox"
                checked={applyCurrentWl}
                disabled={progress.active}
                onChange={(e) => setApplyCurrentWl(e.target.checked)}
                className="accent-cyan-600 dark:accent-cyan-500"
              />
              <span>Apply Current Window/Level &amp; Polarity Settings</span>
            </label>
          </div>

          <div className="text-[11px] text-slate-500 dark:text-slate-400">
            Timing: 15 fps cine frames repeat 2× and 30 fps StentBoost frames repeat 1×
            inside a 30 fps MP4 stream so every run plays at true acquisition speed.
            {activeRun && (
              <span className="ml-1 text-slate-500">
                Active territory: {inferCoronaryTerritory(activeRun)}
              </span>
            )}
          </div>

          {progress.active && (
            <div className="space-y-1.5 rounded-md border border-cyan-500/30 bg-cyan-50 dark:bg-cyan-950/20 p-3">
              <div className="flex items-center justify-between font-mono text-[11px] text-cyan-700 dark:text-cyan-300">
                <span>{progress.statusText}</span>
                <span>{progress.percent}%</span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                <div
                  className="h-full bg-cyan-500 transition-all duration-150"
                  style={{ width: `${progress.percent}%` }}
                />
              </div>
            </div>
          )}
        </div>

        <div className="flex items-center justify-end gap-2 border-t border-slate-200 dark:border-slate-800 px-5 py-3">
          {progress.active ? (
            <button
              onClick={onCancelExport}
              className="rounded border border-rose-400 dark:border-rose-500/50 bg-rose-50 dark:bg-rose-500/15 px-4 py-1.5 text-xs font-semibold text-rose-700 dark:text-rose-300 hover:bg-rose-100 dark:hover:bg-rose-500/25"
            >
              Cancel Export
            </button>
          ) : (
            <>
              <button
                onClick={onClose}
                className="rounded border border-slate-300 dark:border-slate-700 px-3.5 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                Close
              </button>
              <button
                onClick={() =>
                  onStartExport({
                    scope,
                    resolution,
                    includeHud,
                    includeSlates,
                    highlightQca,
                    applyDsa,
                    applyCurrentWl,
                  })
                }
                className="flex items-center gap-1.5 rounded bg-cyan-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-cyan-500"
              >
                <CheckCircle2 className="h-3.5 w-3.5" />
                Generate Video
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
};

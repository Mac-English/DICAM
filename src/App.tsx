import React, {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import {
  Activity,
  Brain,
  Camera,
  ChevronLeft,
  ChevronRight,
  Contrast,
  Crosshair,
  Eye,
  EyeOff,
  FileBarChart2,
  Film,
  FolderOpen,
  Grid,
  Hand,
  ImageDown,
  Layers,
  Maximize2,
  Menu,
  Moon,
  Palette,
  PanelLeftClose,
  PanelLeftOpen,
  Pause,
  Play,
  RotateCcw,
  Ruler,
  SkipBack,
  SkipForward,
  Sparkles,
  Square,
  Sun,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import {
  fetchAiProviders,
  runGeminiAllFramesAnalysis,
  runGeminiAngiographyAnalysis,
} from './aiAnalyzer';
import {
  ActiveDraftOverlay,
  clearFrameRenderCache,
  computeImageTransform,
  ImageTransform,
  renderViewportScene,
  screenToImagePoint,
} from './canvasRenderer';
import {
  AiAnalysisPanel,
  AiBigScreenModal,
} from './components/AiAnalysisPanel';
import {
  AllRunsGridModal,
  QcaConfirmModal,
  ReportModal,
  VideoExportModal,
} from './components/WorkstationModals';
import {
  collectFilesFromDrop,
  decodeRunFrame,
  ensureDsaBackground,
  findPeakContrastFrame,
  parseDicomFiles,
  preloadAllFramesForRun,
} from './dicomLoader';
import {
  computeDiameterStenosis,
  formatCArmAngle,
  loadAllQcaFindings,
  measureDistanceMm,
  saveAllQcaFindings,
} from './qcaTools';
import type {
  AiProviderId,
  AiProviderInfo,
  AiRunAnalysis,
  ColorMapPreset,
  CoronaryVessel,
  DicomPatientInfo,
  DicomRun,
  ExportProgressState,
  PendingQcaDraft,
  Point2D,
  QcaMeasurement,
  RulerMeasurement,
  SidebarFilter,
  ToolMode,
  VideoExportOptions,
  ViewportState,
  WlPresetName,
} from './types/dicom';
import {
  exportRunGif,
  exportStudyVideo,
  saveFramePng,
} from './videoExporter';

const SPEED_OPTIONS = [0.25, 0.5, 1.0, 1.5, 2.0];

function getInitialViewportForRun(run: DicomRun | null): ViewportState {
  if (!run) {
    return {
      zoom: 1.0,
      panX: 0,
      panY: 0,
      windowCenter: 127,
      windowWidth: 255,
      invert: false,
      shutterEnabled: true,
      dsaEnabled: false,
      hudVisible: true,
      colorMap: 'organ_color',
      futuristicHologram: false,
      sharpen: true,
    };
  }
  return {
    zoom: 1.0,
    panX: 0,
    panY: 0,
    windowCenter: run.prWindowCenter ?? run.defaultWindowCenter,
    windowWidth: run.prWindowWidth ?? run.defaultWindowWidth,
    invert: false,
    shutterEnabled: true,
    dsaEnabled: false,
    hudVisible: true,
    colorMap: 'organ_color',
    futuristicHologram: false,
    sharpen: true,
  };
}

export default function App() {
  // Study / Patient / Runs State
  const [allRuns, setAllRuns] = useState<DicomRun[]>([]);
  const [patients, setPatients] = useState<DicomPatientInfo[]>([]);
  const [activePatientKey, setActivePatientKey] = useState<string>('');
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [sidebarFilter, setSidebarFilter] = useState<SidebarFilter>('ALL');

  // Loading & Background Preload State
  const [isScanning, setIsScanning] = useState(false);
  const [scanProgress, setScanProgress] = useState<{
    parsed: number;
    total: number;
  } | null>(null);
  const [loadNotice, setLoadNotice] = useState<string | null>(null);
  const [preloadedCount, setPreloadedCount] = useState(0);
  const [isDraggingOver, setIsDraggingOver] = useState(false);

  // Playback State
  const [frameIndex, setFrameIndex] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playAllRuns, setPlayAllRuns] = useState(false);
  const [speedMultiplier, setSpeedMultiplier] = useState(1.0);

  // Viewport & Tools State
  const [toolMode, setToolMode] = useState<ToolMode>('wl');
  const [activePreset, setActivePreset] = useState<WlPresetName>('default');
  const [viewport, setViewport] = useState<ViewportState>(() =>
    getInitialViewportForRun(null)
  );
  const [isDsaComputing, setIsDsaComputing] = useState(false);

  // Measurements & QCA
  const [rulers, setRulers] = useState<RulerMeasurement[]>([]);
  const [qcaFindings, setQcaFindings] = useState<QcaMeasurement[]>(() =>
    loadAllQcaFindings()
  );
  const [qcaStep1, setQcaStep1] = useState<{
    runId: string;
    frameIndex: number;
    p1: Point2D;
    p2: Point2D;
    rvdMm: number;
  } | null>(null);
  const [pendingQcaDraft, setPendingQcaDraft] =
    useState<PendingQcaDraft | null>(null);
  const [activeDraftOverlay, setActiveDraftOverlay] =
    useState<ActiveDraftOverlay | null>(null);

  // Modals & Exports
  const [showGridModal, setShowGridModal] = useState(false);
  const [showReportModal, setShowReportModal] = useState(false);
  const [showVideoModal, setShowVideoModal] = useState(false);
  const [exportProgress, setExportProgress] = useState<ExportProgressState>({
    active: false,
    mode: 'video',
    percent: 0,
    statusText: '',
  });
  const exportAbortRef = useRef<AbortController | null>(null);

  // Multi-Provider AI Angiography & Flow Analysis State
  const [aiDrawerOpen, setAiDrawerOpen] = useState(false);
  const [aiProviders, setAiProviders] = useState<AiProviderInfo[]>([]);
  const [selectedAiProvider, setSelectedAiProvider] =
    useState<AiProviderId>('gemini');
  const [aiAnalysesByRun, setAiAnalysesByRun] = useState<
    Record<string, AiRunAnalysis>
  >({});
  const [aiLoading, setAiLoading] = useState(false);
  const [aiAllFramesProgress, setAiAllFramesProgress] = useState<{
    active: boolean;
    done: number;
    total: number;
  } | null>(null);
  const aiAbortRef = useRef<AbortController | null>(null);
  const [aiError, setAiError] = useState<string | null>(null);
  const [aiOverlayVisible, setAiOverlayVisible] = useState(true);
  const [showFlowVectors, setShowFlowVectors] = useState(true);
  const [showPinNumbers, setShowPinNumbers] = useState(false);
  const [selectedAiFindingId, setSelectedAiFindingId] = useState<string | null>(
    null
  );
  const [showAiBigScreen, setShowAiBigScreen] = useState(false);

  useEffect(() => {
    fetchAiProviders().then((list) => {
      if (list.length > 0) setAiProviders(list);
    });
  }, []);

  // Collapsible Layout Panels & Workstation Theme (Light / Dark)
  const [sidebarCollapsed, setSidebarCollapsed] = useState(() => {
    return typeof window !== 'undefined' && window.innerWidth < 768;
  });
  const [toolbarCollapsed, setToolbarCollapsed] = useState(false);
  const [theme, setTheme] = useState<'dark' | 'light'>(() => {
    try {
      return localStorage.getItem('cardiopacs_theme') === 'light' ? 'light' : 'dark';
    } catch {
      return 'dark';
    }
  });

  useEffect(() => {
    document.documentElement.classList.toggle('dark', theme === 'dark');
    try {
      localStorage.setItem('cardiopacs_theme', theme);
    } catch {
      // Ignore storage quota errors
    }
  }, [theme]);

  // Refs for Canvas, Inputs, Playback & Pointer Dragging
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const viewportWrapRef = useRef<HTMLDivElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const filesInputRef = useRef<HTMLInputElement | null>(null);
  const lastTransformRef = useRef<ImageTransform | null>(null);
  const dragStateRef = useRef<{
    type: 'wl' | 'pan' | 'ruler' | 'qca_rvd' | 'qca_mld';
    startScreenX: number;
    startScreenY: number;
    startWc: number;
    startWw: number;
    startPanX: number;
    startPanY: number;
    startImagePt: Point2D;
  } | null>(null);

  // Derived collections for current patient
  const patientRuns = useMemo(() => {
    if (!activePatientKey) return allRuns;
    return allRuns.filter((r) => r.patientKey === activePatientKey);
  }, [allRuns, activePatientKey]);

  const filteredRuns = useMemo(() => {
    if (sidebarFilter === 'CINE_STENT') {
      return patientRuns.filter(
        (r) => r.category === 'CINE' || r.category === 'STENT'
      );
    }
    if (sidebarFilter === 'FLUORO') {
      return patientRuns.filter((r) => r.category === 'FLUORO');
    }
    return patientRuns;
  }, [patientRuns, sidebarFilter]);

  const activeRun = useMemo(() => {
    if (!activeRunId) return null;
    return patientRuns.find((r) => r.id === activeRunId) || null;
  }, [patientRuns, activeRunId]);

  const activePatientInfo = useMemo(() => {
    if (activeRun) {
      return {
        patientKey: activeRun.patientKey,
        patientName: activeRun.patientName,
        patientId: activeRun.patientId,
        patientSex: activeRun.patientSex,
        studyDate: activeRun.acquisitionDate || activeRun.studyDate,
        studyDescription: activeRun.studyDescription,
        institutionName: activeRun.institutionName,
        departmentName: activeRun.departmentName,
      };
    }
    return patients.find((p) => p.patientKey === activePatientKey) || null;
  }, [activeRun, patients, activePatientKey]);

  const studyFindings = useMemo(() => {
    const runIds = new Set(patientRuns.map((r) => r.id));
    const studyUids = new Set(patientRuns.map((r) => r.studyInstanceUid));
    return qcaFindings.filter(
      (q) => runIds.has(q.runId) || studyUids.has(q.studyKey)
    );
  }, [qcaFindings, patientRuns]);

  // Persist QCA findings to localStorage
  useEffect(() => {
    saveAllQcaFindings(qcaFindings);
  }, [qcaFindings]);

  // Select a run and reset/preserve viewport settings cleanly
  const selectRun = useCallback(
    (runId: string, targetFrame = 0, preserveToggleState = true) => {
      const next = allRuns.find((r) => r.id === runId);
      if (!next) return;
      setActiveRunId(next.id);
      setFrameIndex(Math.max(0, Math.min(targetFrame, next.numFrames - 1)));
      setQcaStep1(null);
      setActiveDraftOverlay(null);
      setActivePreset('default');
      setViewport((prev) => ({
        zoom: 1.0,
        panX: 0,
        panY: 0,
        windowCenter: next.prWindowCenter ?? next.defaultWindowCenter,
        windowWidth: next.prWindowWidth ?? next.defaultWindowWidth,
        invert: preserveToggleState ? prev.invert : false,
        shutterEnabled: preserveToggleState ? prev.shutterEnabled : true,
        dsaEnabled:
          preserveToggleState && prev.dsaEnabled && next.numFrames > 1 && next.samplesPerPixel === 1
            ? prev.dsaEnabled
            : false,
        hudVisible: preserveToggleState ? prev.hudVisible : true,
        colorMap: preserveToggleState ? prev.colorMap : 'organ_color',
        futuristicHologram: preserveToggleState ? prev.futuristicHologram : false,
        sharpen: preserveToggleState ? prev.sharpen : true,
      }));
    },
    [allRuns]
  );

  // Switch patient in multi-patient study folders
  const handleSelectPatient = useCallback(
    (patientKey: string) => {
      setActivePatientKey(patientKey);
      setIsPlaying(false);
      const firstRun = allRuns.find((r) => r.patientKey === patientKey);
      if (firstRun) {
        selectRun(firstRun.id, 0, false);
      } else {
        setActiveRunId(null);
      }
    },
    [allRuns, selectRun]
  );

  // Load files from folder picker, multi-file picker, or drop
  const ingestFiles = useCallback(async (files: File[]) => {
    if (files.length === 0) return;
    setIsScanning(true);
    setIsPlaying(false);
    setLoadNotice(null);
    setScanProgress({ parsed: 0, total: files.length });
    clearFrameRenderCache();

    try {
      const { runs, patients: foundPatients, ignoredCount } =
        await parseDicomFiles(files, (parsed, total) => {
          setScanProgress({ parsed, total });
        });

      if (runs.length === 0) {
        setLoadNotice(
          `No valid DICOM imaging or waveform files found (${files.length} files scanned).`
        );
        setIsScanning(false);
        setScanProgress(null);
        return;
      }

      setAllRuns(runs);
      setPatients(foundPatients);
      const firstPatientKey = foundPatients[0]?.patientKey || runs[0].patientKey;
      setActivePatientKey(firstPatientKey);

      const firstPatientRuns = runs.filter(
        (r) => r.patientKey === firstPatientKey
      );
      const firstCine =
        firstPatientRuns.find((r) => r.category === 'CINE' || r.category === 'STENT') ||
        firstPatientRuns[0];

      setSidebarFilter('ALL');
      setRulers([]);
      setQcaStep1(null);
      setPendingQcaDraft(null);
      setPreloadedCount(firstPatientRuns.filter((r) => r.isPreloaded).length);

      if (firstCine) {
        setActiveRunId(firstCine.id);
        setFrameIndex(0);
        setViewport(getInitialViewportForRun(firstCine));
        if (firstCine.numFrames > 1) {
          setIsPlaying(true);
        }
      }

      if (ignoredCount > 0) {
        setLoadNotice(
          `Loaded ${runs.length} DICOM series (${ignoredCount} non-DICOM files skipped).`
        );
      }
    } catch (err) {
      setLoadNotice(
        err instanceof Error ? err.message : 'Failed to parse DICOM folder.'
      );
    } finally {
      setIsScanning(false);
      setScanProgress(null);
    }
  }, []);

  // Background preloader across patientRuns so cine switching is instant
  useEffect(() => {
    if (patientRuns.length === 0) {
      setPreloadedCount(0);
      return;
    }

    let cancelled = false;

    const runPreloadLoop = async () => {
      // Prioritize active run first
      const ordered = activeRun
        ? [activeRun, ...patientRuns.filter((r) => r.id !== activeRun.id)]
        : [...patientRuns];

      for (const run of ordered) {
        if (cancelled) return;
        if (!run.isPreloaded) {
          await preloadAllFramesForRun(run);
        }
        if (!cancelled) {
          setPreloadedCount(patientRuns.filter((r) => r.isPreloaded).length);
        }
      }
    };

    runPreloadLoop();
    return () => {
      cancelled = true;
    };
  }, [patientRuns, activeRun?.id]);

  // Ensure current frame is decoded when scrubbed before background preload completes
  const [frameTick, setFrameTick] = useState(0);
  useEffect(() => {
    if (!activeRun) return;
    if (activeRun.decodedFrames[frameIndex]) return;

    let cancelled = false;
    decodeRunFrame(activeRun, frameIndex)
      .then(() => {
        if (!cancelled) setFrameTick((t) => t + 1);
      })
      .catch(() => {
        // Error recorded on run
      });

    return () => {
      cancelled = true;
    };
  }, [activeRun, frameIndex]);

  // Ensure DSA background is computed whenever dsaEnabled is turned on
  useEffect(() => {
    if (!activeRun || !viewport.dsaEnabled) return;
    if (activeRun.dsaBackground || activeRun.numFrames < 2 || activeRun.samplesPerPixel !== 1) {
      return;
    }
    let cancelled = false;
    setIsDsaComputing(true);
    ensureDsaBackground(activeRun)
      .then(() => {
        if (!cancelled) {
          setIsDsaComputing(false);
          setFrameTick((t) => t + 1);
        }
      })
      .catch(() => {
        if (!cancelled) setIsDsaComputing(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeRun, viewport.dsaEnabled]);

  // ResizeObserver to keep canvas crisp at native DPR
  const [canvasSizeTick, setCanvasSizeTick] = useState(0);
  useEffect(() => {
    const wrap = viewportWrapRef.current;
    const canvas = canvasRef.current;
    if (!wrap || !canvas) return;

    const syncSize = () => {
      const rect = wrap.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const targetW = Math.max(1, Math.floor(rect.width * dpr));
      const targetH = Math.max(1, Math.floor(rect.height * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
        setCanvasSizeTick((t) => t + 1);
      }
    };

    syncSize();
    const ro = new ResizeObserver(syncSize);
    ro.observe(wrap);
    return () => ro.disconnect();
  }, []);

  // Render scene helper (used both by state updates and 60fps AI motion-graphics loop)
  const drawMainCanvas = useCallback(
    (timeMs: number = performance.now()) => {
      const canvas = canvasRef.current;
      if (!canvas) return;

      const frame = activeRun?.decodedFrames[frameIndex] ?? null;
      const runRulers = activeRun
        ? rulers.filter(
            (r) => r.runId === activeRun.id && r.frameIndex === frameIndex
          )
        : [];
      const runQca = activeRun
        ? qcaFindings.filter((q) => q.runId === activeRun.id)
        : [];

      const draftToShow: ActiveDraftOverlay | null =
        activeDraftOverlay ||
        (qcaStep1 && activeRun && qcaStep1.runId === activeRun.id
          ? {
              kind: 'qca_rvd',
              p1: qcaStep1.p1,
              p2: qcaStep1.p2,
            }
          : null);

      const activeAiAnalysis =
        activeRun && aiOverlayVisible ? aiAnalysesByRun[activeRun.id] : undefined;

      lastTransformRef.current = renderViewportScene(
        canvas,
        activeRun,
        frame,
        frameIndex,
        viewport,
        runRulers,
        runQca,
        draftToShow,
        activeAiAnalysis
          ? {
              analysis: activeAiAnalysis,
              selectedFindingId: selectedAiFindingId,
              showFlowVectors,
              showPinNumbers,
              timeMs,
            }
          : null
      );
    },
    [
      activeRun,
      frameIndex,
      viewport,
      rulers,
      qcaFindings,
      activeDraftOverlay,
      qcaStep1,
      aiAnalysesByRun,
      aiOverlayVisible,
      selectedAiFindingId,
      showFlowVectors,
      showPinNumbers,
    ]
  );

  // Render scene onto HTML5 Canvas whenever state updates
  useEffect(() => {
    drawMainCanvas(performance.now());
  }, [drawMainCanvas, frameTick, canvasSizeTick]);

  // Smooth 60fps AI motion-graphics loop (reticles & moving blood flow beads) even while cine is paused
  const hasVisibleAiOverlay = Boolean(
    activeRun && aiOverlayVisible && aiAnalysesByRun[activeRun.id]
  );
  useEffect(() => {
    if (!hasVisibleAiOverlay || showAiBigScreen) return;
    let rafId = 0;
    const animate = (now: number) => {
      drawMainCanvas(now);
      rafId = requestAnimationFrame(animate);
    };
    rafId = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(rafId);
  }, [hasVisibleAiOverlay, showAiBigScreen, drawMainCanvas]);

  // Drift-compensated requestAnimationFrame Cine Engine
  useEffect(() => {
    if (!isPlaying || !activeRun) return;
    if (activeRun.numFrames <= 1 && !playAllRuns) {
      setIsPlaying(false);
      return;
    }

    let rafId = 0;
    let lastTime = performance.now();
    let accumulator = 0;

    const effectiveFps = Math.max(1, activeRun.fps) * speedMultiplier;
    const stepMs =
      activeRun.numFrames <= 1 ? 1000 : 1000 / Math.max(0.5, effectiveFps);

    const tick = (now: number) => {
      const delta = Math.min(200, now - lastTime);
      lastTime = now;
      accumulator += delta;

      if (accumulator >= stepMs) {
        const steps = Math.floor(accumulator / stepMs);
        accumulator -= steps * stepMs;

        setFrameIndex((prev) => {
          const nextIdx = prev + steps;
          if (nextIdx < activeRun.numFrames) {
            return nextIdx;
          }

          if (playAllRuns && filteredRuns.length > 1) {
            const curRunIdx = filteredRuns.findIndex((r) => r.id === activeRun.id);
            const nextRun =
              filteredRuns[(curRunIdx + 1) % filteredRuns.length];
            if (nextRun && nextRun.id !== activeRun.id) {
              setTimeout(() => selectRun(nextRun.id, 0, true), 0);
              return prev;
            }
          }
          return nextIdx % activeRun.numFrames;
        });
      }

      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, activeRun, speedMultiplier, playAllRuns, filteredRuns, selectRun]);

  // Navigation helpers
  const stepFrame = useCallback(
    (delta: number) => {
      if (!activeRun || activeRun.numFrames <= 1) return;
      setIsPlaying(false);
      setFrameIndex(
        (prev) => (prev + delta + activeRun.numFrames) % activeRun.numFrames
      );
    },
    [activeRun]
  );

  const stepRun = useCallback(
    (delta: number) => {
      if (filteredRuns.length === 0) return;
      const idx = activeRun
        ? filteredRuns.findIndex((r) => r.id === activeRun.id)
        : 0;
      const nextIdx =
        (idx + delta + filteredRuns.length) % filteredRuns.length;
      const target = filteredRuns[nextIdx];
      if (target) selectRun(target.id, 0, true);
    },
    [filteredRuns, activeRun, selectRun]
  );

  const applyWlPreset = useCallback(
    (preset: WlPresetName) => {
      if (!activeRun) return;
      setActivePreset(preset);
      const baseWc = activeRun.prWindowCenter ?? activeRun.defaultWindowCenter;
      const baseWw = activeRun.prWindowWidth ?? activeRun.defaultWindowWidth;

      if (preset === 'default') {
        setViewport((v) => ({
          ...v,
          windowCenter: baseWc,
          windowWidth: baseWw,
        }));
      } else if (preset === 'coronary') {
        setViewport((v) => ({
          ...v,
          windowCenter: Math.round(baseWc * 0.94),
          windowWidth: Math.max(16, Math.round(baseWw * 0.65)),
        }));
      } else if (preset === 'stentboost') {
        setViewport((v) => ({
          ...v,
          windowCenter: Math.round(baseWc * 0.96),
          windowWidth: Math.max(16, Math.round(baseWw * 0.48)),
        }));
      } else if (preset === 'fluoro') {
        setViewport((v) => ({
          ...v,
          windowCenter: Math.round(baseWc * 1.05),
          windowWidth: Math.max(32, Math.round(baseWw * 1.35)),
        }));
      }
    },
    [activeRun]
  );

  const handleResetView = useCallback(() => {
    if (!activeRun) return;
    setActivePreset('default');
    setViewport((v) => ({
      ...v,
      zoom: 1.0,
      panX: 0,
      panY: 0,
      windowCenter: activeRun.prWindowCenter ?? activeRun.defaultWindowCenter,
      windowWidth: activeRun.prWindowWidth ?? activeRun.defaultWindowWidth,
    }));
  }, [activeRun]);

  const handlePeakContrast = useCallback(async () => {
    if (!activeRun || activeRun.numFrames <= 1) return;
    setIsPlaying(false);
    const peakIdx = await findPeakContrastFrame(activeRun);
    setFrameIndex(peakIdx);
  }, [activeRun]);

  const handleClearMarks = useCallback(() => {
    if (!activeRun) return;
    setRulers((prev) => prev.filter((r) => r.runId !== activeRun.id));
    setQcaFindings((prev) => prev.filter((q) => q.runId !== activeRun.id));
    setQcaStep1(null);
    setActiveDraftOverlay(null);
  }, [activeRun]);

  // Global keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT')
      ) {
        return;
      }

      if (e.key === 'Escape') {
        if (pendingQcaDraft) {
          setPendingQcaDraft(null);
          return;
        }
        if (qcaStep1) {
          setQcaStep1(null);
          setActiveDraftOverlay(null);
          return;
        }
        setShowGridModal(false);
        setShowReportModal(false);
        setShowAiBigScreen(false);
        if (!exportProgress.active) setShowVideoModal(false);
        return;
      }

      if (
        showGridModal ||
        showReportModal ||
        showVideoModal ||
        showAiBigScreen ||
        pendingQcaDraft
      ) {
        return;
      }

      if (e.code === 'Space') {
        e.preventDefault();
        if (activeRun && (activeRun.numFrames > 1 || playAllRuns)) {
          setIsPlaying((p) => !p);
        }
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        stepFrame(-1);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        stepFrame(1);
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        stepRun(-1);
      } else if (e.key === 'ArrowDown') {
        e.preventDefault();
        stepRun(1);
      } else if (e.key === 'i' || e.key === 'I') {
        setViewport((v) => ({ ...v, invert: !v.invert }));
      } else if (e.key === 'h' || e.key === 'H') {
        setViewport((v) => ({ ...v, hudVisible: !v.hudVisible }));
      } else if (e.key === 'r' || e.key === 'R') {
        handleResetView();
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    activeRun,
    playAllRuns,
    stepFrame,
    stepRun,
    handleResetView,
    showGridModal,
    showReportModal,
    showVideoModal,
    showAiBigScreen,
    pendingQcaDraft,
    qcaStep1,
    exportProgress.active,
  ]);

  // Canvas Pointer Handlers
  const getCanvasLocalCoords = (
    clientX: number,
    clientY: number
  ): { x: number; y: number } => {
    const canvas = canvasRef.current;
    if (!canvas) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    return {
      x: clientX - rect.left,
      y: clientY - rect.top,
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!activeRun || !lastTransformRef.current) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const local = getCanvasLocalCoords(e.clientX, e.clientY);
    const imgPt = screenToImagePoint(local.x, local.y, lastTransformRef.current);

    let dragType: 'wl' | 'pan' | 'ruler' | 'qca_rvd' | 'qca_mld' = 'wl';
    if (e.button === 2) {
      dragType = 'wl';
    } else if (e.button === 1) {
      dragType = 'pan';
    } else if (e.button === 0) {
      if (toolMode === 'pan') dragType = 'pan';
      else if (toolMode === 'ruler') dragType = 'ruler';
      else if (toolMode === 'qca') {
        dragType = qcaStep1 && qcaStep1.runId === activeRun.id ? 'qca_mld' : 'qca_rvd';
      } else {
        dragType = 'wl';
      }
    }

    dragStateRef.current = {
      type: dragType,
      startScreenX: local.x,
      startScreenY: local.y,
      startWc: viewport.windowCenter,
      startWw: viewport.windowWidth,
      startPanX: viewport.panX,
      startPanY: viewport.panY,
      startImagePt: imgPt,
    };

    if (dragType === 'ruler' || dragType === 'qca_rvd' || dragType === 'qca_mld') {
      setIsPlaying(false);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const drag = dragStateRef.current;
    if (!drag || !activeRun || !lastTransformRef.current) return;

    const local = getCanvasLocalCoords(e.clientX, e.clientY);
    const dx = local.x - drag.startScreenX;
    const dy = local.y - drag.startScreenY;

    if (drag.type === 'wl') {
      const sensitivity = Math.max(1, drag.startWw / 220);
      const nextWw = Math.max(8, drag.startWw + dx * sensitivity * 1.5);
      const nextWc = drag.startWc - dy * sensitivity;
      setViewport((v) => ({
        ...v,
        windowCenter: nextWc,
        windowWidth: nextWw,
      }));
    } else if (drag.type === 'pan') {
      setViewport((v) => ({
        ...v,
        panX: drag.startPanX + dx,
        panY: drag.startPanY + dy,
      }));
    } else if (drag.type === 'ruler') {
      const curPt = screenToImagePoint(
        local.x,
        local.y,
        lastTransformRef.current
      );
      setActiveDraftOverlay({
        kind: 'ruler',
        p1: drag.startImagePt,
        p2: curPt,
      });
    } else if (drag.type === 'qca_rvd') {
      const curPt = screenToImagePoint(
        local.x,
        local.y,
        lastTransformRef.current
      );
      setActiveDraftOverlay({
        kind: 'qca_rvd',
        p1: drag.startImagePt,
        p2: curPt,
      });
    } else if (drag.type === 'qca_mld' && qcaStep1) {
      const curPt = screenToImagePoint(
        local.x,
        local.y,
        lastTransformRef.current
      );
      setActiveDraftOverlay({
        kind: 'qca_mld',
        p1: drag.startImagePt,
        p2: curPt,
        rvdP1: qcaStep1.p1,
        rvdP2: qcaStep1.p2,
        rvdMm: qcaStep1.rvdMm,
      });
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const drag = dragStateRef.current;
    dragStateRef.current = null;
    if (!drag || !activeRun || !lastTransformRef.current) return;

    const local = getCanvasLocalCoords(e.clientX, e.clientY);
    const endPt = screenToImagePoint(local.x, local.y, lastTransformRef.current);
    const screenDist = Math.hypot(
      local.x - drag.startScreenX,
      local.y - drag.startScreenY
    );

    if (drag.type === 'ruler') {
      setActiveDraftOverlay(null);
      if (screenDist >= 5) {
        const { distanceMm, isCalibrated } = measureDistanceMm(
          drag.startImagePt,
          endPt,
          activeRun.imagerPixelSpacing
        );
        setRulers((prev) => [
          ...prev,
          {
            id: `ruler_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
            runId: activeRun.id,
            frameIndex,
            p1: drag.startImagePt,
            p2: endPt,
            lengthMm: distanceMm,
            isCalibrated,
          },
        ]);
      }
    } else if (drag.type === 'qca_rvd') {
      setActiveDraftOverlay(null);
      if (screenDist >= 4) {
        const { distanceMm } = measureDistanceMm(
          drag.startImagePt,
          endPt,
          activeRun.imagerPixelSpacing
        );
        setQcaStep1({
          runId: activeRun.id,
          frameIndex,
          p1: drag.startImagePt,
          p2: endPt,
          rvdMm: distanceMm,
        });
      }
    } else if (drag.type === 'qca_mld' && qcaStep1) {
      setActiveDraftOverlay(null);
      if (screenDist >= 3) {
        const { distanceMm: mldMm, isCalibrated } = measureDistanceMm(
          drag.startImagePt,
          endPt,
          activeRun.imagerPixelSpacing
        );
        const stenosisPct = computeDiameterStenosis(qcaStep1.rvdMm, mldMm);
        setPendingQcaDraft({
          runId: activeRun.id,
          frameIndex,
          rvdP1: qcaStep1.p1,
          rvdP2: qcaStep1.p2,
          mldP1: drag.startImagePt,
          mldP2: endPt,
          rvdMm: qcaStep1.rvdMm,
          mldMm,
          stenosisPct,
          isCalibrated,
        });
        setQcaStep1(null);
      }
    }
  };

  // Cursor-anchored Mouse-wheel Zoom (0.5x - 6.0x)
  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    if (!activeRun || !canvasRef.current) return;
    const frame = activeRun.decodedFrames[frameIndex];
    if (!frame) return;

    const canvas = canvasRef.current;
    const rect = canvas.getBoundingClientRect();
    const mouseX = e.clientX - rect.left;
    const mouseY = e.clientY - rect.top;

    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    const nextZoom = Math.max(0.5, Math.min(6.0, viewport.zoom * factor));
    if (Math.abs(nextZoom - viewport.zoom) < 0.001) return;

    const curTransform = computeImageTransform(
      rect.width,
      rect.height,
      frame.width,
      frame.height,
      viewport.zoom,
      viewport.panX,
      viewport.panY
    );
    const imgPt = screenToImagePoint(mouseX, mouseY, curTransform);

    const baseScale = Math.min(rect.width / frame.width, rect.height / frame.height) * 0.96;
    const nextScale = baseScale * nextZoom;
    const nextDrawW = frame.width * nextScale;
    const nextDrawH = frame.height * nextScale;
    const centeredX = (rect.width - nextDrawW) / 2;
    const centeredY = (rect.height - nextDrawH) / 2;

    const nextPanX = mouseX - imgPt.x * nextScale - centeredX;
    const nextPanY = mouseY - imgPt.y * nextScale - centeredY;

    setViewport((v) => ({
      ...v,
      zoom: nextZoom,
      panX: nextPanX,
      panY: nextPanY,
    }));
  };

  // Save QCA Measurement from Confirmation Modal
  const handleConfirmQca = (vessel: CoronaryVessel, note: string) => {
    if (!pendingQcaDraft || !activeRun) return;
    const pct = pendingQcaDraft.stenosisPct;
    const severity =
      pct >= 70 ? 'Severe' : pct >= 50 ? 'Moderate' : 'Mild';
    const recommendation =
      pct >= 70
        ? 'Potential Stent / PCI Evaluation — Confirm w/ Cardiologist'
        : pct >= 50
          ? 'Borderline — FFR / Cardiologist Review'
          : 'Medical Therapy Typically Considered';

    const finding: QcaMeasurement = {
      id: `qca_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      studyKey: activeRun.studyInstanceUid,
      runId: activeRun.id,
      runLabel: `Run #${activeRun.seriesNumber}`,
      seriesNumber: activeRun.seriesNumber,
      cArmLabel: formatCArmAngle(
        activeRun.primaryAngle,
        activeRun.secondaryAngle
      ),
      frameIndex: pendingQcaDraft.frameIndex,
      rvdP1: pendingQcaDraft.rvdP1,
      rvdP2: pendingQcaDraft.rvdP2,
      mldP1: pendingQcaDraft.mldP1,
      mldP2: pendingQcaDraft.mldP2,
      rvdMm: pendingQcaDraft.rvdMm,
      mldMm: pendingQcaDraft.mldMm,
      stenosisPct: pct,
      severity,
      recommendation,
      vessel,
      note,
      isCalibrated: pendingQcaDraft.isCalibrated,
      createdAt: new Date().toISOString(),
    };

    setQcaFindings((prev) => [...prev, finding]);
    setPendingQcaDraft(null);
  };

  // Drag-and-Drop Handlers
  const handleDrop = async (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDraggingOver(false);
    const files = await collectFilesFromDrop(e.dataTransfer);
    await ingestFiles(files);
  };

  // Gemini AI Analysis Handler (supports single frame, key phases, continuous all-frames, and full report)
  const handleRunAiAnalysis = async (
    mode: 'cine_flow' | 'current_frame' | 'all_frames' | 'full_report'
  ) => {
    if (!activeRun || aiLoading) return;
    aiAbortRef.current?.abort();
    const ac = new AbortController();
    aiAbortRef.current = ac;

    setAiDrawerOpen(true);
    setAiLoading(true);
    setAiError(null);
    setSelectedAiFindingId(null);

    try {
      if (mode === 'all_frames') {
        const total = Math.max(1, activeRun.numFrames);
        setAiAllFramesProgress({ active: true, done: 0, total });
        const result = await runGeminiAllFramesAnalysis({
          provider: selectedAiProvider,
          activeRun,
          viewport,
          allPatientRuns: patientRuns,
          qcaFindings: studyFindings,
          signal: ac.signal,
          onProgress: (done, tot, partialAnalysis) => {
            setAiAllFramesProgress({ active: true, done, total: tot });
            setAiAnalysesByRun((prev) => ({
              ...prev,
              [activeRun.id]: partialAnalysis,
            }));
            setAiOverlayVisible(true);
          },
        });
        setAiAnalysesByRun((prev) => ({
          ...prev,
          [activeRun.id]: result,
        }));
        setAiOverlayVisible(true);
      } else {
        setAiAllFramesProgress(null);
        const result = await runGeminiAngiographyAnalysis({
          provider: selectedAiProvider,
          mode,
          activeRun,
          currentFrameIndex: frameIndex,
          viewport,
          allPatientRuns: patientRuns,
          qcaFindings: studyFindings,
          signal: ac.signal,
        });
        setAiAnalysesByRun((prev) => ({
          ...prev,
          [activeRun.id]: result,
        }));
        setAiOverlayVisible(true);
      }
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        setAiError(
          err instanceof Error ? err.message : 'Failed to run AI analysis.'
        );
      }
    } finally {
      setAiLoading(false);
      setAiAllFramesProgress(null);
      if (aiAbortRef.current === ac) {
        aiAbortRef.current = null;
      }
    }
  };

  const handleCancelAllFramesAi = () => {
    aiAbortRef.current?.abort();
  };

  const handleJumpToAiFrame = useCallback(
    (targetFrame: number) => {
      if (!activeRun) return;
      setIsPlaying(false);
      setFrameIndex(
        Math.max(0, Math.min(targetFrame, Math.max(0, activeRun.numFrames - 1)))
      );
    },
    [activeRun]
  );

  // Export Handlers
  const handleSaveFrame = async () => {
    if (!activeRun) return;
    const runRulers = rulers.filter(
      (r) => r.runId === activeRun.id && r.frameIndex === frameIndex
    );
    const runQca = qcaFindings.filter((q) => q.runId === activeRun.id);
    const activeAiAnalysis = aiOverlayVisible
      ? aiAnalysesByRun[activeRun.id]
      : undefined;
    await saveFramePng(
      activeRun,
      frameIndex,
      viewport,
      runRulers,
      runQca,
      activeAiAnalysis
        ? {
            analysis: activeAiAnalysis,
            selectedFindingId: selectedAiFindingId,
            showFlowVectors,
          }
        : null
    );
  };

  const handleExportGif = async () => {
    if (!activeRun || exportProgress.active) return;
    setIsPlaying(false);
    const ac = new AbortController();
    exportAbortRef.current = ac;
    setExportProgress({
      active: true,
      mode: 'gif',
      percent: 1,
      statusText: 'Preparing GIF export...',
    });

    try {
      await exportRunGif(
        activeRun,
        viewport,
        qcaFindings,
        (percent, statusText) => {
          setExportProgress({ active: true, mode: 'gif', percent, statusText });
        },
        ac.signal
      );
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        setLoadNotice(
          err instanceof Error ? err.message : 'GIF export failed.'
        );
      }
    } finally {
      setExportProgress({ active: false, mode: 'gif', percent: 0, statusText: '' });
      exportAbortRef.current = null;
    }
  };

  const handleStartVideoExport = async (options: VideoExportOptions) => {
    if (exportProgress.active) return;
    setIsPlaying(false);

    let runsToExport: DicomRun[] = [];
    if (options.scope === 'all') {
      runsToExport = patientRuns;
    } else if (options.scope === 'cine_stent') {
      runsToExport = patientRuns.filter(
        (r) => r.category === 'CINE' || r.category === 'STENT'
      );
    } else if (options.scope === 'filtered') {
      runsToExport = filteredRuns;
    } else if (options.scope === 'current' && activeRun) {
      runsToExport = [activeRun];
    }

    if (runsToExport.length === 0) {
      setLoadNotice('No runs available in the selected video export scope.');
      return;
    }

    const ac = new AbortController();
    exportAbortRef.current = ac;
    setExportProgress({
      active: true,
      mode: 'video',
      percent: 1,
      statusText: 'Initializing video encoder...',
    });

    try {
      await exportStudyVideo(
        runsToExport,
        activeRun?.id ?? null,
        viewport,
        studyFindings,
        options,
        (percent, statusText) => {
          setExportProgress({ active: true, mode: 'video', percent, statusText });
        },
        ac.signal
      );
      setShowVideoModal(false);
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        setLoadNotice(
          err instanceof Error ? err.message : 'Video export failed.'
        );
      }
    } finally {
      setExportProgress({
        active: false,
        mode: 'video',
        percent: 0,
        statusText: '',
      });
      exportAbortRef.current = null;
    }
  };

  const handleCancelExport = () => {
    exportAbortRef.current?.abort();
  };

  const cineStentCount = useMemo(
    () =>
      patientRuns.filter((r) => r.category === 'CINE' || r.category === 'STENT')
        .length,
    [patientRuns]
  );

  const fluoroCount = useMemo(
    () => patientRuns.filter((r) => r.category === 'FLUORO').length,
    [patientRuns]
  );

  const canvasCursorClass =
    toolMode === 'pan'
      ? 'cursor-grab active:cursor-grabbing'
      : toolMode === 'ruler' || toolMode === 'qca'
        ? 'cursor-crosshair'
        : 'cursor-ns-resize';

  return (
    <div
      className="flex h-screen w-screen items-center justify-center bg-slate-200 dark:bg-[#050608] p-0 md:p-2.5 overflow-hidden"
      onDragOver={(e) => {
        e.preventDefault();
        setIsDraggingOver(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setIsDraggingOver(false);
      }}
      onDrop={handleDrop}
    >
      <div className="flex h-full w-full md:h-[98vh] md:max-w-[1600px] md:rounded-xl md:border md:border-slate-300 dark:md:border-slate-800/90 shadow-2xl overflow-hidden bg-slate-50 dark:bg-[#0b0d10] text-slate-900 dark:text-slate-100 select-none relative flex-col">
      {/* Hidden Folder & Multi-File Inputs */}
      <input
        ref={folderInputRef}
        type="file"
        multiple
        webkitdirectory=""
        className="hidden"
        onChange={(e) => {
          const list = Array.from(e.target.files || []);
          e.target.value = '';
          ingestFiles(list);
        }}
      />
      <input
        ref={filesInputRef}
        type="file"
        multiple
        className="hidden"
        onChange={(e) => {
          const list = Array.from(e.target.files || []);
          e.target.value = '';
          ingestFiles(list);
        }}
      />

      {/* LEFT SIDEBAR (310px fixed, collapsible) */}
      {!sidebarCollapsed && (
        <aside className="flex h-full w-[310px] shrink-0 flex-col border-r border-slate-200 dark:border-slate-800/80 bg-white dark:bg-[#11151c]">
          {/* Workstation Brand + Minimize + Upload Actions */}
          <div className="border-b border-slate-200 dark:border-slate-800/80 p-3.5">
            <div className="mb-3 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Activity className="h-4 w-4 text-cyan-600 dark:text-cyan-400" />
                <span className="text-sm font-bold tracking-tight text-slate-900 dark:text-slate-100">
                  CardioPACS
                </span>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => filesInputRef.current?.click()}
                  className="text-[11px] font-medium text-slate-500 dark:text-slate-400 hover:text-cyan-700 dark:hover:text-cyan-300"
                  title="Select individual DICOM files"
                >
                  Select Files
                </button>
                <button
                  type="button"
                  onClick={() => setSidebarCollapsed(true)}
                  className="rounded p-1 text-slate-500 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-slate-100"
                  title="Minimize image series sidebar"
                  aria-label="Minimize sidebar"
                >
                  <PanelLeftClose className="h-4 w-4" />
                </button>
              </div>
            </div>

          <button
            type="button"
            onClick={() => folderInputRef.current?.click()}
            disabled={isScanning}
            className="flex w-full items-center justify-center gap-2 rounded-md bg-cyan-600 px-3 py-2 text-xs font-semibold text-white transition-colors hover:bg-cyan-500 disabled:opacity-60"
          >
            <FolderOpen className="h-4 w-4 shrink-0" />
            <span className="whitespace-nowrap">
              {isScanning ? 'Scanning DICOM Folder...' : 'Open Patient Study Folder'}
            </span>
          </button>

          {scanProgress && (
            <div className="mt-2 space-y-1">
              <div className="flex justify-between font-mono text-[10.5px] text-cyan-700 dark:text-cyan-300">
                <span>Parsing DICOM study</span>
                <span>
                  {scanProgress.parsed} / {scanProgress.total}
                </span>
              </div>
              <div className="h-1 w-full overflow-hidden rounded bg-slate-200 dark:bg-slate-800">
                <div
                  className="h-full bg-cyan-500 transition-all"
                  style={{
                    width: `${Math.round((scanProgress.parsed / Math.max(1, scanProgress.total)) * 100)}%`,
                  }}
                />
              </div>
            </div>
          )}
        </div>

        {/* Dynamic Patient & Study Banner */}
        <div className="border-b border-slate-200 dark:border-slate-800/80 bg-slate-50 dark:bg-[#0d1016] px-3.5 py-3">
          {activePatientInfo ? (
            <div className="space-y-1.5">
              {patients.length > 1 && (
                <select
                  value={activePatientKey}
                  onChange={(e) => handleSelectPatient(e.target.value)}
                  className="mb-1 w-full rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-[#11151c] px-2 py-1 text-xs font-medium text-cyan-700 dark:text-cyan-300 focus:border-cyan-500 focus:outline-none"
                >
                  {patients.map((p) => (
                    <option key={p.patientKey} value={p.patientKey}>
                      {p.patientName} ({p.patientId})
                    </option>
                  ))}
                </select>
              )}

              <div className="truncate text-sm font-semibold text-slate-900 dark:text-slate-100">
                {activePatientInfo.patientName}
              </div>

              <div className="flex flex-wrap items-center gap-x-1.5 gap-y-0.5 font-mono text-[11px] text-slate-700 dark:text-slate-300">
                <span>ID {activePatientInfo.patientId}</span>
                <span className="text-slate-400 dark:text-slate-600">·</span>
                <span>{activePatientInfo.patientSex}</span>
                <span className="text-slate-400 dark:text-slate-600">·</span>
                <span>{activePatientInfo.studyDate}</span>
              </div>

              <div className="truncate text-[11.5px] text-slate-500 dark:text-slate-400">
                {activePatientInfo.institutionName} ·{' '}
                {activePatientInfo.departmentName}
              </div>

              <div className="truncate text-[11.5px] font-medium text-cyan-700 dark:text-cyan-400/90">
                {activePatientInfo.studyDescription}
              </div>
            </div>
          ) : (
            <div className="text-xs text-slate-500">
              No patient study loaded. Open or drop a hospital DICOM folder.
            </div>
          )}
        </div>

        {/* Filter Segmented Control + All Runs Grid Trigger */}
        <div className="space-y-2 border-b border-slate-200 dark:border-slate-800/80 px-3.5 py-2.5">
          <div className="grid grid-cols-3 gap-1 rounded-md bg-slate-100 dark:bg-[#0b0d10] p-1">
            {(
              [
                { id: 'ALL', label: `All (${patientRuns.length})` },
                { id: 'CINE_STENT', label: `Cine (${cineStentCount})` },
                { id: 'FLUORO', label: `Fluoro (${fluoroCount})` },
              ] as { id: SidebarFilter; label: string }[]
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setSidebarFilter(tab.id)}
                className={`whitespace-nowrap rounded px-1.5 py-1 text-[11px] font-medium transition-colors ${
                  sidebarFilter === tab.id
                    ? 'bg-white dark:bg-[#1a2230] text-cyan-700 dark:text-cyan-300 shadow-xs'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
            <span className="font-mono">
              Showing {filteredRuns.length} / {patientRuns.length} runs
            </span>
            <button
              type="button"
              disabled={patientRuns.length === 0}
              onClick={() => setShowGridModal(true)}
              className="flex items-center gap-1 font-medium text-cyan-700 dark:text-cyan-400 hover:text-cyan-600 dark:hover:text-cyan-300 disabled:opacity-40"
            >
              <Grid className="h-3.5 w-3.5" />
              All Runs Grid
            </button>
          </div>
        </div>

        {/* Scrollable Series List */}
        <div className="flex-1 space-y-1.5 overflow-y-auto p-2.5">
          {filteredRuns.length === 0 ? (
            <div className="px-2 py-8 text-center text-xs text-slate-500">
              {patientRuns.length === 0
                ? 'Series thumbnails will appear here once a DICOM study is opened.'
                : 'No series match the active filter.'}
            </div>
          ) : (
            filteredRuns.map((run) => {
              const isActive = run.id === activeRunId;
              const cArm = formatCArmAngle(run.primaryAngle, run.secondaryAngle);
              const catColor =
                run.category === 'STENT'
                  ? 'text-amber-600 dark:text-amber-400'
                  : run.category === 'ECG'
                    ? 'text-emerald-600 dark:text-emerald-400'
                    : run.category === 'FLUORO'
                      ? 'text-slate-500 dark:text-slate-400'
                      : 'text-cyan-700 dark:text-cyan-400';

              return (
                <button
                  key={run.id}
                  type="button"
                  onClick={() => selectRun(run.id, 0, true)}
                  className={`flex w-full items-center gap-2.5 rounded-md border p-2 text-left transition-colors ${
                    isActive
                      ? 'border-cyan-500/80 bg-cyan-50/70 dark:bg-[#172130]'
                      : 'border-slate-200 dark:border-slate-800/70 bg-slate-50 dark:bg-[#0d1016] hover:border-slate-300 dark:hover:border-slate-700 hover:bg-slate-100 dark:hover:bg-[#131820]'
                  }`}
                >
                  <div className="h-14 w-14 shrink-0 overflow-hidden rounded border border-slate-300 dark:border-slate-800 bg-black">
                    {run.thumbnailDataUrl ? (
                      <img
                        src={run.thumbnailDataUrl}
                        alt={`Run ${run.seriesNumber}`}
                        className="h-full w-full object-contain"
                      />
                    ) : (
                      <div className="flex h-full w-full items-center justify-center font-mono text-[9px] text-slate-500">
                        {run.modality}
                      </div>
                    )}
                  </div>

                  <div className="min-w-0 flex-1 space-y-0.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-xs font-semibold text-slate-900 dark:text-slate-100">
                        Run #{run.seriesNumber}
                      </span>
                      <span
                        className={`font-mono text-[10.5px] font-semibold ${catColor}`}
                      >
                        {run.category}
                      </span>
                    </div>

                    <div className="truncate text-xs font-medium text-slate-800 dark:text-slate-200">
                      {cArm !== 'N/A' ? cArm : run.seriesDescription}
                    </div>

                    <div className="truncate text-[11px] text-slate-500 dark:text-slate-400">
                      {run.seriesDescription}
                    </div>

                    <div className="flex items-center gap-1.5 font-mono text-[10.5px] text-slate-500">
                      <span>{run.numFrames} fr</span>
                      <span>·</span>
                      <span>{run.fps} fps</span>
                      {run.decodeError && (
                        <>
                          <span>·</span>
                          <span className="text-rose-600 dark:text-rose-400">
                            Err
                          </span>
                        </>
                      )}
                    </div>
                  </div>
                </button>
              );
            })
          )}
        </div>

        {/* Background Preloading Progress Footer */}
        {patientRuns.length > 0 && (
          <div className="border-t border-slate-200 dark:border-slate-800/80 bg-slate-50 dark:bg-[#0d1016] px-3.5 py-2">
            <div className="flex items-center justify-between font-mono text-[11px] text-slate-500 dark:text-slate-400">
              <span>
                Preloaded {preloadedCount}/{patientRuns.length} runs
              </span>
              <span>
                {Math.round(
                  (preloadedCount / Math.max(1, patientRuns.length)) * 100
                )}
                %
              </span>
            </div>
            <div className="mt-1 h-1 w-full overflow-hidden rounded bg-slate-200 dark:bg-slate-800">
              <div
                className="h-full bg-cyan-500 transition-all duration-200"
                style={{
                  width: `${Math.round((preloadedCount / Math.max(1, patientRuns.length)) * 100)}%`,
                }}
              />
            </div>
          </div>
        )}
        </aside>
      )}

      {/* MAIN DIAGNOSTIC WORKSPACE */}
      <main className="flex min-w-0 flex-1 flex-col bg-slate-50 dark:bg-[#0b0d10]">
        {/* COMPACT TOP STRIP WITH 3-LINE MENU + COLLAPSIBLE PACS TOOLBAR */}
        <header className="shrink-0 border-b border-slate-200 dark:border-slate-800/80 bg-white dark:bg-[#131820]">
          {/* Always-visible minimal control bar */}
          <div className="flex items-center justify-between gap-2 px-3 py-1.5">
            <div className="flex items-center gap-2 min-w-0">
              {sidebarCollapsed && (
                <button
                  type="button"
                  onClick={() => setSidebarCollapsed(false)}
                  className="flex items-center gap-1.5 whitespace-nowrap rounded border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-[#0b0d10] px-2.5 py-1 text-xs font-medium text-slate-800 dark:text-slate-200 hover:border-cyan-500 hover:text-cyan-700 dark:hover:text-cyan-300"
                  title="Show left image series sidebar"
                >
                  <PanelLeftOpen className="h-3.5 w-3.5 text-cyan-600 dark:text-cyan-400" />
                  <span>Series ({patientRuns.length})</span>
                </button>
              )}

              <button
                type="button"
                onClick={() => setToolbarCollapsed((c) => !c)}
                className={`flex items-center gap-1.5 whitespace-nowrap rounded border px-2.5 py-1 text-xs font-medium transition-colors ${
                  !toolbarCollapsed
                    ? 'border-cyan-500/60 bg-cyan-50 dark:bg-cyan-500/10 text-cyan-800 dark:text-cyan-200'
                    : 'border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-[#0b0d10] text-slate-700 dark:text-slate-200 hover:border-slate-400 dark:hover:border-slate-500'
                }`}
                title={
                  toolbarCollapsed
                    ? 'Expand all PACS toolbar icons'
                    : 'Minimize upper toolbar icons into 3-line menu'
                }
              >
                <Menu className="h-3.5 w-3.5" />
                <span>{toolbarCollapsed ? 'Tools Menu' : 'Hide Tools'}</span>
              </button>

              {activeRun && (
                <span className="truncate font-mono text-[11px] text-slate-500 dark:text-slate-400">
                  Run #{activeRun.seriesNumber} ·{' '}
                  {formatCArmAngle(
                    activeRun.primaryAngle,
                    activeRun.secondaryAngle
                  )}{' '}
                  · {activeRun.numFrames} fr
                </span>
              )}
            </div>

            <div className="flex items-center gap-1.5 shrink-0">
              {sidebarCollapsed && !activeRun && (
                <button
                  type="button"
                  onClick={() => folderInputRef.current?.click()}
                  className="flex items-center gap-1.5 whitespace-nowrap rounded bg-cyan-600 px-2.5 py-1 text-xs font-semibold text-white hover:bg-cyan-500"
                >
                  <FolderOpen className="h-3.5 w-3.5" />
                  <span>Open Folder</span>
                </button>
              )}

              {activeRun && aiAnalysesByRun[activeRun.id] && (
                <button
                  type="button"
                  onClick={() => setShowAiBigScreen(true)}
                  className="flex items-center gap-1.5 whitespace-nowrap rounded border border-cyan-500/60 bg-cyan-50 dark:bg-cyan-500/15 px-2.5 py-1 text-xs font-semibold text-cyan-800 dark:text-cyan-200 hover:bg-cyan-100 dark:hover:bg-cyan-500/25"
                  title="Open AI Analysis Report in Big Screen"
                >
                  <Maximize2 className="h-3.5 w-3.5 text-cyan-600 dark:text-cyan-400" />
                  <span>Big Screen AI Report</span>
                </button>
              )}

              <button
                type="button"
                onClick={() =>
                  setTheme((t) => (t === 'dark' ? 'light' : 'dark'))
                }
                className="flex items-center gap-1.5 whitespace-nowrap rounded border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-[#0b0d10] px-2.5 py-1 text-xs font-medium text-slate-700 dark:text-slate-200 hover:border-cyan-500/60 hover:text-cyan-700 dark:hover:text-cyan-300"
                title={
                  theme === 'dark'
                    ? 'Switch to Clinical Light Theme'
                    : 'Switch to PACS Dark Theme'
                }
                aria-label="Toggle Light or Dark theme"
              >
                {theme === 'dark' ? (
                  <>
                    <Sun className="h-3.5 w-3.5 text-amber-400" />
                    <span>Light</span>
                  </>
                ) : (
                  <>
                    <Moon className="h-3.5 w-3.5 text-slate-700" />
                    <span>Dark</span>
                  </>
                )}
              </button>

              <button
                type="button"
                disabled={!activeRun}
                onClick={() => setAiDrawerOpen((o) => !o)}
                className={`flex items-center gap-1.5 whitespace-nowrap rounded border px-2.5 py-1 text-xs font-semibold transition-colors disabled:opacity-40 ${
                  aiDrawerOpen || (activeRun && aiAnalysesByRun[activeRun.id])
                    ? 'border-cyan-500 bg-cyan-600 text-white hover:bg-cyan-500'
                    : 'border-cyan-500/60 bg-cyan-50 dark:bg-cyan-950/40 text-cyan-800 dark:text-cyan-300 hover:bg-cyan-100 dark:hover:bg-cyan-500/20'
                }`}
                title="Open Gemini AI X-Ray & Blood Flow Inspector"
              >
                <Brain className="h-3.5 w-3.5" />
                <span>AI Analyze</span>
              </button>
            </div>
          </div>

          {/* Collapsible 2-Row PACS Icon Toolbar */}
          {!toolbarCollapsed && (
            <div className="border-t border-slate-200 dark:border-slate-800/70 px-3 py-2">
              {/* Row 1: Primary Interaction Tools, W/L Presets & Reports/Exports */}
              <div className="flex flex-wrap items-center justify-between gap-2 pb-1.5">
                <div className="flex flex-wrap items-center gap-1.5">
              {/* Left-Click Tool Modes */}
              <div className="flex items-center gap-1 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#0b0d10] p-0.5">
                {(
                  [
                    {
                      id: 'wl',
                      label: 'W/L Contrast',
                      icon: Contrast,
                      title: 'Left-drag W/L (Always available on Right-drag)',
                    },
                    {
                      id: 'pan',
                      label: 'Pan',
                      icon: Hand,
                      title: 'Left-drag Pan (Always available on Middle-drag)',
                    },
                    {
                      id: 'ruler',
                      label: 'Measure mm',
                      icon: Ruler,
                      title: 'Calibrated distance ruler',
                    },
                    {
                      id: 'qca',
                      label: 'QCA Stenosis %',
                      icon: Crosshair,
                      title: '2-step QCA caliper (Step 1: RVD, Step 2: MLD)',
                    },
                  ] as const
                ).map((t) => {
                  const Icon = t.icon;
                  const active = toolMode === t.id;
                  return (
                    <button
                      key={t.id}
                      type="button"
                      disabled={!activeRun}
                      title={t.title}
                      onClick={() => {
                        setToolMode(t.id);
                        if (t.id !== 'qca') {
                          setQcaStep1(null);
                          setActiveDraftOverlay(null);
                        }
                      }}
                      className={`flex items-center gap-1.5 whitespace-nowrap rounded px-2.5 py-1 text-xs font-medium transition-colors disabled:opacity-40 ${
                        active
                          ? 'bg-cyan-600 text-white'
                          : 'text-slate-700 dark:text-slate-300 hover:bg-white dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-white'
                      }`}
                    >
                      <Icon className="h-3.5 w-3.5 shrink-0" />
                      <span>{t.label}</span>
                    </button>
                  );
                })}
              </div>

              {/* W/L Presets */}
              <div className="flex items-center gap-1 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#0b0d10] p-0.5">
                {(
                  [
                    { id: 'default', label: 'Default' },
                    { id: 'coronary', label: 'Coronary Crisp' },
                    { id: 'stentboost', label: 'StentBoost' },
                    { id: 'fluoro', label: 'Soft Fluoro' },
                  ] as const
                ).map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    disabled={!activeRun}
                    onClick={() => applyWlPreset(p.id)}
                    className={`whitespace-nowrap rounded px-2 py-1 text-[11.5px] font-medium transition-colors disabled:opacity-40 ${
                      activePreset === p.id
                        ? 'bg-white dark:bg-slate-700 text-cyan-700 dark:text-cyan-300 shadow-xs'
                        : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                    }`}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Right: Report & Export Controls */}
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                disabled={patientRuns.length === 0}
                onClick={() => setShowReportModal(true)}
                className="flex items-center gap-1.5 whitespace-nowrap rounded border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-[#0d1016] px-2.5 py-1 text-xs font-medium text-slate-800 dark:text-slate-200 hover:border-cyan-500 hover:text-cyan-700 dark:hover:text-cyan-300 disabled:opacity-40"
              >
                <FileBarChart2 className="h-3.5 w-3.5 text-cyan-600 dark:text-cyan-400" />
                <span>
                  Blockage &amp; Stent Report
                  {studyFindings.length > 0 ? ` (${studyFindings.length})` : ''}
                </span>
              </button>

              <button
                type="button"
                disabled={!activeRun}
                onClick={handleSaveFrame}
                className="flex items-center gap-1.5 whitespace-nowrap rounded border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-[#0d1016] px-2.5 py-1 text-xs font-medium text-slate-800 dark:text-slate-200 hover:border-slate-400 dark:hover:border-slate-500 disabled:opacity-40"
                title="Save current frame as high-res PNG with HUD & QCA marks"
              >
                <Camera className="h-3.5 w-3.5" />
                <span>Save Frame</span>
              </button>

              <button
                type="button"
                disabled={!activeRun || exportProgress.active}
                onClick={handleExportGif}
                className="flex items-center gap-1.5 whitespace-nowrap rounded border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-[#0d1016] px-2.5 py-1 text-xs font-medium text-slate-800 dark:text-slate-200 hover:border-slate-400 dark:hover:border-slate-500 disabled:opacity-40"
              >
                <ImageDown className="h-3.5 w-3.5" />
                <span>Export GIF</span>
              </button>

              <button
                type="button"
                disabled={patientRuns.length === 0 || exportProgress.active}
                onClick={() => setShowVideoModal(true)}
                className="flex items-center gap-1.5 whitespace-nowrap rounded bg-cyan-600 px-3 py-1 text-xs font-semibold text-white hover:bg-cyan-500 disabled:opacity-40"
              >
                <Film className="h-3.5 w-3.5" />
                <span>Export All MP4</span>
              </button>
            </div>
          </div>

          {/* Row 2: Image Processing Toggles & Quick Actions */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-200 dark:border-slate-800/70 pt-1.5">
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                disabled={!activeRun || activeRun.numFrames < 2 || activeRun.samplesPerPixel !== 1}
                onClick={() =>
                  setViewport((v) => ({ ...v, dsaEnabled: !v.dsaEnabled }))
                }
                className={`flex items-center gap-1.5 whitespace-nowrap rounded border px-2.5 py-1 text-xs font-medium transition-colors disabled:opacity-40 ${
                  viewport.dsaEnabled
                    ? 'border-cyan-500 bg-cyan-50 dark:bg-cyan-500/20 text-cyan-800 dark:text-cyan-200'
                    : 'border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-700'
                }`}
                title="Real-time DSA background subtraction"
              >
                <Layers className="h-3.5 w-3.5" />
                <span>
                  {isDsaComputing ? 'Computing DSA...' : 'Vessel Enhance'}
                </span>
              </button>

              <button
                type="button"
                disabled={!activeRun || activeRun.numFrames < 2}
                onClick={handlePeakContrast}
                className="flex items-center gap-1.5 whitespace-nowrap rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] px-2.5 py-1 text-xs font-medium text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-700 hover:text-cyan-700 dark:hover:text-cyan-300 disabled:opacity-40"
                title="Jump to frame with peak contrast opacification in central ROI"
              >
                <Sparkles className="h-3.5 w-3.5 text-cyan-600 dark:text-cyan-400" />
                <span>Peak Contrast</span>
              </button>

              <button
                type="button"
                disabled={!activeRun}
                onClick={() => setViewport((v) => ({ ...v, invert: !v.invert }))}
                className={`whitespace-nowrap rounded border px-2.5 py-1 text-xs font-medium transition-colors disabled:opacity-40 ${
                  viewport.invert
                    ? 'border-cyan-500 bg-cyan-50 dark:bg-cyan-500/20 text-cyan-800 dark:text-cyan-200'
                    : 'border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-700'
                }`}
                title="Invert grayscale polarity (I)"
              >
                Invert (I)
              </button>

              {/* Colorize Frame / Pseudo-Color LUT Control */}
              <div
                className={`flex items-center gap-1 rounded border px-2 py-0.5 transition-colors ${
                  viewport.colorMap !== 'grayscale'
                    ? 'border-cyan-500 bg-cyan-50 dark:bg-cyan-500/20 text-cyan-800 dark:text-cyan-200'
                    : 'border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] text-slate-700 dark:text-slate-300'
                } ${!activeRun ? 'opacity-40' : ''}`}
                title="Colorize X-ray / angiography frames with clinical LUT palettes"
              >
                <Palette className="h-3.5 w-3.5 shrink-0 text-cyan-600 dark:text-cyan-400" />
                <select
                  disabled={!activeRun}
                  value={viewport.colorMap}
                  onChange={(e) =>
                    setViewport((v) => ({
                      ...v,
                      colorMap: e.target.value as ColorMapPreset,
                    }))
                  }
                  aria-label="Colorize frame LUT"
                  className="bg-transparent py-0.5 text-xs font-medium focus:outline-none disabled:cursor-not-allowed"
                >
                  <option
                    value="grayscale"
                    className="bg-white text-slate-900 dark:bg-[#11151c] dark:text-slate-100"
                  >
                    Colorize: Off (Mono)
                  </option>
                  <option
                    value="angiocrimson"
                    className="bg-white text-slate-900 dark:bg-[#11151c] dark:text-slate-100"
                  >
                    Colorize: Angio Flow
                  </option>
                  <option
                    value="thermal"
                    className="bg-white text-slate-900 dark:bg-[#11151c] dark:text-slate-100"
                  >
                    Colorize: Thermal Heat
                  </option>
                  <option
                    value="vascular_cyan"
                    className="bg-white text-slate-900 dark:bg-[#11151c] dark:text-slate-100"
                  >
                    Colorize: Vascular Cyan
                  </option>
                  <option
                    value="gold_xray"
                    className="bg-white text-slate-900 dark:bg-[#11151c] dark:text-slate-100"
                  >
                    Colorize: Amber Gold
                  </option>
                  <option
                    value="rainbow_pet"
                    className="bg-white text-slate-900 dark:bg-[#11151c] dark:text-slate-100"
                  >
                    Colorize: Spectrum LUT
                  </option>
                  <option
                    value="organ_color"
                    className="bg-white text-slate-900 dark:bg-[#11151c] dark:text-slate-100 font-semibold"
                  >
                    Colorize: Organ Anatomical RGB
                  </option>
                </select>
              </div>

              <button
                type="button"
                disabled={!activeRun || !activeRun.shutter}
                onClick={() =>
                  setViewport((v) => ({
                    ...v,
                    shutterEnabled: !v.shutterEnabled,
                  }))
                }
                className={`flex items-center gap-1 whitespace-nowrap rounded border px-2.5 py-1 text-xs font-medium transition-colors disabled:opacity-40 ${
                  viewport.shutterEnabled && activeRun?.shutter
                    ? 'border-cyan-500 bg-cyan-50 dark:bg-cyan-500/20 text-cyan-800 dark:text-cyan-200'
                    : 'border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-700'
                }`}
                title="Apply DICOM display shutter masking"
              >
                <Square className="h-3 w-3" />
                <span>Shutter</span>
              </button>

              <button
                type="button"
                disabled={!activeRun}
                onClick={() =>
                  setViewport((v) => ({ ...v, hudVisible: !v.hudVisible }))
                }
                className={`flex items-center gap-1 whitespace-nowrap rounded border px-2.5 py-1 text-xs font-medium transition-colors disabled:opacity-40 ${
                  viewport.hudVisible
                    ? 'border-cyan-500 bg-cyan-50 dark:bg-cyan-500/20 text-cyan-800 dark:text-cyan-200'
                    : 'border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-700'
                }`}
                title="Toggle 4-corner clinical HUD overlay (H)"
              >
                {viewport.hudVisible ? (
                  <Eye className="h-3.5 w-3.5" />
                ) : (
                  <EyeOff className="h-3.5 w-3.5" />
                )}
                <span>HUD (H)</span>
              </button>

              <button
                type="button"
                disabled={!activeRun}
                onClick={() =>
                  setViewport((v) => ({
                    ...v,
                    futuristicHologram: !v.futuristicHologram,
                  }))
                }
                className={`flex items-center gap-1 whitespace-nowrap rounded border px-2.5 py-1 text-xs font-medium transition-colors disabled:opacity-40 ${
                  viewport.futuristicHologram
                    ? 'border-cyan-400 bg-cyan-500/30 text-cyan-200 shadow-glow'
                    : 'border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] text-slate-700 dark:text-slate-300 hover:border-cyan-500/50'
                }`}
                title="Toggle futuristic sci-fi holographic scanline HUD overlay"
              >
                <Sparkles className="h-3.5 w-3.5 text-cyan-400 animate-pulse" />
                <span>Futuristic Sci-Fi HUD</span>
              </button>

              <button
                type="button"
                disabled={!activeRun}
                onClick={handleClearMarks}
                className="flex items-center gap-1 whitespace-nowrap rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] px-2.5 py-1 text-xs font-medium text-slate-700 dark:text-slate-300 hover:border-rose-400 dark:hover:border-rose-500/50 hover:text-rose-600 dark:hover:text-rose-300 disabled:opacity-40"
              >
                <Trash2 className="h-3.5 w-3.5" />
                <span>Clear Marks</span>
              </button>

              <button
                type="button"
                disabled={!activeRun}
                onClick={handleResetView}
                className="flex items-center gap-1 whitespace-nowrap rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] px-2.5 py-1 text-xs font-medium text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-700 hover:text-slate-900 dark:hover:text-white disabled:opacity-40"
                title="Reset zoom, pan, and W/L (R or Double-Click)"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                <span>Reset View (R)</span>
              </button>

              {activeRun && aiAnalysesByRun[activeRun.id] && (
                <button
                  type="button"
                  onClick={() => setAiOverlayVisible((v) => !v)}
                  className={`flex items-center gap-1 whitespace-nowrap rounded border px-2.5 py-1 text-xs font-medium transition-colors ${
                    aiOverlayVisible
                      ? 'border-cyan-500 bg-cyan-50 dark:bg-cyan-500/20 text-cyan-800 dark:text-cyan-200'
                      : 'border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] text-slate-500 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                  }`}
                  title="Toggle AI pinpoint markers and flow arrows on canvas"
                >
                  <Brain className="h-3.5 w-3.5" />
                  <span>AI Overlay</span>
                </button>
              )}
            </div>

            {/* Contextual Tool Guidance / Live Readout */}
            <div className="flex items-center gap-3 font-mono text-[11px] text-slate-500 dark:text-slate-400">
              {toolMode === 'qca' && activeRun ? (
                <span className="font-sans font-medium text-cyan-700 dark:text-cyan-300">
                  {qcaStep1 && qcaStep1.runId === activeRun.id
                    ? `QCA Step 2/2: Drag narrowest lumen (MLD) · RVD=${qcaStep1.rvdMm.toFixed(2)} ${activeRun.imagerPixelSpacing ? 'mm' : 'px'} (Esc cancels)`
                    : 'QCA Step 1/2: Drag across normal Reference Vessel Diameter (RVD)'}
                </span>
              ) : activeRun ? (
                <span>
                  WL {Math.round(viewport.windowCenter)} / WW{' '}
                  {Math.round(viewport.windowWidth)} · {viewport.zoom.toFixed(2)}×
                </span>
              ) : null}
            </div>
          </div>
            </div>
          )}
        </header>

        {/* Notice Banner (if ignored non-DICOM files or decode warning) */}
        {loadNotice && (
          <div className="flex items-center justify-between border-b border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#151b24] px-4 py-1.5 text-xs text-slate-700 dark:text-slate-300">
            <span>{loadNotice}</span>
            <button
              type="button"
              onClick={() => setLoadNotice(null)}
              className="rounded p-0.5 text-slate-500 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {/* DIAGNOSTIC VIEWPORT STAGE (pure black when active run displays radiographs; theme-aware when empty) */}
        <div
          ref={viewportWrapRef}
          className={`relative flex-1 overflow-hidden ${
            activeRun ? 'bg-black' : 'bg-slate-100 dark:bg-black'
          }`}
        >
          <canvas
            ref={canvasRef}
            onContextMenu={(e) => e.preventDefault()}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onWheel={handleWheel}
            onDoubleClick={handleResetView}
            className={`block h-full w-full ${activeRun ? canvasCursorClass : 'cursor-default'} ${
              !activeRun ? 'opacity-0' : 'opacity-100'
            }`}
          />

          {/* Empty State when no DICOM study is loaded */}
          {!activeRun && !isScanning && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center p-8">
              <div className="pointer-events-auto max-w-lg rounded-lg border border-slate-200 dark:border-slate-800/90 bg-white dark:bg-[#11151c]/95 p-7 text-center shadow-xl dark:shadow-2xl">
                <div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-lg border border-cyan-500/30 bg-cyan-50 dark:bg-cyan-500/10 text-cyan-600 dark:text-cyan-400">
                  <Upload className="h-6 w-6" />
                </div>
                <h1 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
                  Cardiac Angiography &amp; DICOM PACS Workstation
                </h1>
                <p className="mt-2 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                  Load a hospital DICOM CD or patient study folder directly in
                  your browser. All parsing, 15/30 fps cine playback, DSA vessel
                  enhancement, QCA stenosis analysis, and MP4 export run 100%
                  locally on your machine.
                </p>

                <div className="mt-5 flex flex-wrap items-center justify-center gap-2.5">
                  <button
                    type="button"
                    onClick={() => folderInputRef.current?.click()}
                    className="flex items-center gap-2 rounded-md bg-cyan-600 px-4 py-2 text-xs font-semibold text-white hover:bg-cyan-500"
                  >
                    <FolderOpen className="h-4 w-4" />
                    Open Patient Study Folder
                  </button>
                  <button
                    type="button"
                    onClick={() => filesInputRef.current?.click()}
                    className="flex items-center gap-2 rounded-md border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-[#0b0d10] px-4 py-2 text-xs font-medium text-slate-700 dark:text-slate-200 hover:border-slate-400 dark:hover:border-slate-500"
                  >
                    Select DICOM Files
                  </button>
                </div>

                <div className="mt-6 grid grid-cols-2 gap-x-4 gap-y-1.5 border-t border-slate-200 dark:border-slate-800 pt-4 text-left font-mono text-[11px] text-slate-600 dark:text-slate-400">
                  <div>XA / StentBoost / Fluoro</div>
                  <div>Space · Play / Pause</div>
                  <div>CT / MR / CR / DX / US / ECG</div>
                  <div>Right-Drag · W/L Contrast</div>
                  <div>Uncompressed &amp; JPEG Lossless</div>
                  <div>Wheel · Cursor Zoom (0.5–6×)</div>
                  <div>PR Presentation State Linking</div>
                  <div>I / H / R · Invert / HUD / Reset</div>
                </div>
              </div>
            </div>
          )}

          {/* Per-run decode error notice */}
          {activeRun?.decodeError && (
            <div className="absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-md border border-rose-400 dark:border-rose-500/40 bg-white/95 dark:bg-[#11151c]/95 px-4 py-3 text-xs text-rose-700 dark:text-rose-300 shadow-lg">
              Decode notice for Run #{activeRun.seriesNumber}:{' '}
              {activeRun.decodeError}
            </div>
          )}

          {/* Drag-and-Drop Overlay */}
          {isDraggingOver && (
            <div className="pointer-events-none absolute inset-0 z-30 flex items-center justify-center border-2 border-dashed border-cyan-500 dark:border-cyan-400 bg-cyan-50/75 dark:bg-cyan-950/40 backdrop-blur-[1px]">
              <div className="rounded-lg border border-cyan-500/50 bg-white/95 dark:bg-[#0b0d10]/90 px-6 py-4 text-center shadow-lg">
                <FolderOpen className="mx-auto mb-2 h-7 w-7 text-cyan-600 dark:text-cyan-400" />
                <div className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Drop Hospital DICOM Folder or Files
                </div>
                <div className="mt-0.5 text-xs text-slate-600 dark:text-slate-400">
                  Subfolders scanned recursively · Non-DICOM files ignored
                </div>
              </div>
            </div>
          )}

          {/* Floating GIF Progress Bar (when exporting GIF) */}
          {exportProgress.active && exportProgress.mode === 'gif' && (
            <div className="absolute bottom-4 right-4 z-30 w-72 rounded-md border border-cyan-500/40 bg-white/95 dark:bg-[#11151c]/95 p-3 shadow-xl">
              <div className="flex items-center justify-between text-xs">
                <span className="font-mono text-cyan-700 dark:text-cyan-300">
                  {exportProgress.statusText}
                </span>
                <button
                  onClick={handleCancelExport}
                  className="text-[11px] font-medium text-rose-600 dark:text-rose-400 hover:underline"
                >
                  Cancel
                </button>
              </div>
              <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded bg-slate-200 dark:bg-slate-800">
                <div
                  className="h-full bg-cyan-500 transition-all"
                  style={{ width: `${exportProgress.percent}%` }}
                />
              </div>
            </div>
          )}
        </div>

        {/* BOTTOM TRANSPORT BAR */}
        <footer className="flex shrink-0 flex-wrap items-center justify-between gap-3 border-t border-slate-200 dark:border-slate-800/80 bg-white dark:bg-[#131820] px-4 py-2">
          {/* Transport Buttons */}
          <div className="flex items-center gap-1">
            <button
              type="button"
              disabled={filteredRuns.length <= 1}
              onClick={() => stepRun(-1)}
              className="flex items-center gap-1 rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] px-2 py-1 text-xs text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-600 disabled:opacity-40"
              title="Previous Run (ArrowUp)"
            >
              <SkipBack className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Prev Run</span>
            </button>

            <button
              type="button"
              disabled={!activeRun || activeRun.numFrames <= 1}
              onClick={() => stepFrame(-1)}
              className="rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] p-1.5 text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-600 disabled:opacity-40"
              title="Previous Frame (ArrowLeft)"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>

            <button
              type="button"
              disabled={!activeRun || (activeRun.numFrames <= 1 && !playAllRuns)}
              onClick={() => setIsPlaying((p) => !p)}
              className="flex min-w-[82px] items-center justify-center gap-1.5 rounded bg-cyan-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-cyan-500 disabled:opacity-40"
              title="Play / Pause (Space)"
            >
              {isPlaying ? (
                <>
                  <Pause className="h-3.5 w-3.5" />
                  <span>Pause</span>
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5" />
                  <span>Play</span>
                </>
              )}
            </button>

            <button
              type="button"
              disabled={!activeRun || activeRun.numFrames <= 1}
              onClick={() => stepFrame(1)}
              className="rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] p-1.5 text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-600 disabled:opacity-40"
              title="Next Frame (ArrowRight)"
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </button>

            <button
              type="button"
              disabled={filteredRuns.length <= 1}
              onClick={() => stepRun(1)}
              className="flex items-center gap-1 rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] px-2 py-1 text-xs text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-600 disabled:opacity-40"
              title="Next Run (ArrowDown)"
            >
              <span className="hidden sm:inline">Next Run</span>
              <SkipForward className="h-3.5 w-3.5" />
            </button>
          </div>

          {/* Interactive Scrubber Slider + Frame Badge */}
          <div className="flex min-w-[200px] flex-1 items-center gap-3 px-2">
            <span className="w-20 shrink-0 text-right font-mono text-xs font-semibold text-cyan-700 dark:text-cyan-300">
              {activeRun ? `${frameIndex + 1} / ${activeRun.numFrames}` : '0 / 0'}
            </span>
            <input
              type="range"
              min={0}
              max={Math.max(0, (activeRun?.numFrames ?? 1) - 1)}
              value={frameIndex}
              disabled={!activeRun || activeRun.numFrames <= 1}
              onChange={(e) => {
                setIsPlaying(false);
                setFrameIndex(Number(e.target.value));
              }}
              className="pacs-slider w-full disabled:opacity-40"
            />
          </div>

          {/* Play All Runs Toggle & Speed Selector */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={filteredRuns.length <= 1}
              onClick={() => setPlayAllRuns((v) => !v)}
              className={`flex items-center gap-1.5 whitespace-nowrap rounded border px-2.5 py-1 text-xs font-medium transition-colors disabled:opacity-40 ${
                playAllRuns
                  ? 'border-cyan-500 bg-cyan-50 dark:bg-cyan-500/20 text-cyan-800 dark:text-cyan-200'
                  : 'border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0d10] text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-600'
              }`}
              title="Continuously advance through all runs during cine playback"
            >
              <Maximize2 className="h-3 w-3" />
              <span>Play All Runs</span>
            </button>

            <div className="flex items-center gap-0.5 rounded border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#0b0d10] p-0.5">
              {SPEED_OPTIONS.map((spd) => (
                <button
                  key={spd}
                  type="button"
                  onClick={() => setSpeedMultiplier(spd)}
                  className={`rounded px-1.5 py-0.5 font-mono text-[11px] font-medium transition-colors ${
                    speedMultiplier === spd
                      ? 'bg-white dark:bg-slate-700 text-cyan-700 dark:text-cyan-300 shadow-xs'
                      : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                  }`}
                >
                  {spd.toFixed(spd === 1 || spd === 2 ? 1 : 2).replace(/\.00$/, '.0')}×
                </button>
              ))}
            </div>
          </div>
        </footer>
      </main>

      {/* RIGHT COLLAPSIBLE AI INSPECTOR DRAWER */}
      {aiDrawerOpen && (
        <AiAnalysisPanel
          activeRun={activeRun}
          analysis={activeRun ? aiAnalysesByRun[activeRun.id] || null : null}
          isLoading={aiLoading}
          allFramesProgress={aiAllFramesProgress}
          error={aiError}
          providers={aiProviders}
          selectedProvider={selectedAiProvider}
          onSelectProvider={setSelectedAiProvider}
          aiOverlayVisible={aiOverlayVisible}
          showFlowVectors={showFlowVectors}
          showPinNumbers={showPinNumbers}
          selectedFindingId={selectedAiFindingId}
          onToggleOverlay={() => setAiOverlayVisible((v) => !v)}
          onToggleFlowVectors={() => setShowFlowVectors((v) => !v)}
          onTogglePinNumbers={() => setShowPinNumbers((v) => !v)}
          onSelectFinding={setSelectedAiFindingId}
          onJumpToFrame={handleJumpToAiFrame}
          onRunAnalysis={handleRunAiAnalysis}
          onCancelAllFrames={handleCancelAllFramesAi}
          onOpenBigScreen={() => setShowAiBigScreen(true)}
          onClose={() => setAiDrawerOpen(false)}
        />
      )}

      {/* BIG SCREEN AI REPORT MODAL */}
      {showAiBigScreen && activeRun && aiAnalysesByRun[activeRun.id] && (
        <AiBigScreenModal
          run={activeRun}
          frameIndex={frameIndex}
          viewport={viewport}
          rulers={rulers}
          qcaList={qcaFindings}
          analysis={aiAnalysesByRun[activeRun.id]}
          aiOverlayVisible={aiOverlayVisible}
          showFlowVectors={showFlowVectors}
          showPinNumbers={showPinNumbers}
          selectedFindingId={selectedAiFindingId}
          onToggleOverlay={() => setAiOverlayVisible((v) => !v)}
          onToggleFlowVectors={() => setShowFlowVectors((v) => !v)}
          onTogglePinNumbers={() => setShowPinNumbers((v) => !v)}
          onSelectFinding={setSelectedAiFindingId}
          onJumpToFrame={handleJumpToAiFrame}
          onClose={() => setShowAiBigScreen(false)}
        />
      )}

      {/* MODALS */}
      {showGridModal && (
        <AllRunsGridModal
          runs={patientRuns}
          activeRunId={activeRunId}
          onSelectRun={(id) => selectRun(id, 0, true)}
          onClose={() => setShowGridModal(false)}
        />
      )}

      {pendingQcaDraft && activeRun && (
        <QcaConfirmModal
          draft={pendingQcaDraft}
          run={activeRun}
          onConfirm={handleConfirmQca}
          onCancel={() => setPendingQcaDraft(null)}
        />
      )}

      {showReportModal && activePatientInfo && (
        <ReportModal
          runs={patientRuns}
          findings={studyFindings}
          patientName={activePatientInfo.patientName}
          patientId={activePatientInfo.patientId}
          studyDescription={activePatientInfo.studyDescription}
          onJumpToFinding={(runId, fIdx) => selectRun(runId, fIdx, true)}
          onJumpToRun={(runId) => selectRun(runId, 0, true)}
          onDeleteFinding={(id) =>
            setQcaFindings((prev) => prev.filter((q) => q.id !== id))
          }
          onClose={() => setShowReportModal(false)}
        />
      )}

      {showVideoModal && (
        <VideoExportModal
          allRunsCount={patientRuns.length}
          cineStentCount={cineStentCount}
          filteredCount={filteredRuns.length}
          activeRun={activeRun}
          qcaCount={studyFindings.length}
          progress={exportProgress}
          onStartExport={handleStartVideoExport}
          onCancelExport={handleCancelExport}
          onClose={() => setShowVideoModal(false)}
        />
      )}
      </div>
    </div>
  );
}

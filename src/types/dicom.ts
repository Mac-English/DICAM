export type RunCategory = 'CINE' | 'STENT' | 'FLUORO' | 'ECG' | 'OTHER';

export type SidebarFilter = 'ALL' | 'CINE_STENT' | 'FLUORO';

export type ToolMode = 'wl' | 'pan' | 'ruler' | 'qca';

export type WlPresetName = 'default' | 'coronary' | 'stentboost' | 'fluoro';

export type ColorMapPreset =
  | 'grayscale'
  | 'angiocrimson'
  | 'thermal'
  | 'vascular_cyan'
  | 'gold_xray'
  | 'rainbow_pet'
  | 'organ_color';

export type AiProviderId = 'gemini' | 'openai' | 'anthropic' | 'custom';

export interface AiProviderInfo {
  id: AiProviderId;
  label: string;
  model: string;
  configured: boolean;
  secretHint: string;
}

export type CoronaryVessel =
  | 'LAD'
  | 'LCx'
  | 'RCA'
  | 'LMCA'
  | 'Diagonal'
  | 'OM'
  | 'Stent Site'
  | 'Other';

export type StenosisSeverity = 'Mild' | 'Moderate' | 'Severe';

export interface Point2D {
  x: number;
  y: number;
}

export interface ShutterRect {
  left: number;
  right: number;
  upper: number;
  lower: number;
}

export interface PresentationState {
  sopInstanceUid: string;
  referencedSopInstanceUids: string[];
  windowCenter?: number;
  windowWidth?: number;
  shutter?: ShutterRect;
  presentationLabel?: string;
}

export interface DecodedFrame {
  width: number;
  height: number;
  samplesPerPixel: number; // 1 = grayscale, 3 = RGB
  data: Uint8Array | Uint16Array | Int16Array;
  minPixel: number;
  maxPixel: number;
}

export interface DicomPatientInfo {
  patientKey: string;
  patientName: string;
  patientId: string;
  patientSex: string;
  studyDate: string;
  studyDescription: string;
  institutionName: string;
  departmentName: string;
}

export interface DicomRun {
  id: string;
  fileName: string;
  filePath: string;
  file?: File;
  sopInstanceUid: string;
  seriesInstanceUid: string;
  studyInstanceUid: string;
  patientKey: string;
  patientName: string;
  patientId: string;
  patientSex: string;
  studyDate: string;
  studyTime: string;
  acquisitionDate: string;
  acquisitionTime: string;
  studyDescription: string;
  seriesDescription: string;
  protocolName: string;
  modality: string;
  seriesNumber: number;
  instanceNumber: number;
  institutionName: string;
  departmentName: string;
  manufacturer: string;
  manufacturerModelName: string;
  performingPhysician: string;
  fovLabel: string;

  // Geometry & pixel properties
  rows: number;
  columns: number;
  numFrames: number;
  fps: number;
  frameTimeMs: number;
  bitsAllocated: number;
  bitsStored: number;
  pixelRepresentation: number; // 0 = unsigned, 1 = signed
  samplesPerPixel: number;
  photometricInterpretation: string;
  transferSyntaxUid: string;
  rescaleSlope: number;
  rescaleIntercept: number;
  defaultWindowCenter: number;
  defaultWindowWidth: number;
  prWindowCenter?: number;
  prWindowWidth?: number;
  shutter?: ShutterRect;

  // Calibration & C-Arm
  imagerPixelSpacing: [number, number] | null; // [rowMmPerPx, colMmPerPx]
  isCalibrated: boolean;
  primaryAngle: number | null; // + LAO, - RAO
  secondaryAngle: number | null; // + CRA, - CAU
  kvp: number | null;
  tubeCurrentMa: number | null;
  exposureMs: number | null;

  // Classification
  category: RunCategory;
  isStentBoost: boolean;
  isEcgWaveform: boolean;

  // Cached runtime state
  thumbnailDataUrl: string | null;
  decodedFrames: (DecodedFrame | null)[];
  isPreloaded: boolean;
  dsaBackground: Float32Array | null;
  peakContrastFrame: number | null;
  decodeError?: string;
}

export interface RulerMeasurement {
  id: string;
  runId: string;
  frameIndex: number;
  p1: Point2D;
  p2: Point2D;
  lengthMm: number;
  isCalibrated: boolean;
}

export interface QcaMeasurement {
  id: string;
  studyKey: string;
  runId: string;
  runLabel: string;
  seriesNumber: number;
  cArmLabel: string;
  frameIndex: number;
  rvdP1: Point2D;
  rvdP2: Point2D;
  mldP1: Point2D;
  mldP2: Point2D;
  rvdMm: number;
  mldMm: number;
  stenosisPct: number;
  severity: StenosisSeverity;
  recommendation: string;
  vessel: CoronaryVessel;
  note: string;
  isCalibrated: boolean;
  createdAt: string;
}

export interface PendingQcaDraft {
  runId: string;
  frameIndex: number;
  rvdP1: Point2D;
  rvdP2: Point2D;
  mldP1: Point2D;
  mldP2: Point2D;
  rvdMm: number;
  mldMm: number;
  stenosisPct: number;
  isCalibrated: boolean;
}

export interface ViewportState {
  zoom: number;
  panX: number;
  panY: number;
  windowCenter: number;
  windowWidth: number;
  invert: boolean;
  shutterEnabled: boolean;
  dsaEnabled: boolean;
  hudVisible: boolean;
  colorMap: ColorMapPreset;
  futuristicHologram: boolean;
  sharpen: boolean;
}

export type VideoExportScope = 'all' | 'cine_stent' | 'filtered' | 'current';
export type VideoResolution = 512 | 768 | 1024;

export interface VideoExportOptions {
  scope: VideoExportScope;
  resolution: VideoResolution;
  includeHud: boolean;
  includeSlates: boolean;
  highlightQca: boolean;
  applyDsa: boolean;
  applyCurrentWl: boolean;
}

export interface ExportProgressState {
  active: boolean;
  mode: 'video' | 'gif';
  percent: number;
  statusText: string;
}

export type AiFindingCategory =
  | 'Blockage'
  | 'Stent'
  | 'Suspicious'
  | 'Normal'
  | 'BloodFlow'
  | 'Catheter'
  | 'Calcification'
  | string;

export interface AiFlowVector {
  fromX: number;
  fromY: number;
  ctrlX?: number;
  ctrlY?: number;
  toX: number;
  toY: number;
  label: string;
  status: 'Normal' | 'Delayed' | 'Blocked';
  frameIndex?: number;
}

export interface AiLocalizedFinding {
  id: string;
  indexNumber: number;
  frameIndex?: number;
  category: AiFindingCategory;
  shape: 'box' | 'circle';
  status: 'Abnormal' | 'Suspicious' | 'Stent' | 'Normal' | string;
  vesselOrRegion: string;
  label: string;
  description: string;
  estimatedSeverityPct: number;
  confidence: string;
  point: {
    x: number;
    y: number;
  };
  box: {
    ymin: number;
    xmin: number;
    ymax: number;
    xmax: number;
  };
}

export interface AiRunAnalysis {
  runId: string;
  mode: 'cine_flow' | 'current_frame' | 'all_frames' | 'full_report';
  overallStatus: string;
  headline: string;
  bloodFlowAssessment: {
    timiFlowGrade: string;
    flowSummary: string;
    flowVectors: AiFlowVector[];
  };
  stentAssessment: {
    stentDetected: boolean;
    stentSummary: string;
  };
  findings: AiLocalizedFinding[];
  clinicalReportSummary: {
    keyFindings: string[];
    recommendations: string[];
  };
  analyzedAt: string;
  modelUsed: string;
  providerUsed?: AiProviderId;
  analyzedFrameCount?: number;
  totalFrameCount?: number;
}


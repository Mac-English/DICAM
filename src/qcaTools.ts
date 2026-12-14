import type {
  DicomRun,
  Point2D,
  QcaMeasurement,
  StenosisSeverity,
} from './types/dicom';

const QCA_STORAGE_KEY = 'cardiopacs_qca_findings_v1';

export function formatCArmAngle(
  primaryAngle: number | null,
  secondaryAngle: number | null
): string {
  if (primaryAngle === null && secondaryAngle === null) {
    return 'N/A';
  }

  const parts: string[] = [];
  if (primaryAngle !== null && !Number.isNaN(primaryAngle)) {
    const absP = Math.round(Math.abs(primaryAngle));
    if (absP <= 1) {
      parts.push('AP 0°');
    } else if (primaryAngle > 0) {
      parts.push(`LAO ${absP}°`);
    } else {
      parts.push(`RAO ${absP}°`);
    }
  }

  if (secondaryAngle !== null && !Number.isNaN(secondaryAngle)) {
    const absS = Math.round(Math.abs(secondaryAngle));
    if (absS > 1) {
      parts.push(secondaryAngle > 0 ? `CRA ${absS}°` : `CAU ${absS}°`);
    }
  }

  return parts.length > 0 ? parts.join(' / ') : 'AP 0°';
}

export function inferCoronaryTerritory(run: DicomRun): string {
  if (run.isStentBoost) {
    return 'StentBoost — Stent Deployment & Expansion Check';
  }
  if (run.isEcgWaveform || run.modality === 'ECG') {
    return '12-Lead Surface ECG Rhythm & ST-Segment Strip';
  }
  if (run.modality !== 'XA' && run.modality !== 'XRF' && run.modality !== 'RF') {
    return `${run.modality} Diagnostic Series`;
  }

  const p = run.primaryAngle;
  const s = run.secondaryAngle;
  if (p === null && s === null) {
    return 'Coronary Angiography — Angle Unspecified';
  }

  const prim = p ?? 0;
  const sec = s ?? 0;

  // Spider view: LAO (>=18) + Caudal (<=-15)
  if (prim >= 18 && sec <= -15) {
    return 'LAO Caudal (Spider) — LMCA, Proximal LAD & LCx';
  }
  // RAO Cranial: RAO (<=-10) + Cranial (>=15)
  if (prim <= -10 && sec >= 15) {
    return 'RAO Cranial — Mid/Distal LAD & Diagonal';
  }
  // LAO Cranial: LAO (>=15) + Cranial (>=15)
  if (prim >= 15 && sec >= 15) {
    return 'LAO Cranial — Mid LAD / RCA';
  }
  // RAO Caudal: RAO (<=-10) + Caudal (<=-12)
  if (prim <= -10 && sec <= -12) {
    return 'RAO Caudal — LCx & OM';
  }
  // Straight Cranial
  if (Math.abs(prim) < 15 && sec >= 15) {
    return 'AP Cranial — Proximal/Mid LAD & Diagonal';
  }
  // Straight Caudal
  if (Math.abs(prim) < 15 && sec <= -15) {
    return 'AP Caudal — Distal LMCA, Proximal LAD & LCx';
  }
  // Straight LAO
  if (prim >= 20 && Math.abs(sec) < 15) {
    return 'LAO Straight — Proximal/Mid RCA & LMCA Ostium';
  }
  // Straight RAO
  if (prim <= -20 && Math.abs(sec) < 15) {
    return 'RAO Straight — Mid LAD / Mid-Distal RCA';
  }

  return `${formatCArmAngle(p, s)} — Coronary Projection`;
}

export function measureDistanceMm(
  p1: Point2D,
  p2: Point2D,
  imagerPixelSpacing: [number, number] | null
): { distanceMm: number; isCalibrated: boolean } {
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  if (imagerPixelSpacing && imagerPixelSpacing[0] > 0 && imagerPixelSpacing[1] > 0) {
    const [rowMm, colMm] = imagerPixelSpacing;
    const dxMm = dx * colMm;
    const dyMm = dy * rowMm;
    return {
      distanceMm: Math.hypot(dxMm, dyMm),
      isCalibrated: true,
    };
  }
  // Uncalibrated fallback: assume nominal 0.20 mm/px display ratio only as relative scale, flagged uncalibrated
  return {
    distanceMm: Math.hypot(dx, dy),
    isCalibrated: false,
  };
}

export function computeDiameterStenosis(rvdMm: number, mldMm: number): number {
  if (rvdMm <= 0.0001) return 0;
  const pct = (1 - mldMm / rvdMm) * 100;
  return Math.max(0, Math.min(99.9, pct));
}

export function classifyStenosisSeverity(stenosisPct: number): {
  severity: StenosisSeverity;
  recommendation: string;
  colorHex: string;
  badgeTextClass: string;
} {
  if (stenosisPct >= 70) {
    return {
      severity: 'Severe',
      recommendation: 'Potential Stent / PCI Evaluation — Confirm w/ Cardiologist',
      colorHex: '#f43f5e',
      badgeTextClass: 'text-rose-600 dark:text-rose-400',
    };
  }
  if (stenosisPct >= 50) {
    return {
      severity: 'Moderate',
      recommendation: 'Borderline — FFR / Cardiologist Review',
      colorHex: '#f59e0b',
      badgeTextClass: 'text-amber-600 dark:text-amber-400',
    };
  }
  return {
    severity: 'Mild',
    recommendation: 'Medical Therapy Typically Considered',
    colorHex: '#10b981',
    badgeTextClass: 'text-emerald-600 dark:text-emerald-400',
  };
}

export function loadAllQcaFindings(): QcaMeasurement[] {
  try {
    const raw = localStorage.getItem(QCA_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function saveAllQcaFindings(findings: QcaMeasurement[]): void {
  try {
    localStorage.setItem(QCA_STORAGE_KEY, JSON.stringify(findings));
  } catch {
    // Ignore storage quota errors cleanly
  }
}

export function detectStentBoostRuns(runs: DicomRun[]): DicomRun[] {
  return runs.filter((r) => r.isStentBoost);
}

export function exportQcaReportJson(
  patientName: string,
  patientId: string,
  studyDescription: string,
  findings: QcaMeasurement[],
  stentRuns: DicomRun[]
): void {
  const payload = {
    disclaimer:
      'Visual / QCA Review Aid Only — Confirm all stenosis % & stent decisions with a qualified Cardiologist.',
    exportedAt: new Date().toISOString(),
    patient: {
      name: patientName,
      id: patientId,
      studyDescription,
    },
    detectedStentBoostRuns: stentRuns.map((r) => ({
      seriesNumber: r.seriesNumber,
      description: r.seriesDescription,
      cArm: formatCArmAngle(r.primaryAngle, r.secondaryAngle),
      fps: r.fps,
      frames: r.numFrames,
    })),
    qcaBlockageFindings: findings,
  };

  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: 'application/json',
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  const safeName = (patientName || 'study').replace(/[^a-zA-Z0-9_-]+/g, '_');
  a.href = url;
  a.download = `${safeName}_QCA_Stent_Report.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
